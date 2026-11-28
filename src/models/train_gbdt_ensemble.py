import json
from datetime import date
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import RobustScaler

ML_DATASET_FILE = Path("data/processed/ml_dataset_imoexf_1m.parquet")
RAW_DATASET_FILE = Path("data/processed/dataset_imoexf_1m.parquet")
ARTIFACTS_DIR = Path("models/gbdt_ensemble")

HORIZON_MINS = 60
ROUNDTRIP_COST = 0.0006  # 4 bps fees + ~2 bps expected tick slippage (prob_slippage=0.5)
TEST_FRACTION = 0.20
N_CV_SPLITS = 5
EMBARGO_HOURS = 24
DEV_MIN_DATE = date(2024, 6, 1)
RANDOM_SEED = 42
SEQ_LEN = 30

SIDE_CONFIG = {
    "long": {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000214},
    "short": {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000283},
}

META_COLS = {
    "ts_utc", "ts_msk", "trade_date", "target_long", "target_short",
    "t_end_long_utc", "t_end_short_utc", "realized_ret_long", "realized_ret_short", "has_spot",
}

DROP_NONSTAT_COMMON = {
    "basis_rel", "weekday", "weekday_sin", "weekday_cos", "hour_msk", "minute_msk",
    "is_morning_session", "is_main_session", "is_evening_session", "is_session_boundary",
}
DROP_TIME_FOR_DIR = {"mins_of_day_msk", "mins_to_evening_clearing", "time_sin", "time_cos"}
RAW_VOL_PREFIXES = ("imoexf_vol_gk_", "imoexf_vol_rv_", "imoexf_vol_std_")


class BinaryGRU(nn.Module):
    def __init__(self, n_features: int, hidden_size: int = 64, dropout: float = 0.4):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden_size, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h_n = self.gru(x)
        return self.head(self.drop(h_n.squeeze(0))).squeeze(-1)


def build_stationary_sequences(raw_df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eps = 1e-9
    df = raw_df.sort("ts_utc").with_columns([
        pl.col("ts_msk").dt.date().alias("trade_date"),
        pl.col("ts_utc").dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").alias("ts_utc_sec"),
    ])
    vol_f = pl.col("imoexf_volume").cast(pl.Float64)
    v_mean_30 = vol_f.rolling_mean(30).over("trade_date")
    basis = (pl.col("imoexf_close") - pl.col("spot_close")) / (pl.col("spot_close") + eps)

    df = df.with_columns([
        (pl.col("imoexf_close") / pl.col("imoexf_open") - 1.0).alias("raw_body_ret"),
        (pl.col("imoexf_high") / (pl.col("imoexf_low") + eps) - 1.0).alias("raw_range"),
        ((pl.col("imoexf_close") - pl.col("imoexf_low")) / (pl.col("imoexf_high") - pl.col("imoexf_low") + eps)).alias("raw_clv"),
        (pl.col("imoexf_close") / pl.col("imoexf_close").shift(1).over("trade_date")).log().alias("raw_ret_1"),
        (vol_f / (v_mean_30 + eps)).alias("raw_rvol_30"),
        (basis - basis.shift(1).over("trade_date")).fill_null(0.0).alias("raw_basis_diff_1"),
        (pl.col("spot_close") / pl.col("spot_close").shift(1).over("trade_date")).log().fill_null(0.0).alias("raw_spot_ret_1"),
    ])

    seq_cols = [
        "raw_body_ret", "raw_range", "raw_clv", "raw_ret_1",
        "raw_rvol_30", "raw_basis_diff_1", "raw_spot_ret_1",
    ]
    mat = np.nan_to_num(df.select(seq_cols).to_numpy().astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    ts_sec = df["ts_utc_sec"].to_numpy()
    day_arr = df["trade_date"].rank("dense").to_numpy()
    return mat, ts_sec, day_arr


def make_seq_windows(mat: np.ndarray, day_arr: np.ndarray, raw_indices: np.ndarray, seq_len: int = SEQ_LEN) -> np.ndarray:
    n_samples = len(raw_indices)
    out = np.zeros((n_samples, seq_len, mat.shape[1]), dtype=np.float32)
    for k, r_idx in enumerate(raw_indices):
        if r_idx < 0:
            continue
        start = max(0, r_idx - seq_len + 1)
        win = mat[start : r_idx + 1]
        same_day = day_arr[start : r_idx + 1] == day_arr[r_idx]
        win = win[same_day]
        L = len(win)
        if L > 0:
            out[k, -L:] = win
    return out


def fit_predict_gru_binary(
    X_seq_tr: np.ndarray, y_tr: np.ndarray, X_seq_val: np.ndarray, y_val: np.ndarray | None,
    X_seq_eval: list[np.ndarray], epochs: int = 8, fixed_epochs: int | None = None
) -> tuple[list[np.ndarray], int]:
    torch.manual_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_feat = X_seq_tr.shape[2]

    scaler = RobustScaler()
    scaler.fit(X_seq_tr.reshape(-1, n_feat))

    def _scale(arr: np.ndarray) -> torch.Tensor:
        s = scaler.transform(arr.reshape(-1, n_feat)).reshape(arr.shape)
        return torch.from_numpy(np.clip(s, -8.0, 8.0).astype(np.float32))

    tr_x = _scale(X_seq_tr)
    tr_y = torch.from_numpy(y_tr.astype(np.float32))
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(tr_x, tr_y), batch_size=512, shuffle=True)

    model = BinaryGRU(n_feat, hidden_size=64, dropout=0.4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    loss_fn = nn.BCEWithLogitsLoss()

    best_loss, best_ep, best_state = float("inf"), 1, None
    n_ep = fixed_epochs if fixed_epochs is not None else epochs
    va_x = _scale(X_seq_val).to(device) if y_val is not None else None

    for ep in range(1, n_ep + 1):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if y_val is not None:
            model.eval()
            with torch.no_grad():
                p_va = torch.sigmoid(model(va_x)).cpu().numpy()
            ll = float(log_loss(y_val, np.clip(p_va, 1e-6, 1 - 1e-6), labels=[0, 1]))
            if ll < best_loss:
                best_loss, best_ep = ll, ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    model.eval()
    preds = []
    with torch.no_grad():
        for arr in X_seq_eval:
            tx = _scale(arr).to(device)
            out_p = []
            for i in range(0, len(tx), 2048):
                out_p.append(torch.sigmoid(model(tx[i : i + 2048])).cpu().numpy())
            preds.append(np.concatenate(out_p))
    return preds, best_ep


def directional_auc(y_true_3cls: np.ndarray, p_tp: np.ndarray, p_sl: np.ndarray) -> float:
    touched = y_true_3cls != 1
    if touched.sum() < 10:
        return 0.5
    y_dir = (y_true_3cls[touched] == 2).astype(int)
    p_cond = p_tp[touched] / (p_tp[touched] + p_sl[touched] + 1e-12)
    return float(roc_auc_score(y_dir, p_cond))


def probs_to_ev_bps(
    p_sl: np.ndarray, p_to: np.ndarray, p_tp: np.ndarray, sigma: np.ndarray, side: str, mean_to_ret: float
) -> np.ndarray:
    cfg = SIDE_CONFIG[side]
    sqrt_h = np.sqrt(float(HORIZON_MINS))
    vol = np.maximum(np.nan_to_num(sigma, nan=cfg["min_sigma"]), cfg["min_sigma"]) * sqrt_h
    return (
        p_tp * (cfg["tp"] * vol)
        - p_sl * (cfg["sl"] * vol + ROUNDTRIP_COST)
        + p_to * mean_to_ret
    ) * 10000.0


def optimize_binary_weights(y_bin: np.ndarray, probs_list: list[np.ndarray]) -> np.ndarray:
    m = len(probs_list)
    init_w = np.ones(m, dtype=np.float64) / m

    def loss_fn(w):
        w_norm = w / np.sum(w)
        blend = np.clip(sum(w_norm[i] * probs_list[i] for i in range(m)), 1e-6, 1.0 - 1e-6)
        return float(log_loss(y_bin, blend, labels=[0, 1]))

    res = minimize(
        loss_fn, x0=init_w, bounds=[(0.0, 1.0)] * m,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0}, method="SLSQP",
    )
    if res.success:
        w_opt = np.clip(res.x, 0.0, 1.0)
        return w_opt / np.sum(w_opt)
    return init_w


class PlattCalibrator:
    """1D logistic calibration in logit(p) space; strictly monotonic."""

    def __init__(self, c_reg: float = 1.0):
        self.clf = LogisticRegression(C=c_reg, max_iter=500, random_state=RANDOM_SEED)

    @staticmethod
    def _to_logit(p: np.ndarray) -> np.ndarray:
        pc = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.log(pc / (1.0 - pc)).reshape(-1, 1)

    def fit(self, p: np.ndarray, y_bin: np.ndarray):
        self.clf.fit(self._to_logit(p), y_bin)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(self._to_logit(p))[:, 1]


def calibrate_binary_oof_nested(
    oof_p: np.ndarray, oof_y_bin: np.ndarray, oof_fold: np.ndarray,
    oof_ts_s: np.ndarray, oof_ts_e: np.ndarray, embargo_sec: int, mask: np.ndarray | None = None
) -> tuple[np.ndarray, PlattCalibrator]:
    cal_oof = np.empty_like(oof_p)
    use_m = np.ones(len(oof_p), dtype=bool) if mask is None else mask

    for f in range(1, N_CV_SPLITS + 1):
        val_mask = oof_fold == f
        if f > 1:
            first_ts = oof_ts_s[val_mask][0]
            tr_mask = (oof_fold < f) & (oof_ts_e < (first_ts - embargo_sec)) & use_m
        else:
            last_ts = oof_ts_e[val_mask][-1]
            tr_mask = (oof_fold > 1) & (oof_ts_s > (last_ts + embargo_sec)) & use_m

        cal = PlattCalibrator(c_reg=1.0).fit(oof_p[tr_mask], oof_y_bin[tr_mask])
        cal_oof[val_mask] = cal.predict(oof_p[val_mask])

    final_cal = PlattCalibrator(c_reg=1.0).fit(oof_p[use_m], oof_y_bin[use_m])
    return cal_oof, final_cal


def fit_gbdt_dir_triplet(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_val: np.ndarray | None = None, y_val: np.ndarray | None = None,
    fixed_iters: dict[str, int] | None = None,
):
    is_cv = X_val is not None and y_val is not None
    use_gpu = torch.cuda.is_available()

    cb_iters = 1400 if is_cv else fixed_iters["cb"]
    cb = CatBoostClassifier(
        loss_function="Logloss", eval_metric="Logloss", iterations=cb_iters,
        learning_rate=0.03, depth=4, l2_leaf_reg=15.0, min_data_in_leaf=300,
        random_strength=2.0, border_count=64, random_seed=RANDOM_SEED,
        task_type="GPU" if use_gpu else "CPU", thread_count=-1 if not use_gpu else None,
        verbose=False, allow_writing_files=False,
    )
    if is_cv:
        cb.fit(Pool(X_tr, y_tr), eval_set=Pool(X_val, y_val), early_stopping_rounds=80, verbose=False)
        best_cb = max(80, int(cb.get_best_iteration()))
    else:
        cb.fit(Pool(X_tr, y_tr), verbose=False)
        best_cb = cb_iters

    lgb_iters = 1400 if is_cv else fixed_iters["lgb"]
    lgbm = lgb.LGBMClassifier(
        objective="binary", n_estimators=lgb_iters, learning_rate=0.025,
        num_leaves=15, max_depth=4, min_child_samples=300, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.75, reg_alpha=5.0, reg_lambda=15.0,
        random_state=RANDOM_SEED, n_jobs=-1, verbose=-1,
    )
    if is_cv:
        lgbm.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(80, verbose=False)])
        best_lgb = max(80, int(lgbm.best_iteration_))
    else:
        lgbm.fit(X_tr, y_tr)
        best_lgb = lgb_iters

    xgb_iters = 1400 if is_cv else fixed_iters["xgb"]
    xgbm = xgb.XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", n_estimators=xgb_iters,
        learning_rate=0.025, max_depth=4, min_child_weight=200, subsample=0.8,
        colsample_bytree=0.75, reg_alpha=5.0, reg_lambda=15.0, tree_method="hist",
        device="cuda" if use_gpu else "cpu", early_stopping_rounds=80 if is_cv else None,
        random_state=RANDOM_SEED, n_jobs=-1,
    )
    if is_cv:
        xgbm.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        best_xgb = max(80, int(xgbm.best_iteration))
    else:
        xgbm.fit(X_tr, y_tr, verbose=False)
        best_xgb = xgb_iters

    return (cb, lgbm, xgbm), {"cb": best_cb, "lgb": best_lgb, "xgb": best_xgb}


def fit_touch_pair(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_val: np.ndarray | None = None, y_val: np.ndarray | None = None,
    fixed_iters: dict[str, int] | None = None,
):
    is_cv = X_val is not None and y_val is not None
    use_gpu = torch.cuda.is_available()

    cb_iters = 1200 if is_cv else fixed_iters["cb"]
    cb = CatBoostClassifier(
        loss_function="Logloss", eval_metric="Logloss", iterations=cb_iters,
        learning_rate=0.03, depth=4, l2_leaf_reg=15.0, min_data_in_leaf=600,
        border_count=64, random_seed=RANDOM_SEED,
        task_type="GPU" if use_gpu else "CPU", thread_count=-1 if not use_gpu else None,
        verbose=False, allow_writing_files=False,
    )
    if is_cv:
        cb.fit(Pool(X_tr, y_tr), eval_set=Pool(X_val, y_val), early_stopping_rounds=80, verbose=False)
        best_cb = max(80, int(cb.get_best_iteration()))
    else:
        cb.fit(Pool(X_tr, y_tr), verbose=False)
        best_cb = cb_iters

    lgb_iters = 1200 if is_cv else fixed_iters["lgb"]
    lgbm = lgb.LGBMClassifier(
        objective="binary", n_estimators=lgb_iters, learning_rate=0.025,
        num_leaves=15, max_depth=4, min_child_samples=600, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.75, reg_alpha=5.0, reg_lambda=15.0,
        random_state=RANDOM_SEED, n_jobs=-1, verbose=-1,
    )
    if is_cv:
        lgbm.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(80, verbose=False)])
        best_lgb = max(80, int(lgbm.best_iteration_))
    else:
        lgbm.fit(X_tr, y_tr)
        best_lgb = lgb_iters

    return (cb, lgbm), {"cb": best_cb, "lgb": best_lgb}


def print_calibration_check(label: str, y_true: np.ndarray, p_tp: np.ndarray, p_sl: np.ndarray, ev_bps: np.ndarray):
    print(f"\n  Калибровка [{label}]:")
    for lo_b, hi_b, b_name in [(-999.0, 0.0, "EV < 0.0"), (0.0, 1.5, "0.0 .. +1.5"), (1.5, 999.0, "EV >= +1.5")]:
        m = (ev_bps >= lo_b) & (ev_bps < hi_b)
        if m.sum() == 0:
            continue
        emp_tp = (y_true[m] == 2).mean()
        emp_sl = (y_true[m] == 0).mean()
        print(
            f"    {b_name:<12s} (n={m.sum():6d}) | "
            f"TP: pred={p_tp[m].mean():.3f} fact={emp_tp:.3f} (diff={emp_tp - p_tp[m].mean():+.3f}) | "
            f"SL: pred={p_sl[m].mean():.3f} fact={emp_sl:.3f}"
        )


def process_side(
    side: str, ml_df: pl.DataFrame, dir_cols: list[str], touch_cols: list[str],
    seq_mat: np.ndarray, seq_day: np.ndarray, raw_idx_map: np.ndarray
) -> dict:
    print(f"\n{'=' * 96}")
    print(f"DECOUPLED GBDT + STATIONARY GRU + PLATT CALIBRATION | {side.upper()} (H={HORIZON_MINS}, cost={ROUNDTRIP_COST*1e4:.0f}bps)")
    print(f"{'=' * 96}")

    X_dir = ml_df.select([pl.col(c).cast(pl.Float32) for c in dir_cols]).to_numpy()
    X_tch = ml_df.select([pl.col(c).cast(pl.Float32) for c in touch_cols]).to_numpy()
    y = ml_df[f"target_{side}"].to_numpy().astype(np.int32) + 1
    y_tch_all = (y != 1).astype(np.int32)

    sigma = (0.7 * ml_df["imoexf_vol_rv_60"].to_numpy() + 0.3 * ml_df["imoexf_vol_gk_60"].to_numpy()).astype(np.float64)
    ts_start = ml_df["ts_utc"].dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").to_numpy()
    ts_end = ml_df[f"t_end_{side}_utc"].dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").to_numpy()
    dates_arr = ml_df["ts_msk"].dt.date().to_numpy()

    n = len(y)
    test_start_idx = int(n * (1.0 - TEST_FRACTION))
    embargo_sec = EMBARGO_HOURS * 3600
    idx = np.arange(n)

    dev_idx = np.where(
        (idx < test_start_idx) & (dates_arr >= DEV_MIN_DATE) & (ts_end < (ts_start[test_start_idx] - embargo_sec))
    )[0]
    test_idx = np.where(idx >= test_start_idx)[0]

    to_rets_dev = ml_df[f"realized_ret_{side}"].to_numpy()[dev_idx]
    to_mask_dev = y[dev_idx] == 1
    mean_to_ret = float(np.nanmean(to_rets_dev[to_mask_dev]) - 0.0002) if to_mask_dev.any() else -ROUNDTRIP_COST

    block_size = len(dev_idx) // (N_CV_SPLITS + 1)
    cv_splits = []
    for fold in range(1, N_CV_SPLITS + 1):
        val_s = fold * block_size
        val_e = (fold + 1) * block_size if fold < N_CV_SPLITS else len(dev_idx)
        val_i = dev_idx[val_s:val_e]
        raw_tr = dev_idx[:val_s]
        tr_i = raw_tr[ts_end[raw_tr] < (ts_start[val_i[0]] - embargo_sec)]
        cv_splits.append((tr_i, val_i))

    oof_fold, oof_ts_s, oof_ts_e, oof_y, oof_sig = [], [], [], [], []
    oof_dir_cb, oof_dir_lgb, oof_dir_xgb, oof_dir_gru = [], [], [], []
    oof_tch_cb, oof_tch_lgb = [], []
    dir_iters, tch_iters, gru_eps = {"cb": [], "lgb": [], "xgb": []}, {"cb": [], "lgb": []}, []

    for fold_id, (tr_i, val_i) in enumerate(cv_splits, 1):
        tr_t, va_t = tr_i[y[tr_i] != 1], val_i[y[val_i] != 1]
        yb_tr, yb_va = (y[tr_t] == 2).astype(np.int32), (y[va_t] == 2).astype(np.int32)

        (cb_d, lgb_d, xgb_d), d_it = fit_gbdt_dir_triplet(X_dir[tr_t], yb_tr, X_dir[va_t], yb_va)
        for k in dir_iters:
            dir_iters[k].append(d_it[k])

        X_seq_tr = make_seq_windows(seq_mat, seq_day, raw_idx_map[tr_t])
        X_seq_va_t = make_seq_windows(seq_mat, seq_day, raw_idx_map[va_t])
        X_seq_va_all = make_seq_windows(seq_mat, seq_day, raw_idx_map[val_i])
        [p_gru_va_all], best_ep = fit_predict_gru_binary(X_seq_tr, yb_tr, X_seq_va_t, yb_va, [X_seq_va_all], epochs=8)
        gru_eps.append(best_ep)

        p_d_cb = cb_d.predict_proba(X_dir[val_i])[:, 1]
        p_d_lgb = lgb_d.predict_proba(X_dir[val_i])[:, 1]
        p_d_xgb = xgb_d.predict_proba(X_dir[val_i])[:, 1]

        (cb_t, lgb_t), t_it = fit_touch_pair(X_tch[tr_i], y_tch_all[tr_i], X_tch[val_i], y_tch_all[val_i])
        for k in tch_iters:
            tch_iters[k].append(t_it[k])
        p_t_cb = cb_t.predict_proba(X_tch[val_i])[:, 1]
        p_t_lgb = lgb_t.predict_proba(X_tch[val_i])[:, 1]

        oof_fold.append(np.full(len(val_i), fold_id, dtype=np.int32))
        oof_ts_s.append(ts_start[val_i]); oof_ts_e.append(ts_end[val_i])
        oof_y.append(y[val_i]); oof_sig.append(sigma[val_i])
        oof_dir_cb.append(p_d_cb); oof_dir_lgb.append(p_d_lgb); oof_dir_xgb.append(p_d_xgb); oof_dir_gru.append(p_gru_va_all)
        oof_tch_cb.append(p_t_cb); oof_tch_lgb.append(p_t_lgb)

        va_m = y[val_i] != 1
        print(
            f"  Fold {fold_id}/{N_CV_SPLITS} DirAUC: "
            f"CB={roc_auc_score(yb_va, p_d_cb[va_m]):.4f} | LGB={roc_auc_score(yb_va, p_d_lgb[va_m]):.4f} | "
            f"XGB={roc_auc_score(yb_va, p_d_xgb[va_m]):.4f} | GRU={roc_auc_score(yb_va, p_gru_va_all[va_m]):.4f}"
        )

    oof_fold_arr = np.concatenate(oof_fold); oof_ts_s_arr = np.concatenate(oof_ts_s)
    oof_ts_e_arr = np.concatenate(oof_ts_e); oof_y_arr = np.concatenate(oof_y); oof_sig_arr = np.concatenate(oof_sig)
    d_cb, d_lgb, d_xgb, d_gru = map(np.concatenate, [oof_dir_cb, oof_dir_lgb, oof_dir_xgb, oof_dir_gru])
    t_cb, t_lgb = map(np.concatenate, [oof_tch_cb, oof_tch_lgb])

    t_mask = oof_y_arr != 1
    y_dir_oof = (oof_y_arr[t_mask] == 2).astype(np.int32)
    w_dir = optimize_binary_weights(y_dir_oof, [d_cb[t_mask], d_lgb[t_mask], d_xgb[t_mask], d_gru[t_mask]])
    w_tch = optimize_binary_weights((oof_y_arr != 1).astype(np.int32), [t_cb, t_lgb])

    oof_p_dir_raw = w_dir[0] * d_cb + w_dir[1] * d_lgb + w_dir[2] * d_xgb + w_dir[3] * d_gru
    oof_p_tch_raw = w_tch[0] * t_cb + w_tch[1] * t_lgb

    oof_p_dir_cal, cal_dir = calibrate_binary_oof_nested(
        oof_p_dir_raw, (oof_y_arr == 2).astype(np.int32), oof_fold_arr, oof_ts_s_arr, oof_ts_e_arr, embargo_sec, mask=t_mask
    )
    oof_p_tch_cal, cal_tch = calibrate_binary_oof_nested(
        oof_p_tch_raw, (oof_y_arr != 1).astype(np.int32), oof_fold_arr, oof_ts_s_arr, oof_ts_e_arr, embargo_sec
    )

    raw_tp_oof = oof_p_tch_raw * oof_p_dir_raw
    raw_sl_oof = oof_p_tch_raw * (1.0 - oof_p_dir_raw)
    raw_to_oof = 1.0 - oof_p_tch_raw

    cal_tp_oof = oof_p_tch_cal * oof_p_dir_cal
    cal_sl_oof = oof_p_tch_cal * (1.0 - oof_p_dir_cal)
    cal_to_oof = 1.0 - oof_p_tch_cal

    ev_oof_raw = probs_to_ev_bps(raw_sl_oof, raw_to_oof, raw_tp_oof, oof_sig_arr, side, mean_to_ret)
    ev_oof_cal = probs_to_ev_bps(cal_sl_oof, cal_to_oof, cal_tp_oof, oof_sig_arr, side, mean_to_ret)

    print(f"\n[OOF {side.upper()}] w_dir(CB,LGB,XGB,GRU)={np.round(w_dir, 3).tolist()} | w_tch={np.round(w_tch, 3).tolist()}")
    print(f"  Raw DirAUC={directional_auc(oof_y_arr, raw_tp_oof, raw_sl_oof):.4f} | mean_to_ret={mean_to_ret*1e4:+.2f} bps")
    print_calibration_check("OOF RAW", oof_y_arr, raw_tp_oof, raw_sl_oof, ev_oof_raw)
    print_calibration_check("OOF CAL", oof_y_arr, cal_tp_oof, cal_sl_oof, ev_oof_cal)

    med_d = {k: int(np.median(v)) for k, v in dir_iters.items()}
    med_t = {k: int(np.median(v)) for k, v in tch_iters.items()}
    med_ep = max(2, int(np.median(gru_eps)))

    dev_t = dev_idx[y[dev_idx] != 1]
    (cb_d_fin, lgb_d_fin, xgb_d_fin), _ = fit_gbdt_dir_triplet(X_dir[dev_t], (y[dev_t] == 2).astype(np.int32), fixed_iters=med_d)
    (cb_t_fin, lgb_t_fin), _ = fit_touch_pair(X_tch[dev_idx], y_tch_all[dev_idx], fixed_iters=med_t)
    [te_d_gru], _ = fit_predict_gru_binary(
        make_seq_windows(seq_mat, seq_day, raw_idx_map[dev_t]), (y[dev_t] == 2).astype(np.int32),
        np.empty((0, SEQ_LEN, seq_mat.shape[1])), None, [make_seq_windows(seq_mat, seq_day, raw_idx_map[test_idx])],
        fixed_epochs=med_ep,
    )

    te_p_dir_raw = (
        w_dir[0] * cb_d_fin.predict_proba(X_dir[test_idx])[:, 1]
        + w_dir[1] * lgb_d_fin.predict_proba(X_dir[test_idx])[:, 1]
        + w_dir[2] * xgb_d_fin.predict_proba(X_dir[test_idx])[:, 1]
        + w_dir[3] * te_d_gru
    )
    te_p_tch_raw = w_tch[0] * cb_t_fin.predict_proba(X_tch[test_idx])[:, 1] + w_tch[1] * lgb_t_fin.predict_proba(X_tch[test_idx])[:, 1]
    te_p_dir_cal = cal_dir.predict(te_p_dir_raw)
    te_p_tch_cal = cal_tch.predict(te_p_tch_raw)

    raw_tp_te = te_p_tch_raw * te_p_dir_raw; raw_sl_te = te_p_tch_raw * (1.0 - te_p_dir_raw); raw_to_te = 1.0 - te_p_tch_raw
    cal_tp_te = te_p_tch_cal * te_p_dir_cal; cal_sl_te = te_p_tch_cal * (1.0 - te_p_dir_cal); cal_to_te = 1.0 - te_p_tch_cal
    te_sig_arr = sigma[test_idx]
    ev_te_raw = probs_to_ev_bps(raw_sl_te, raw_to_te, raw_tp_te, te_sig_arr, side, mean_to_ret)
    ev_te_cal = probs_to_ev_bps(cal_sl_te, cal_to_te, cal_tp_te, te_sig_arr, side, mean_to_ret)

    print(f"\n[HOLDOUT {side.upper()}] DirAUC={directional_auc(y[test_idx], raw_tp_te, raw_sl_te):.4f}")
    print_calibration_check("HOLDOUT CAL", y[test_idx], cal_tp_te, cal_sl_te, ev_te_cal)

    pl.DataFrame({
        "ts_utc_sec": oof_ts_s_arr, "raw_p_sl": raw_sl_oof, "raw_p_to": raw_to_oof, "raw_p_tp": raw_tp_oof,
        "ev_raw_bps": ev_oof_raw, "cal_p_sl": cal_sl_oof, "cal_p_to": cal_to_oof, "cal_p_tp": cal_tp_oof, "ev_cal_bps": ev_oof_cal,
    }).sort("ts_utc_sec").write_parquet(ARTIFACTS_DIR / f"gbdt_oof_{side}.parquet")

    pl.DataFrame({
        "ts_utc_sec": ts_start[test_idx], "raw_p_sl": raw_sl_te, "raw_p_to": raw_to_te, "raw_p_tp": raw_tp_te,
        "ev_raw_bps": ev_te_raw, "cal_p_sl": cal_sl_te, "cal_p_to": cal_to_te, "cal_p_tp": cal_tp_te, "ev_cal_bps": ev_te_cal,
    }).sort("ts_utc_sec").write_parquet(ARTIFACTS_DIR / f"gbdt_holdout_{side}.parquet")

    return {
        "w_dir": w_dir.tolist(), "w_tch": w_tch.tolist(),
        "median_dir_iters": med_d, "median_tch_iters": med_t, "gru_epochs": med_ep,
        "mean_to_ret": mean_to_ret,
        "low_vol_q25": float(np.nanpercentile(sigma[dev_idx], 25)),
        "high_vol_q95": float(np.nanpercentile(sigma[dev_idx], 95)),
    }


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    ml_df = pl.read_parquet(ML_DATASET_FILE).sort("ts_utc")
    raw_df = pl.read_parquet(RAW_DATASET_FILE).sort("ts_utc")

    seq_mat, raw_ts_sec, seq_day = build_stationary_sequences(raw_df)
    ml_ts_sec = ml_df["ts_utc"].dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").to_numpy()
    raw_idx_map = np.searchsorted(raw_ts_sec, ml_ts_sec)
    raw_idx_map = np.where((raw_idx_map < len(raw_ts_sec)) & (raw_ts_sec[np.minimum(raw_idx_map, len(raw_ts_sec) - 1)] == ml_ts_sec), raw_idx_map, -1)

    all_cols = [c for c in ml_df.columns if c not in META_COLS]
    touch_cols = [c for c in all_cols if c not in DROP_NONSTAT_COMMON and not c.startswith(RAW_VOL_PREFIXES)]
    dir_cols = [c for c in touch_cols if c not in DROP_TIME_FOR_DIR]
    print(f"Features: total={len(all_cols)} -> touch={len(touch_cols)} | dir={len(dir_cols)}")

    meta = {"dir_cols": dir_cols, "touch_cols": touch_cols, "horizon_mins": HORIZON_MINS, "roundtrip_cost": ROUNDTRIP_COST}
    for side in ["long", "short"]:
        meta[side] = process_side(side, ml_df, dir_cols, touch_cols, seq_mat, seq_day, raw_idx_map)

    (ARTIFACTS_DIR / "ensemble_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nВсе артефакты сохранены в {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
