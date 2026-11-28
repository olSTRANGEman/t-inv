import json
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import polars as pl
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

ML_DATASET_FILE = Path("data/processed/ml_dataset_imoexf_1m.parquet")
ARTIFACTS_DIR = Path("models/gbdt_ensemble")

HORIZON_MINS = 30
ROUNDTRIP_COST = 0.0004
TEST_FRACTION = 0.20
N_CV_SPLITS = 5
EMBARGO_HOURS = 24
RANDOM_SEED = 42

SIDE_CONFIG = {
    "long": {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000214},
    "short": {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000283},
}

META_COLS = {
    "ts_utc",
    "ts_msk",
    "trade_date",
    "target_long",
    "target_short",
    "t_end_long_utc",
    "t_end_short_utc",
    "realized_ret_long",
    "realized_ret_short",
    "has_spot",
}


def directional_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    touched = y_true != 1
    if touched.sum() < 10:
        return 0.5
    y_dir = (y_true[touched] == 2).astype(int)
    p_cond = probs[touched, 2] / (probs[touched, 2] + probs[touched, 0] + 1e-12)
    return float(roc_auc_score(y_dir, p_cond))


def probs_to_ev_bps(probs: np.ndarray, sigma: np.ndarray, side: str) -> np.ndarray:
    cfg = SIDE_CONFIG[side]
    sqrt_h = np.sqrt(float(HORIZON_MINS))
    vol = np.maximum(np.nan_to_num(sigma, nan=cfg["min_sigma"]), cfg["min_sigma"]) * sqrt_h
    return (
        probs[:, 2] * (cfg["tp"] * vol)
        - probs[:, 0] * (cfg["sl"] * vol + ROUNDTRIP_COST)
        - probs[:, 1] * ROUNDTRIP_COST
    ) * 10000.0


def optimize_blend_weights(y_true: np.ndarray, probs_list: list[np.ndarray]) -> np.ndarray:
    """Подбирает неотрицательные веса бленда (sum=1) по минимуму MultiClass LogLoss."""
    m = len(probs_list)
    init_w = np.ones(m, dtype=np.float64) / m

    def loss_fn(w):
        w_norm = w / np.sum(w)
        blend = sum(w_norm[i] * probs_list[i] for i in range(m))
        return float(log_loss(y_true, blend, labels=[0, 1, 2]))

    res = minimize(
        loss_fn,
        x0=init_w,
        bounds=[(0.0, 1.0)] * m,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
    )
    if res.success:
        w_opt = np.clip(res.x, 0.0, 1.0)
        return w_opt / np.sum(w_opt)
    return init_w


class LogOddsMatrixCalibrator:
    """Многоклассовая пост-калибровка (Matrix Scaling) в пространстве log(p)."""

    def __init__(self, c_reg: float = 0.5):
        self.clf = LogisticRegression(C=c_reg, max_iter=500, random_state=RANDOM_SEED)

    @staticmethod
    def _to_features(probs: np.ndarray) -> np.ndarray:
        return np.log(np.clip(probs, 1e-6, 1.0))

    def fit(self, probs: np.ndarray, y_true: np.ndarray):
        self.clf.fit(self._to_features(probs), y_true)
        return self

    def predict_proba(self, probs: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(self._to_features(probs))


def calibrate_oof_nested(
    oof_probs: np.ndarray,
    oof_y: np.ndarray,
    oof_fold: np.ndarray,
    oof_ts_s: np.ndarray,
    oof_ts_e: np.ndarray,
    embargo_sec: int,
) -> tuple[np.ndarray, LogOddsMatrixCalibrator]:
    """
    Строит калиброванные OOF-вероятности:
    - для фолдов 2..N калибратор обучается на фолдах < k с соблюдением эмбарго;
    - для фолда 1 используется первый доступный последующий фолд (с эмбарго),
      чтобы сохранить полный размер OOF без утечек внутри фолда.
    """
    cal_oof = np.empty_like(oof_probs)

    for f in range(1, N_CV_SPLITS + 1):
        val_mask = oof_fold == f
        if f > 1:
            first_ts = oof_ts_s[val_mask][0]
            tr_mask = (oof_fold < f) & (oof_ts_e < (first_ts - embargo_sec))
        else:
            last_ts = oof_ts_e[val_mask][-1]
            tr_mask = (oof_fold > 1) & (oof_ts_s > (last_ts + embargo_sec))

        cal = LogOddsMatrixCalibrator(c_reg=0.5).fit(oof_probs[tr_mask], oof_y[tr_mask])
        cal_oof[val_mask] = cal.predict_proba(oof_probs[val_mask])

    final_cal = LogOddsMatrixCalibrator(c_reg=0.5).fit(oof_probs, oof_y)
    return cal_oof, final_cal


def fit_gbdt_triplet(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    fixed_iters: dict[str, int] | None = None,
):
    is_cv = X_val is not None and y_val is not None

    # 1. CatBoost
    cb_iters = 1400 if is_cv else fixed_iters["cb"]
    cb = CatBoostClassifier(
        loss_function="MultiClass",
        eval_metric="MultiClass",
        iterations=cb_iters,
        learning_rate=0.03,
        depth=4,
        l2_leaf_reg=15.0,
        min_data_in_leaf=600,
        random_strength=2.0,
        border_count=64,
        bootstrap_type="Bayesian",
        bagging_temperature=0.8,
        random_seed=RANDOM_SEED,
        thread_count=-1,
        verbose=False,
        allow_writing_files=False,
    )
    if is_cv:
        cb.fit(Pool(X_tr, y_tr), eval_set=Pool(X_val, y_val), early_stopping_rounds=80, verbose=False)
        best_cb = max(100, int(cb.get_best_iteration()))
    else:
        cb.fit(Pool(X_tr, y_tr), verbose=False)
        best_cb = cb_iters

    # 2. LightGBM
    lgb_iters = 1400 if is_cv else fixed_iters["lgb"]
    lgbm = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=lgb_iters,
        learning_rate=0.025,
        num_leaves=15,
        max_depth=4,
        min_child_samples=600,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=5.0,
        reg_lambda=15.0,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )
    if is_cv:
        lgbm.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(80, verbose=False)],
        )
        best_lgb = max(100, int(lgbm.best_iteration_))
    else:
        lgbm.fit(X_tr, y_tr)
        best_lgb = lgb_iters

    # 3. XGBoost
    xgb_iters = 1400 if is_cv else fixed_iters["xgb"]
    xgbm = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        n_estimators=xgb_iters,
        learning_rate=0.025,
        max_depth=4,
        min_child_weight=400,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=5.0,
        reg_lambda=15.0,
        tree_method="hist",
        early_stopping_rounds=80 if is_cv else None,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    if is_cv:
        xgbm.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        best_xgb = max(100, int(xgbm.best_iteration))
    else:
        xgbm.fit(X_tr, y_tr, verbose=False)
        best_xgb = xgb_iters

    iters_used = {"cb": best_cb, "lgb": best_lgb, "xgb": best_xgb}
    return (cb, lgbm, xgbm), iters_used


def print_calibration_check(label: str, y_true: np.ndarray, probs: np.ndarray, ev_bps: np.ndarray):
    print(f"\n  Калибровка [{label}]:")
    bins = [(-999.0, 0.0, "EV < 0.0"), (0.0, 1.5, "0.0 .. +1.5"), (1.5, 999.0, "EV >= +1.5")]
    for lo_b, hi_b, b_name in bins:
        m = (ev_bps >= lo_b) & (ev_bps < hi_b)
        if m.sum() == 0:
            continue
        emp_tp = (y_true[m] == 2).mean()
        emp_sl = (y_true[m] == 0).mean()
        print(
            f"    {b_name:<12s} (n={m.sum():6d}) | "
            f"TP: pred={probs[m, 2].mean():.3f} fact={emp_tp:.3f} (diff={emp_tp - probs[m, 2].mean():+.3f}) | "
            f"SL: pred={probs[m, 0].mean():.3f} fact={emp_sl:.3f}"
        )


def process_side(side: str, ml_df: pl.DataFrame, feature_cols: list[str]) -> dict:
    print(f"\n{'=' * 96}")
    print(f"ОБУЧЕНИЕ АНСАМБЛЯ CATBOOST + LIGHTGBM + XGBOOST + КАЛИБРОВКА | {side.upper()}")
    print(f"{'=' * 96}")

    X = ml_df.select([pl.col(c).cast(pl.Float32) for c in feature_cols]).to_numpy()
    y = ml_df[f"target_{side}"].to_numpy().astype(np.int32) + 1
    sigma = ml_df["imoexf_vol_gk_60"].to_numpy().astype(np.float64)

    ts_start = ml_df["ts_utc"].dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").to_numpy()
    ts_end = ml_df[f"t_end_{side}_utc"].dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").to_numpy()

    n = len(y)
    test_start_idx = int(n * (1.0 - TEST_FRACTION))
    embargo_sec = EMBARGO_HOURS * 3600
    idx = np.arange(n)

    dev_idx = np.where((idx < test_start_idx) & (ts_end < (ts_start[test_start_idx] - embargo_sec)))[0]
    test_idx = np.where(idx >= test_start_idx)[0]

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
    oof_cb_p, oof_lgb_p, oof_xgb_p = [], [], []
    iter_history = {"cb": [], "lgb": [], "xgb": []}

    for fold_id, (tr_i, val_i) in enumerate(cv_splits, 1):
        (cb_m, lgb_m, xgb_m), best_iters = fit_gbdt_triplet(
            X[tr_i], y[tr_i], X[val_i], y[val_i]
        )
        for k in iter_history:
            iter_history[k].append(best_iters[k])

        p_cb = cb_m.predict_proba(X[val_i])
        p_lgb = lgb_m.predict_proba(X[val_i])
        p_xgb = xgb_m.predict_proba(X[val_i])

        oof_fold.append(np.full(len(val_i), fold_id, dtype=np.int32))
        oof_ts_s.append(ts_start[val_i])
        oof_ts_e.append(ts_end[val_i])
        oof_y.append(y[val_i])
        oof_sig.append(sigma[val_i])
        oof_cb_p.append(p_cb)
        oof_lgb_p.append(p_lgb)
        oof_xgb_p.append(p_xgb)

        print(
            f"  Fold {fold_id}/{N_CV_SPLITS} | "
            f"CB={log_loss(y[val_i], p_cb):.4f} (it={best_iters['cb']}) | "
            f"LGB={log_loss(y[val_i], p_lgb):.4f} (it={best_iters['lgb']}) | "
            f"XGB={log_loss(y[val_i], p_xgb):.4f} (it={best_iters['xgb']})"
        )

    oof_fold_arr = np.concatenate(oof_fold)
    oof_ts_s_arr = np.concatenate(oof_ts_s)
    oof_ts_e_arr = np.concatenate(oof_ts_e)
    oof_y_arr = np.concatenate(oof_y)
    oof_sig_arr = np.concatenate(oof_sig)
    oof_cb_arr = np.vstack(oof_cb_p)
    oof_lgb_arr = np.vstack(oof_lgb_p)
    oof_xgb_arr = np.vstack(oof_xgb_p)

    weights = optimize_blend_weights(oof_y_arr, [oof_cb_arr, oof_lgb_arr, oof_xgb_arr])
    oof_raw_blend = weights[0] * oof_cb_arr + weights[1] * oof_lgb_arr + weights[2] * oof_xgb_arr

    oof_cal_blend, final_calibrator = calibrate_oof_nested(
        oof_raw_blend, oof_y_arr, oof_fold_arr, oof_ts_s_arr, oof_ts_e_arr, embargo_sec
    )

    print(f"\n[OOF ИТОГИ {side.upper()}] Оптимальные веса [CB, LGB, XGB]: {np.round(weights, 3).tolist()}")
    print(f"  CatBoost        -> LogLoss: {log_loss(oof_y_arr, oof_cb_arr):.4f} | DirAUC: {directional_auc(oof_y_arr, oof_cb_arr):.4f}")
    print(f"  LightGBM        -> LogLoss: {log_loss(oof_y_arr, oof_lgb_arr):.4f} | DirAUC: {directional_auc(oof_y_arr, oof_lgb_arr):.4f}")
    print(f"  XGBoost         -> LogLoss: {log_loss(oof_y_arr, oof_xgb_arr):.4f} | DirAUC: {directional_auc(oof_y_arr, oof_xgb_arr):.4f}")
    print(f"  Raw Blend       -> LogLoss: {log_loss(oof_y_arr, oof_raw_blend):.4f} | DirAUC: {directional_auc(oof_y_arr, oof_raw_blend):.4f}")
    print(f"  CalibratedBlend -> LogLoss: {log_loss(oof_y_arr, oof_cal_blend):.4f} | DirAUC: {directional_auc(oof_y_arr, oof_cal_blend):.4f}")

    ev_oof_raw = probs_to_ev_bps(oof_raw_blend, oof_sig_arr, side)
    ev_oof_cal = probs_to_ev_bps(oof_cal_blend, oof_sig_arr, side)
    print_calibration_check("OOF ДО КАЛИБРОВКИ", oof_y_arr, oof_raw_blend, ev_oof_raw)
    print_calibration_check("OOF ПОСЛЕ КАЛИБРОВКИ", oof_y_arr, oof_cal_blend, ev_oof_cal)

    # Финальное обучение на всем Dev по медиане лучших итераций
    median_iters = {k: int(np.median(v)) for k, v in iter_history.items()}
    (cb_fin, lgb_fin, xgb_fin), _ = fit_gbdt_triplet(
        X[dev_idx], y[dev_idx], fixed_iters=median_iters
    )

    te_cb = cb_fin.predict_proba(X[test_idx])
    te_lgb = lgb_fin.predict_proba(X[test_idx])
    te_xgb = xgb_fin.predict_proba(X[test_idx])
    te_raw_blend = weights[0] * te_cb + weights[1] * te_lgb + weights[2] * te_xgb
    te_cal_blend = final_calibrator.predict_proba(te_raw_blend)

    te_y_arr = y[test_idx]
    te_sig_arr = sigma[test_idx]
    ev_te_raw = probs_to_ev_bps(te_raw_blend, te_sig_arr, side)
    ev_te_cal = probs_to_ev_bps(te_cal_blend, te_sig_arr, side)

    print(f"\n[HOLDOUT ИТОГИ {side.upper()}] (iters={median_iters}):")
    print(f"  CatBoost        -> LogLoss: {log_loss(te_y_arr, te_cb):.4f} | DirAUC: {directional_auc(te_y_arr, te_cb):.4f}")
    print(f"  LightGBM        -> LogLoss: {log_loss(te_y_arr, te_lgb):.4f} | DirAUC: {directional_auc(te_y_arr, te_lgb):.4f}")
    print(f"  XGBoost         -> LogLoss: {log_loss(te_y_arr, te_xgb):.4f} | DirAUC: {directional_auc(te_y_arr, te_xgb):.4f}")
    print(f"  Raw Blend       -> LogLoss: {log_loss(te_y_arr, te_raw_blend):.4f} | DirAUC: {directional_auc(te_y_arr, te_raw_blend):.4f}")
    print(f"  CalibratedBlend -> LogLoss: {log_loss(te_y_arr, te_cal_blend):.4f} | DirAUC: {directional_auc(te_y_arr, te_cal_blend):.4f}")
    print_calibration_check("HOLDOUT ПОСЛЕ КАЛИБРОВКИ", te_y_arr, te_cal_blend, ev_te_cal)

    # Сохранение моделей, калибратора и таблиц прогнозов
    cb_fin.save_model(str(ARTIFACTS_DIR / f"cb_{side}.cbm"))
    joblib.dump(lgb_fin, ARTIFACTS_DIR / f"lgb_{side}.joblib")
    xgb_fin.save_model(str(ARTIFACTS_DIR / f"xgb_{side}.json"))
    joblib.dump(final_calibrator, ARTIFACTS_DIR / f"calibrator_{side}.joblib")

    oof_out = pl.DataFrame({
        "ts_utc_sec": oof_ts_s_arr,
        "raw_p_sl": oof_raw_blend[:, 0],
        "raw_p_to": oof_raw_blend[:, 1],
        "raw_p_tp": oof_raw_blend[:, 2],
        "ev_raw_bps": ev_oof_raw,
        "cal_p_sl": oof_cal_blend[:, 0],
        "cal_p_to": oof_cal_blend[:, 1],
        "cal_p_tp": oof_cal_blend[:, 2],
        "ev_cal_bps": ev_oof_cal,
    }).sort("ts_utc_sec")

    holdout_out = pl.DataFrame({
        "ts_utc_sec": ts_start[test_idx],
        "raw_p_sl": te_raw_blend[:, 0],
        "raw_p_to": te_raw_blend[:, 1],
        "raw_p_tp": te_raw_blend[:, 2],
        "ev_raw_bps": ev_te_raw,
        "cal_p_sl": te_cal_blend[:, 0],
        "cal_p_to": te_cal_blend[:, 1],
        "cal_p_tp": te_cal_blend[:, 2],
        "ev_cal_bps": ev_te_cal,
    }).sort("ts_utc_sec")

    oof_out.write_parquet(ARTIFACTS_DIR / f"gbdt_oof_{side}.parquet")
    holdout_out.write_parquet(ARTIFACTS_DIR / f"gbdt_holdout_{side}.parquet")

    return {"weights": weights.tolist(), "median_iters": median_iters}


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    ml_df = pl.read_parquet(ML_DATASET_FILE).sort("ts_utc")
    feature_cols = [c for c in ml_df.columns if c not in META_COLS]

    meta = {"feature_cols": feature_cols, "horizon_mins": HORIZON_MINS, "roundtrip_cost": ROUNDTRIP_COST}
    for side in ["long", "short"]:
        meta[side] = process_side(side, ml_df, feature_cols)

    (ARTIFACTS_DIR / "ensemble_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nВсе артефакты GBDT-ансамбля сохранены в {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()