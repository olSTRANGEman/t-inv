from itertools import product
from pathlib import Path
import time
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
import torch.nn as nn
from catboost import CatBoostClassifier, Pool
from numba import njit
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import RobustScaler

ML_DATASET_FILE = Path("data/processed/ml_dataset_imoexf_1m.parquet")
RAW_DATASET_FILE = Path("data/processed/dataset_imoexf_1m.parquet")
ARTIFACTS_DIR = Path("models")

SIDES_TO_RUN = ["long", "short"]
HORIZON_MINS = 30
ROUNDTRIP_COST = 0.0004
EV_THRESHOLD_BPS = 1.5
BLEND_WEIGHTS_RNN = [0.0, 0.2, 0.3, 0.5, 1.0]
DEFAULT_BLEND_W_RNN = 0.3

TEST_FRACTION = 0.20
N_CV_SPLITS = 3
EMBARGO_HOURS = 24
RANDOM_SEED = 42

RNN_ARCH = "GRU"          # "GRU" или "LSTM"
SEQ_LEN = 30
NUM_LAYERS = 2
BATCH_SIZE = 512
EPOCHS = 8

PARAM_GRID = {
    "hidden_size": [32, 64],
    "dropout": [0.3, 0.5],
    "weight_decay": [1e-2, 5e-2],
    "lr": [5e-4, 1e-3],
}

SIDE_CONFIG = {
    "long": {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000214},
    "short": {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000283},
}

CB_PARAMS = {
    "loss_function": "MultiClass",
    "eval_metric": "MultiClass",
    "iterations": 1200,
    "learning_rate": 0.03,
    "depth": 4,
    "l2_leaf_reg": 15.0,
    "min_data_in_leaf": 600,
    "random_strength": 2.0,
    "border_count": 64,
    "bootstrap_type": "Bayesian",
    "bagging_temperature": 0.8,
    "random_seed": RANDOM_SEED,
    "verbose": False,
    "allow_writing_files": False,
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


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_raw_sequences(raw_df: pl.DataFrame, seq_len: int):
    eps = 1e-9
    df = raw_df.sort("ts_utc").with_columns([
        pl.col("ts_msk").dt.date().alias("trade_date"),
        pl.col("ts_utc").dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").alias("ts_utc_sec"),
    ])

    vol_f = pl.col("imoexf_volume").cast(pl.Float64)
    v_mean_30 = vol_f.rolling_mean(30).over("trade_date")

    raw_feat_exprs = [
        (pl.col("imoexf_close") / pl.col("imoexf_open") - 1.0).alias("raw_body_ret"),
        (pl.col("imoexf_high") / (pl.col("imoexf_low") + eps) - 1.0).alias("raw_range"),
        ((pl.col("imoexf_close") - pl.col("imoexf_low")) / (pl.col("imoexf_high") - pl.col("imoexf_low") + eps)).alias("raw_clv"),
        (pl.col("imoexf_close") / pl.col("imoexf_close").shift(1).over("trade_date")).log().alias("raw_ret_1"),
        (vol_f / (v_mean_30 + eps)).alias("raw_rvol_30"),
    ]
    if "basis_rel" in df.columns:
        raw_feat_exprs.append(pl.col("basis_rel").alias("raw_basis_rel"))
    if "cnyrubf_close" in df.columns:
        raw_feat_exprs.append(
            (pl.col("cnyrubf_close") / pl.col("cnyrubf_close").shift(1).over("trade_date")).log().alias("raw_cny_ret_1")
        )
    if "usdrubf_close" in df.columns:
        raw_feat_exprs.append(
            (pl.col("usdrubf_close") / pl.col("usdrubf_close").shift(1).over("trade_date")).log().alias("raw_usd_ret_1")
        )

    df = df.with_columns(raw_feat_exprs)
    seq_cols = [c for c in df.columns if c.startswith("raw_")]

    seq_mat = df.select([pl.col(c).fill_null(0.0).fill_nan(0.0).cast(pl.Float32) for c in seq_cols]).to_numpy()
    ts_arr = df["ts_utc_sec"].to_numpy()
    dates = df["trade_date"].to_list()

    n = len(df)
    n_f = len(seq_cols)
    seqs = np.zeros((n, seq_len, n_f), dtype=np.float32)
    valid_seq = np.zeros(n, dtype=bool)

    run_len = 0
    prev_date = None
    for i in range(n):
        d = dates[i]
        if d == prev_date:
            run_len += 1
        else:
            run_len = 1
            prev_date = d

        if run_len >= seq_len:
            seqs[i] = seq_mat[i - seq_len + 1 : i + 1]
            valid_seq[i] = True

    return ts_arr, seqs, valid_seq, seq_cols


class SequenceClassifier(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float, arch: str):
        super().__init__()
        rnn_cls = nn.GRU if arch.upper() == "GRU" else nn.LSTM
        eff_dropout = dropout if num_layers > 1 else 0.0
        self.rnn = rnn_cls(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=eff_dropout,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 3)

    def forward(self, x):
        out, _ = self.rnn(x)
        last_hidden = out[:, -1, :]
        h = self.drop(self.norm(last_hidden))
        return self.head(h)


def fit_scale_seqs(train_seqs: np.ndarray, val_seqs: np.ndarray):
    n_tr, t_len, n_f = train_seqs.shape
    scaler = RobustScaler()
    tr_2d = scaler.fit_transform(train_seqs.reshape(-1, n_f))
    tr_scaled = np.clip(tr_2d, -10.0, 10.0).reshape(n_tr, t_len, n_f).astype(np.float32)

    n_va = val_seqs.shape[0]
    va_2d = scaler.transform(val_seqs.reshape(-1, n_f))
    va_scaled = np.clip(va_2d, -10.0, 10.0).reshape(n_va, t_len, n_f).astype(np.float32)
    return tr_scaled, va_scaled


def predict_rnn_batched(
    model: nn.Module,
    seqs_scaled: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    model.eval()
    n = len(seqs_scaled)
    probs_out = np.empty((n, 3), dtype=np.float64)

    with torch.no_grad():
        for start in range(0, n, batch_size):
            xb = torch.from_numpy(seqs_scaled[start : start + batch_size]).to(device, non_blocking=True)
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(xb)
            else:
                logits = model(xb)
            probs_out[start : start + batch_size] = torch.softmax(logits.float(), dim=-1).cpu().numpy()

    row_sums = probs_out.sum(axis=1, keepdims=True)
    probs_out = np.where(row_sums > 0.0, probs_out / row_sums, 1.0 / 3.0)
    return probs_out


def directional_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    touched = y_true != 1
    if touched.sum() < 10:
        return 0.5
    y_dir = (y_true[touched] == 2).astype(int)
    p_cond = probs[touched, 2] / (probs[touched, 2] + probs[touched, 0] + 1e-12)
    return float(roc_auc_score(y_dir, p_cond))


def probs_to_ev_bps(probs: np.ndarray, sigma: np.ndarray, horizon: int, tp_mult: float, sl_mult: float, min_sigma: float, cost: float) -> np.ndarray:
    sqrt_h = np.sqrt(float(horizon))
    vol = np.maximum(np.nan_to_num(sigma, nan=min_sigma), min_sigma) * sqrt_h
    p_sl = probs[:, 0]
    p_to = probs[:, 1]
    p_tp = probs[:, 2]
    return (p_tp * (tp_mult * vol) - p_sl * (sl_mult * vol + cost) - p_to * cost) * 10000.0


def run_rnn_stage(
    stage_name: str,
    tr_seqs: np.ndarray,
    tr_y: np.ndarray,
    eval_seqs: np.ndarray,
    eval_y: np.ndarray,
    params: dict,
    device: torch.device,
    verbose_epochs: bool = True,
) -> tuple[np.ndarray, dict[str, list[float]]]:
    tr_s, ev_s = fit_scale_seqs(tr_seqs, eval_seqs)
    n_f = tr_s.shape[-1]

    model = SequenceClassifier(
        input_size=n_f,
        hidden_size=params["hidden_size"],
        num_layers=NUM_LAYERS,
        dropout=params["dropout"],
        arch=RNN_ARCH,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=params["lr"],
        weight_decay=params["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.6, patience=2
    )
    criterion = nn.CrossEntropyLoss()

    x_tr_t = torch.from_numpy(tr_s)
    y_tr_t = torch.from_numpy(tr_y).long()

    best_loss = float("inf")
    best_probs = None
    n_tr = len(tr_y)

    history = {
        "train_loss": [],
        "eval_loss": [],
        "eval_dir_auc": [],
        "lr": [],
    }

    if verbose_epochs:
        print(f"\n  [{stage_name} | {RNN_ARCH}] Старт обучения ({EPOCHS} эпох):")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(n_tr)
        batch_losses = []

        for start in range(0, n_tr, BATCH_SIZE):
            idx_b = perm[start : start + BATCH_SIZE]
            xb = x_tr_t[idx_b].to(device, non_blocking=True)
            yb = y_tr_t[idx_b].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(xb)
                    loss = criterion(logits, yb)
            else:
                logits = model(xb)
                loss = criterion(logits, yb)

            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))

        tr_loss_epoch = float(np.mean(batch_losses))
        ev_probs = predict_rnn_batched(model, ev_s, device, batch_size=max(BATCH_SIZE, 1024))
        ev_loss_epoch = float(log_loss(eval_y, ev_probs, labels=[0, 1, 2]))
        ev_d_auc_epoch = directional_auc(eval_y, ev_probs)
        cur_lr = float(optimizer.param_groups[0]["lr"])

        scheduler.step(ev_loss_epoch)

        history["train_loss"].append(tr_loss_epoch)
        history["eval_loss"].append(ev_loss_epoch)
        history["eval_dir_auc"].append(ev_d_auc_epoch)
        history["lr"].append(cur_lr)

        is_best = ev_loss_epoch < best_loss
        if is_best:
            best_loss = ev_loss_epoch
            best_probs = ev_probs

        if verbose_epochs:
            mark = " *" if is_best else ""
            print(
                f"    Epoch {epoch:2d}/{EPOCHS:2d} | lr={cur_lr:.1e} | "
                f"Train Loss: {tr_loss_epoch:.4f} | Eval LogLoss: {ev_loss_epoch:.4f} | "
                f"Eval DirAUC: {ev_d_auc_epoch:.4f}{mark}"
            )

    del model, optimizer, scheduler, x_tr_t, y_tr_t
    if device.type == "cuda":
        torch.cuda.empty_cache()

    assert best_probs is not None
    return best_probs, history


def plot_rnn_learning_curves(
    fold_histories: list[dict[str, list[float]]],
    final_history: dict[str, list[float]],
    out_path: Path,
    title: str,
):
    epochs = np.arange(1, len(final_history["train_loss"]) + 1)

    cv_train = np.mean([np.array(h["train_loss"]) for h in fold_histories], axis=0)
    cv_val = np.mean([np.array(h["eval_loss"]) for h in fold_histories], axis=0)
    cv_auc = np.mean([np.array(h["eval_dir_auc"]) for h in fold_histories], axis=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle(title, fontsize=12)

    ax1.plot(epochs, cv_train, marker="o", linestyle="--", label="CV Mean Train Loss")
    ax1.plot(epochs, cv_val, marker="o", label="CV Mean Val LogLoss")
    ax1.plot(epochs, final_history["eval_loss"], marker="s", label="Final Holdout LogLoss")
    ax1.set_title("Loss по эпохам")
    ax1.set_xlabel("Эпоха")
    ax1.set_ylabel("MultiLogLoss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, cv_auc, marker="o", label="CV Mean DirAUC")
    ax2.plot(epochs, final_history["eval_dir_auc"], marker="s", label="Final Holdout DirAUC")
    ax2.axhline(0.5, color="gray", linestyle=":", linewidth=1, label="Случайный уровень (0.50)")
    ax2.set_title("Directional AUC (TP vs SL) по эпохам")
    ax2.set_xlabel("Эпоха")
    ax2.set_ylabel("ROC-AUC")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\n  График обучения сохранен в: {out_path}")


@njit
def sim_single_side_open_next(
    ts_sec_arr: np.ndarray,
    open_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
    sigma_arr: np.ndarray,
    day_id_arr: np.ndarray,
    ev_bps_arr: np.ndarray,
    thr_bps: float,
    is_long: bool,
    horizon: int,
    tp_mult: float,
    sl_mult: float,
    min_sigma: float,
    cost: float,
):
    n = len(close_arr)
    sqrt_h = np.sqrt(float(horizon))
    rets = np.empty(n, dtype=np.float64)
    count = 0
    busy_until = -1

    for i in range(n):
        if ts_sec_arr[i] <= busy_until:
            continue
        ev_val = ev_bps_arr[i]
        if np.isnan(ev_val) or ev_val < thr_bps:
            continue

        entry_i = i + 1
        if entry_i >= n or day_id_arr[entry_i] != day_id_arr[i]:
            continue

        entry_price = open_arr[entry_i]
        if np.isnan(entry_price) or entry_price <= 0.0:
            continue

        sig_val = sigma_arr[i]
        if np.isnan(sig_val):
            sig_val = min_sigma
        vol = max(sig_val, min_sigma) * sqrt_h

        if is_long:
            tp_price = entry_price * (1.0 + tp_mult * vol + cost)
            sl_price = entry_price * (1.0 - sl_mult * vol)
        else:
            tp_price = entry_price * (1.0 - tp_mult * vol - cost)
            sl_price = entry_price * (1.0 + sl_mult * vol)

        res = 0
        exit_i = entry_i
        for j in range(0, horizon + 1):
            idx = entry_i + j
            if idx >= n or day_id_arr[idx] != day_id_arr[entry_i]:
                break
            exit_i = idx
            if is_long:
                if low_arr[idx] <= sl_price:
                    res = -1
                    break
                if high_arr[idx] >= tp_price:
                    res = 1
                    break
            else:
                if high_arr[idx] >= sl_price:
                    res = -1
                    break
                if low_arr[idx] <= tp_price:
                    res = 1
                    break

        if res == 1:
            net_r = tp_mult * vol
        elif res == -1:
            net_r = -(sl_mult * vol + cost)
        else:
            raw_r = (close_arr[exit_i] - entry_price) / entry_price if is_long else (entry_price - close_arr[exit_i]) / entry_price
            net_r = raw_r - cost

        rets[count] = net_r
        count += 1
        busy_until = ts_sec_arr[exit_i]

    return rets[:count]


@njit
def sim_combined_open_next(
    ts_sec_arr: np.ndarray,
    open_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
    sigma_arr: np.ndarray,
    day_id_arr: np.ndarray,
    ev_long_arr: np.ndarray,
    ev_short_arr: np.ndarray,
    thr_bps: float,
    horizon: int,
    tp_l: float,
    sl_l: float,
    min_sig_l: float,
    tp_s: float,
    sl_s: float,
    min_sig_s: float,
    cost: float,
):
    n = len(close_arr)
    sqrt_h = np.sqrt(float(horizon))
    rets = np.empty(n, dtype=np.float64)
    sides = np.empty(n, dtype=np.int8)
    count = 0
    busy_until = -1

    for i in range(n):
        if ts_sec_arr[i] <= busy_until:
            continue
        ok_l = (not np.isnan(ev_long_arr[i])) and (ev_long_arr[i] >= thr_bps)
        ok_s = (not np.isnan(ev_short_arr[i])) and (ev_short_arr[i] >= thr_bps)
        if not ok_l and not ok_s:
            continue

        is_long = (ev_long_arr[i] >= ev_short_arr[i]) if (ok_l and ok_s) else ok_l

        entry_i = i + 1
        if entry_i >= n or day_id_arr[entry_i] != day_id_arr[i]:
            continue

        entry_price = open_arr[entry_i]
        if np.isnan(entry_price) or entry_price <= 0.0:
            continue

        sig_val = sigma_arr[i]
        min_sig = min_sig_l if is_long else min_sig_s
        tp_m = tp_l if is_long else tp_s
        sl_m = sl_l if is_long else sl_s

        if np.isnan(sig_val):
            sig_val = min_sig
        vol = max(sig_val, min_sig) * sqrt_h

        if is_long:
            tp_price = entry_price * (1.0 + tp_m * vol + cost)
            sl_price = entry_price * (1.0 - sl_m * vol)
        else:
            tp_price = entry_price * (1.0 - tp_m * vol - cost)
            sl_price = entry_price * (1.0 + sl_m * vol)

        res = 0
        exit_i = entry_i
        for j in range(0, horizon + 1):
            idx = entry_i + j
            if idx >= n or day_id_arr[idx] != day_id_arr[entry_i]:
                break
            exit_i = idx
            if is_long:
                if low_arr[idx] <= sl_price:
                    res = -1
                    break
                if high_arr[idx] >= tp_price:
                    res = 1
                    break
            else:
                if high_arr[idx] >= sl_price:
                    res = -1
                    break
                if low_arr[idx] <= tp_price:
                    res = 1
                    break

        if res == 1:
            net_r = tp_m * vol
        elif res == -1:
            net_r = -(sl_m * vol + cost)
        else:
            raw_r = (close_arr[exit_i] - entry_price) / entry_price if is_long else (entry_price - close_arr[exit_i]) / entry_price
            net_r = raw_r - cost

        rets[count] = net_r
        sides[count] = 1 if is_long else -1
        count += 1
        busy_until = ts_sec_arr[exit_i]

    return rets[:count], sides[:count]


def calc_metrics(rets: np.ndarray) -> dict[str, float]:
    if len(rets) == 0:
        return {"n": 0, "avg_bps": 0.0, "total_pct": 0.0, "pf": 0.0, "max_dd_pct": 0.0}
    cum_r = np.cumsum(rets)
    peak = np.maximum.accumulate(np.insert(cum_r, 0, 0.0))[1:]
    max_dd = float(np.min(cum_r - peak)) * 100.0
    w_s = float(rets[rets > 0].sum())
    l_s = float(-rets[rets < 0].sum())
    pf = float(w_s / l_s) if l_s > 0 else float("inf")
    return {
        "n": int(len(rets)),
        "avg_bps": float(rets.mean() * 10000.0),
        "total_pct": float(rets.sum() * 100.0),
        "pf": pf,
        "max_dd_pct": max_dd,
    }


def build_market_arrays(raw_df: pl.DataFrame):
    eps = 1e-9
    mkt = raw_df.sort("ts_utc").with_columns([
        pl.col("ts_msk").dt.date().alias("trade_date"),
        pl.col("ts_utc").dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").alias("ts_utc_sec"),
    ])
    gk_var = 0.5 * ((pl.col("imoexf_high") / (pl.col("imoexf_low") + eps)).log() ** 2) - (
        2.0 * np.log(2.0) - 1.0
    ) * ((pl.col("imoexf_close") / (pl.col("imoexf_open") + eps)).log() ** 2)
    mkt = mkt.with_columns([
        gk_var.alias("_gk_var"),
        pl.int_range(0, pl.len()).over("trade_date").alias("_b_idx"),
        pl.col("trade_date").rank("dense").cast(pl.Int32).alias("day_id"),
    ]).with_columns(
        pl.when(pl.col("_b_idx") >= 59)
        .then(pl.col("_gk_var").rolling_mean(60).over("trade_date").clip(lower_bound=0.0).sqrt())
        .otherwise(None)
        .alias("vol_gk_60")
    )
    return mkt


def run_side_experiment(
    side: str,
    ml_df: pl.DataFrame,
    raw_df: pl.DataFrame,
    mkt: pl.DataFrame,
    seqs_all: np.ndarray,
    seq_map: dict[int, int],
    cb_cfg: dict,
    device: torch.device,
):
    cfg = SIDE_CONFIG[side]
    is_long = side == "long"

    feature_cols = [c for c in ml_df.columns if c not in META_COLS]
    X_tab = ml_df.select([pl.col(c).cast(pl.Float32) for c in feature_cols]).to_numpy()
    y_tab = ml_df[f"target_{side}"].to_numpy().astype(np.int32) + 1

    ts_start = ml_df["ts_utc"].dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").to_numpy()
    ts_end = ml_df[f"t_end_{side}_utc"].dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").to_numpy()

    seq_row_idx = np.array([seq_map.get(int(t), -1) for t in ts_start], dtype=np.int64)
    keep = seq_row_idx >= 0
    X_tab = X_tab[keep]
    y_tab = y_tab[keep]
    ts_start = ts_start[keep]
    ts_end = ts_end[keep]
    seqs = seqs_all[seq_row_idx[keep]]

    n = len(y_tab)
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

    oof_y, oof_cb = [], []
    for tr_i, val_i in cv_splits:
        cb_model = CatBoostClassifier(**cb_cfg)
        cb_model.fit(
            Pool(X_tab[tr_i], y_tab[tr_i]),
            eval_set=Pool(X_tab[val_i], y_tab[val_i]),
            early_stopping_rounds=80,
            verbose=False,
        )
        oof_y.append(y_tab[val_i])
        oof_cb.append(cb_model.predict_proba(X_tab[val_i]))

    oof_y_cat = np.concatenate(oof_y)
    oof_cb_cat = np.vstack(oof_cb)
    cb_cv_loss = log_loss(oof_y_cat, oof_cb_cat, labels=[0, 1, 2])
    cb_cv_auc = directional_auc(oof_y_cat, oof_cb_cat)

    keys = list(PARAM_GRID.keys())
    combos = [dict(zip(keys, vals)) for vals in product(*(PARAM_GRID[k] for k in keys))]

    print(f"\n{'=' * 92}")
    print(f"НАПРАВЛЕНИЕ: {side.upper()} | GRID SEARCH ({RNN_ARCH}, {len(combos)} комб., {N_CV_SPLITS} фолдов, {device})")
    print(f"Ориентир CatBoost CV -> LogLoss: {cb_cv_loss:.4f} | DirAUC: {cb_cv_auc:.4f}")
    print(f"{'=' * 92}")

    best_params = None
    best_cv_score = float("inf")
    best_fold_hists = None

    for idx_c, params in enumerate(combos, 1):
        t0 = time.perf_counter()
        fold_probs, fold_hists = [], []
        for f_i, (tr_i, val_i) in enumerate(cv_splits, 1):
            p_val, h_val = run_rnn_stage(
                f"{side.upper()} Grid {idx_c}/{len(combos)} Fold {f_i}",
                seqs[tr_i], y_tab[tr_i], seqs[val_i], y_tab[val_i],
                params=params, device=device, verbose_epochs=False,
            )
            fold_probs.append(p_val)
            fold_hists.append(h_val)

        all_p = np.vstack(fold_probs)
        cv_loss = float(log_loss(oof_y_cat, all_p, labels=[0, 1, 2]))
        cv_auc = float(directional_auc(oof_y_cat, all_p))
        elapsed = time.perf_counter() - t0

        mark = ""
        if cv_loss < best_cv_score:
            best_cv_score = cv_loss
            best_params = params
            best_fold_hists = fold_hists
            mark = " <- BEST"

        print(
            f"  [{idx_c:2d}/{len(combos):2d}] h={params['hidden_size']:2d} drop={params['dropout']:.1f} "
            f"wd={params['weight_decay']:.0e} lr={params['lr']:.0e} | "
            f"CV LogLoss: {cv_loss:.4f} | DirAUC: {cv_auc:.4f} | {elapsed:.1f}s{mark}"
        )

    assert best_params is not None and best_fold_hists is not None
    print(f"\n[{side.upper()}] Лучшие параметры RNN: {best_params} (CV LogLoss: {best_cv_score:.4f})")

    cb_final = CatBoostClassifier(**cb_cfg)
    cb_final.fit(Pool(X_tab[dev_idx], y_tab[dev_idx]), verbose=False)
    test_cb_probs = cb_final.predict_proba(X_tab[test_idx])

    test_rnn_probs, final_rnn_hist = run_rnn_stage(
        f"{side.upper()} Final Best RNN Dev -> Holdout Test",
        seqs[dev_idx], y_tab[dev_idx], seqs[test_idx], y_tab[test_idx],
        params=best_params, device=device, verbose_epochs=True,
    )

    curve_path = ARTIFACTS_DIR / f"rnn_grid_best_{side}_{RNN_ARCH.lower()}.png"
    plot_rnn_learning_curves(
        best_fold_hists,
        final_rnn_hist,
        curve_path,
        title=f"Best {RNN_ARCH} ({side.upper()}, h={best_params['hidden_size']}, wd={best_params['weight_decay']})",
    )

    ts_m = mkt["ts_utc_sec"].to_numpy()
    idx_map_m = {int(t): i for i, t in enumerate(ts_m)}
    test_m_idx = np.array([idx_map_m.get(int(t), -1) for t in ts_start[test_idx]], dtype=np.int64)
    valid_m = test_m_idx >= 0

    full_cb_probs = np.full((len(ts_m), 3), np.nan, dtype=np.float64)
    full_rnn_probs = np.full((len(ts_m), 3), np.nan, dtype=np.float64)
    full_cb_probs[test_m_idx[valid_m]] = test_cb_probs[valid_m]
    full_rnn_probs[test_m_idx[valid_m]] = test_rnn_probs[valid_m]

    open_arr = mkt["imoexf_open"].to_numpy().astype(np.float64)
    high_arr = mkt["imoexf_high"].to_numpy().astype(np.float64)
    low_arr = mkt["imoexf_low"].to_numpy().astype(np.float64)
    close_arr = mkt["imoexf_close"].to_numpy().astype(np.float64)
    sigma_arr = mkt["vol_gk_60"].to_numpy().astype(np.float64)
    day_id_arr = mkt["day_id"].to_numpy().astype(np.int32)

    print(f"\nHOLDOUT TEST БЛЕНДИНГ ({side.upper()}, Open[t+1], EV >= {EV_THRESHOLD_BPS:+.1f} б.п.):")
    ev_by_w = {}
    for w_rnn in BLEND_WEIGHTS_RNN:
        w_cb = 1.0 - w_rnn
        blend_probs = w_cb * full_cb_probs + w_rnn * full_rnn_probs
        ev_arr = probs_to_ev_bps(
            blend_probs, sigma_arr, HORIZON_MINS, cfg["tp"], cfg["sl"], cfg["min_sigma"], ROUNDTRIP_COST
        )
        ev_by_w[w_rnn] = ev_arr

        rets = sim_single_side_open_next(
            ts_m, open_arr, high_arr, low_arr, close_arr, sigma_arr, day_id_arr,
            ev_arr, EV_THRESHOLD_BPS, is_long, HORIZON_MINS,
            cfg["tp"], cfg["sl"], cfg["min_sigma"], ROUNDTRIP_COST,
        )
        m = calc_metrics(rets)
        tag = f"CB={w_cb:.1f} + {RNN_ARCH}={w_rnn:.1f}"
        print(
            f"  {tag:<22s} -> Сделок: {m['n']:3d} | Avg: {m['avg_bps']:+6.2f} б.п. | "
            f"Total: {m['total_pct']:+6.2f}% | PF: {m['pf']:4.2f} | MaxDD: {m['max_dd_pct']:+6.2f}%"
        )

    return {
        "ev_cb": ev_by_w[0.0],
        "ev_rnn": ev_by_w[1.0],
        "ev_blend": ev_by_w.get(DEFAULT_BLEND_W_RNN, ev_by_w[0.3]),
    }


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_gpu_cb = torch.cuda.is_available()

    cb_cfg = dict(CB_PARAMS)
    if use_gpu_cb:
        cb_cfg["task_type"] = "GPU"
        cb_cfg["devices"] = "0"
    else:
        cb_cfg["task_type"] = "CPU"
        cb_cfg["thread_count"] = -1

    ml_df = pl.read_parquet(ML_DATASET_FILE).sort("ts_utc")
    raw_df = pl.read_parquet(RAW_DATASET_FILE).sort("ts_utc")
    mkt = build_market_arrays(raw_df)

    ts_seq, seqs_all, valid_seq_all, _ = build_raw_sequences(raw_df, SEQ_LEN)
    seq_map = {int(ts): idx for idx, ts in enumerate(ts_seq) if valid_seq_all[idx]}

    results = {}
    for side in SIDES_TO_RUN:
        results[side] = run_side_experiment(
            side=side,
            ml_df=ml_df,
            raw_df=raw_df,
            mkt=mkt,
            seqs_all=seqs_all,
            seq_map=seq_map,
            cb_cfg=cb_cfg,
            device=device,
        )

    if "long" in results and "short" in results:
        ts_m = mkt["ts_utc_sec"].to_numpy()
        open_arr = mkt["imoexf_open"].to_numpy().astype(np.float64)
        high_arr = mkt["imoexf_high"].to_numpy().astype(np.float64)
        low_arr = mkt["imoexf_low"].to_numpy().astype(np.float64)
        close_arr = mkt["imoexf_close"].to_numpy().astype(np.float64)
        sigma_arr = mkt["vol_gk_60"].to_numpy().astype(np.float64)
        day_id_arr = mkt["day_id"].to_numpy().astype(np.int32)

        l_cfg = SIDE_CONFIG["long"]
        s_cfg = SIDE_CONFIG["short"]

        print(f"\n{'=' * 92}")
        print(f"ОБЪЕДИНЕННЫЙ ПОРТФЕЛЬ (LONG + SHORT, 1 ПОЗИЦИЯ) НА HOLDOUT | EV >= {EV_THRESHOLD_BPS:+.1f} б.п.")
        print(f"{'=' * 92}")
        for label, key in [
            ("CatBoost (1.0/0.0)", "ev_cb"),
            (f"Blend (0.7/{DEFAULT_BLEND_W_RNN:.1f})", "ev_blend"),
            (f"{RNN_ARCH} (0.0/1.0)", "ev_rnn"),
        ]:
            rets, sides = sim_combined_open_next(
                ts_m, open_arr, high_arr, low_arr, close_arr, sigma_arr, day_id_arr,
                results["long"][key], results["short"][key],
                EV_THRESHOLD_BPS, HORIZON_MINS,
                l_cfg["tp"], l_cfg["sl"], l_cfg["min_sigma"],
                s_cfg["tp"], s_cfg["sl"], s_cfg["min_sigma"],
                ROUNDTRIP_COST,
            )
            m = calc_metrics(rets)
            n_l = int((sides == 1).sum())
            n_s = int((sides == -1).sum())
            print(
                f"  {label:<22s} -> Сделок: {m['n']:3d} (L:{n_l:3d}/S:{n_s:2d}) | "
                f"Avg: {m['avg_bps']:+6.2f} б.п. | Total: {m['total_pct']:+6.2f}% | "
                f"PF: {m['pf']:4.2f} | MaxDD: {m['max_dd_pct']:+6.2f}%"
            )


if __name__ == "__main__":
    main()