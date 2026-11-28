from pathlib import Path
import numpy as np
import polars as pl
from catboost import CatBoostClassifier, Pool
from numba import njit

RAW_DATASET_FILE = Path("data/processed/dataset_imoexf_1m.parquet")
ML_DATASET_FILE = Path("data/processed/ml_dataset_imoexf_1m.parquet")
ARTIFACTS_DIR = Path("models")

HORIZON_MINS = 30
ROUNDTRIP_COST = 0.0004
DELAY_BARS = 1
ENTRY_MODE = 0 # 1 = Open[t+1]

TEST_FRACTION = 0.20
N_CV_SPLITS = 5
EMBARGO_HOURS = 24
USE_GPU = True
RANDOM_SEED = 42

LONG_CFG = {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000214}
SHORT_CFG = {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000283}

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
if USE_GPU:
    CB_PARAMS["task_type"] = "GPU"
    CB_PARAMS["devices"] = "0"
else:
    CB_PARAMS["task_type"] = "CPU"
    CB_PARAMS["thread_count"] = -1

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

THRESHOLDS_BPS = list(np.arange(0.0, 3.1, 0.1))


def get_oof_ev_series(side: str) -> pl.DataFrame:
    """Считает честные Out-of-Fold ev_bps по Purged Walk-Forward CV для выбранной стороны."""
    df = pl.read_parquet(ML_DATASET_FILE).sort("ts_utc")
    feature_cols = [c for c in df.columns if c not in META_COLS]

    X = df.select([pl.col(c).cast(pl.Float32) for c in feature_cols]).to_numpy()
    y = df[f"target_{side}"].to_numpy().astype(np.int32) + 1  # 0=SL, 1=TO, 2=TP
    sigma = df["imoexf_vol_gk_60"].to_numpy().astype(np.float64)

    ts_start = df["ts_utc"].dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").to_numpy()
    ts_end = df[f"t_end_{side}_utc"].dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").to_numpy()

    n = len(ts_start)
    test_start_idx = int(n * (1.0 - TEST_FRACTION))
    embargo_sec = EMBARGO_HOURS * 3600

    idx = np.arange(n)
    dev_idx = np.where((idx < test_start_idx) & (ts_end < (ts_start[test_start_idx] - embargo_sec)))[0]

    block_size = len(dev_idx) // (N_CV_SPLITS + 1)
    oof_ts = []
    oof_ev = []

    cfg = LONG_CFG if side == "long" else SHORT_CFG
    sqrt_h = np.sqrt(float(HORIZON_MINS))

    for fold in range(1, N_CV_SPLITS + 1):
        val_pos_s = fold * block_size
        val_pos_e = (fold + 1) * block_size if fold < N_CV_SPLITS else len(dev_idx)
        val_idx = dev_idx[val_pos_s:val_pos_e]

        raw_train = dev_idx[:val_pos_s]
        train_idx = raw_train[ts_end[raw_train] < (ts_start[val_idx[0]] - embargo_sec)]

        model = CatBoostClassifier(**CB_PARAMS)
        model.fit(
            Pool(X[train_idx], y[train_idx]),
            eval_set=Pool(X[val_idx], y[val_idx]),
            early_stopping_rounds=80,
            verbose=False,
        )

        probs = model.predict_proba(X[val_idx])
        vol = np.maximum(np.nan_to_num(sigma[val_idx], nan=cfg["min_sigma"]), cfg["min_sigma"]) * sqrt_h
        ev_bps = (
            probs[:, 2] * (cfg["tp"] * vol)
            - probs[:, 0] * (cfg["sl"] * vol + ROUNDTRIP_COST)
            - probs[:, 1] * ROUNDTRIP_COST
        ) * 10000.0

        oof_ts.append(ts_start[val_idx])
        oof_ev.append(ev_bps)

    col_name = f"ev_{side}"
    return pl.DataFrame({
        "ts_utc_sec": np.concatenate(oof_ts),
        col_name: np.concatenate(oof_ev),
    }).sort("ts_utc_sec")


@njit
def sim_threshold(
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
    delay_bars: int,
    entry_mode: int,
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

        entry_i = i + delay_bars
        if entry_i >= n or day_id_arr[entry_i] != day_id_arr[i]:
            continue

        if entry_mode == 1:
            entry_price = open_arr[entry_i]
        else:
            entry_price = close_arr[entry_i]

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
        start_offset = 0 if entry_mode == 1 else 1

        for j in range(start_offset, horizon + 1):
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


def build_market_df() -> pl.DataFrame:
    df = pl.read_parquet(RAW_DATASET_FILE).sort("ts_utc")
    eps = 1e-9

    df = df.with_columns([
        pl.col("ts_msk").dt.date().alias("trade_date"),
        pl.col("ts_utc").dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").alias("ts_utc_sec"),
    ])

    log_hl = (pl.col("imoexf_high") / (pl.col("imoexf_low") + eps)).log()
    log_co = (pl.col("imoexf_close") / (pl.col("imoexf_open") + eps)).log()
    gk_var = 0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)

    return df.with_columns([
        gk_var.alias("_gk_var"),
        pl.int_range(0, pl.len()).over("trade_date").alias("_bar_idx"),
        pl.col("trade_date").rank("dense").cast(pl.Int32).alias("day_id"),
    ]).with_columns(
        pl.when(pl.col("_bar_idx") >= 59)
        .then(pl.col("_gk_var").rolling_mean(60).over("trade_date").clip(lower_bound=0.0).sqrt())
        .otherwise(None)
        .alias("vol_gk_60")
    )


def eval_split(title: str, mkt_df: pl.DataFrame, ev_long_df: pl.DataFrame, ev_short_df: pl.DataFrame):
    joined = (
        mkt_df.join(ev_long_df, on="ts_utc_sec", how="inner")
        .join(ev_short_df, on="ts_utc_sec", how="left")
        .with_columns(pl.col("ev_short").fill_null(np.nan))
        .sort("ts_utc_sec")
    )

    print(f"\n{title} (Open[t+1], H={HORIZON_MINS}м)")
    print("-" * 92)

    for thr in THRESHOLDS_BPS:
        rets, sides = sim_threshold(
            joined["ts_utc_sec"].to_numpy(),
            joined["imoexf_open"].to_numpy().astype(np.float64),
            joined["imoexf_high"].to_numpy().astype(np.float64),
            joined["imoexf_low"].to_numpy().astype(np.float64),
            joined["imoexf_close"].to_numpy().astype(np.float64),
            joined["vol_gk_60"].to_numpy().astype(np.float64),
            joined["day_id"].to_numpy().astype(np.int32),
            joined["ev_long"].to_numpy().astype(np.float64),
            joined["ev_short"].to_numpy().astype(np.float64),
            thr,
            DELAY_BARS,
            ENTRY_MODE,
            HORIZON_MINS,
            LONG_CFG["tp"], LONG_CFG["sl"], LONG_CFG["min_sigma"],
            SHORT_CFG["tp"], SHORT_CFG["sl"], SHORT_CFG["min_sigma"],
            ROUNDTRIP_COST,
        )

        if len(rets) == 0:
            print(f"  EV >= {thr:+4.1f} б.п. | Сделок:    0")
            continue

        cum_r = np.cumsum(rets)
        peak = np.maximum.accumulate(np.insert(cum_r, 0, 0.0))[1:]
        max_dd = float(np.min(cum_r - peak)) * 100
        win_s = rets[rets > 0].sum()
        loss_s = -rets[rets < 0].sum()
        pf = float(win_s / loss_s) if loss_s > 0 else float("inf")
        n_l = int((sides == 1).sum())
        n_s = int((sides == -1).sum())

        print(
            f"  EV >= {thr:+4.1f} б.п. | Сделок: {len(rets):4d} (L:{n_l:4d}/S:{n_s:3d}) | "
            f"Avg: {rets.mean() * 10000:+5.2f} б.п. | Total: {rets.sum() * 100:+6.2f}% | "
            f"PF: {pf:4.2f} | MaxDD: {max_dd:+6.2f}%"
        )


def main():
    mkt_df = build_market_df()

    oof_long = get_oof_ev_series("long")
    oof_short = get_oof_ev_series("short")
    eval_split("PURGED WALK-FORWARD OOF — ОБЪЕДИНЕННЫЙ ПОРТФЕЛЬ", mkt_df, oof_long, oof_short)

    hold_long = pl.read_parquet(ARTIFACTS_DIR / "holdout_preds_3cls_long.parquet").select([
        "ts_utc_sec", pl.col("ev_bps").alias("ev_long")
    ])
    hold_short = pl.read_parquet(ARTIFACTS_DIR / "holdout_preds_3cls_short.parquet").select([
        "ts_utc_sec", pl.col("ev_bps").alias("ev_short")
    ])
    eval_split("HOLDOUT TEST — ОБЪЕДИНЕННЫЙ ПОРТФЕЛЬ", mkt_df, hold_long, hold_short)


if __name__ == "__main__":
    main()