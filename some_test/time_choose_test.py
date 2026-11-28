from pathlib import Path
import numpy as np
import polars as pl
from catboost import CatBoostClassifier, Pool
from numba import njit
from sklearn.metrics import log_loss, roc_auc_score

from dataset_features import (
    BASKET_WEIGHTS,
    MACRO_TICKERS,
    MIN_SIGMA_1M_LONG,
    MIN_SIGMA_1M_SHORT,
    ROUNDTRIP_COST,
    TP_MULT_LONG,
    TP_MULT_SHORT,
    SL_MULT_LONG,
    SL_MULT_SHORT,
    rolling_within_day,
)

RAW_DATASET_FILE = Path("data/processed/dataset_imoexf_1m.parquet")

HORIZONS = [15, 30, 45, 60, 75, 90, 105, 120]
SIDES = ["long", "short"]
TEST_FRACTION = 0.20
N_CV_SPLITS = 5
EMBARGO_HOURS = 24
USE_GPU = True
RANDOM_SEED = 42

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


def build_base_features_once(df: pl.DataFrame) -> pl.DataFrame:
    """Считает независящие от горизонта удержания признаки один раз."""
    df = df.sort("ts_utc").with_columns([
        pl.col("ts_msk").dt.date().alias("trade_date"),
        pl.col("ts_msk").dt.hour().cast(pl.Int32).alias("hour_msk"),
        pl.col("ts_msk").dt.minute().cast(pl.Int32).alias("minute_msk"),
        pl.col("ts_msk").dt.weekday().cast(pl.Int8).alias("weekday"),
    ])

    df = df.with_columns(
        (pl.col("hour_msk") * 60 + pl.col("minute_msk")).alias("mins_of_day_msk")
    )

    df = df.with_columns([
        ((pl.col("mins_of_day_msk") > 600) & (pl.col("mins_of_day_msk") <= 1130))
        .cast(pl.Int8)
        .alias("is_main_session"),
        (
            ((pl.col("mins_of_day_msk") - 600).abs() <= 5)
            | ((pl.col("mins_of_day_msk") - 840).abs() <= 5)
            | ((pl.col("mins_of_day_msk") - 1130).abs() <= 5)
        )
        .cast(pl.Int8)
        .alias("is_session_boundary"),
        pl.int_range(0, pl.len()).over("trade_date").alias("bar_idx_day"),
        pl.col("trade_date").rank("dense").cast(pl.Int32).alias("day_id"),
    ])

    eps = 1e-9

    # Доходности (включая окна до 120 мин для старших горизонтов)
    ret_horizons = [1, 2, 3, 5, 10, 15, 20, 30, 60, 90, 120]
    df = df.with_columns([
        (pl.col("imoexf_close") / pl.col("imoexf_close").shift(k).over("trade_date"))
        .log()
        .alias(f"imoexf_ret_{k}")
        for k in ret_horizons
    ])

    # Волатильность
    log_hl = (pl.col("imoexf_high") / (pl.col("imoexf_low") + eps)).log()
    log_co = (pl.col("imoexf_close") / (pl.col("imoexf_open") + eps)).log()
    gk_var = 0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)

    df = df.with_columns([
        gk_var.alias("_gk_var"),
        (pl.col("imoexf_ret_1") ** 2).alias("_ret1_sq"),
    ])

    vol_exprs = []
    for w in [5, 15, 30, 60, 90, 120]:
        vol_exprs.extend([
            rolling_within_day(
                pl.col("_gk_var").rolling_mean(w).over("trade_date").clip(lower_bound=0.0).sqrt(),
                w,
            ).alias(f"imoexf_vol_gk_{w}"),
            rolling_within_day(
                pl.col("_ret1_sq").rolling_mean(w).over("trade_date").clip(lower_bound=0.0).sqrt(),
                w,
            ).alias(f"imoexf_vol_rv_{w}"),
            rolling_within_day(
                pl.col("imoexf_ret_1").rolling_std(w).over("trade_date"),
                w,
            ).alias(f"imoexf_vol_std_{w}"),
        ])
    df = df.with_columns(vol_exprs)

    # Расширение волатильности и нормированный моментум
    extra_exprs = [
        (pl.col("imoexf_vol_rv_5") / (pl.col("imoexf_vol_rv_30") + eps)).alias("imoexf_vol_exp_rv_5_30"),
        (pl.col("imoexf_vol_rv_15") / (pl.col("imoexf_vol_rv_60") + eps)).alias("imoexf_vol_exp_rv_15_60"),
        (pl.col("imoexf_vol_rv_30") / (pl.col("imoexf_vol_rv_120") + eps)).alias("imoexf_vol_exp_rv_30_120"),
        (pl.col("imoexf_vol_gk_15") / (pl.col("imoexf_vol_gk_60") + eps)).alias("imoexf_vol_exp_gk_15_60"),
    ]
    for k in [2, 3, 5, 10, 15, 20, 30, 60]:
        extra_exprs.append(
            (pl.col(f"imoexf_ret_{k}") / (pl.col("imoexf_vol_gk_60") * np.sqrt(k) + eps)).alias(f"imoexf_sharpe_mom_{k}")
        )
    df = df.with_columns(extra_exprs)

    # Тренд Кауфмана
    df = df.with_columns(
        (pl.col("imoexf_close") - pl.col("imoexf_close").shift(1).over("trade_date")).abs().alias("_abs_step_1")
    )
    trend_exprs = []
    for w in [5, 15, 30, 60]:
        net_change = (pl.col("imoexf_close") - pl.col("imoexf_close").shift(w).over("trade_date")).abs()
        path_length = rolling_within_day(pl.col("_abs_step_1").rolling_sum(w).over("trade_date"), w)
        trend_exprs.append((net_change / (path_length + eps)).alias(f"imoexf_trend_eff_{w}"))
    df = df.with_columns(trend_exprs)

    # Свечи, положение в диапазоне и объемы
    hl_range = pl.col("imoexf_high") - pl.col("imoexf_low")
    body_abs = (pl.col("imoexf_close") - pl.col("imoexf_open")).abs()
    upper_shadow = pl.col("imoexf_high") - pl.max_horizontal("imoexf_open", "imoexf_close")
    lower_shadow = pl.min_horizontal("imoexf_open", "imoexf_close") - pl.col("imoexf_low")
    clv = ((pl.col("imoexf_close") - pl.col("imoexf_low")) - (pl.col("imoexf_high") - pl.col("imoexf_close"))) / (
        hl_range + eps
    )

    df = df.with_columns([
        (hl_range / (pl.col("imoexf_close") + eps)).alias("imoexf_candle_rel_range"),
        (body_abs / (hl_range + eps)).alias("imoexf_candle_body_ratio"),
        (upper_shadow / (hl_range + eps)).alias("imoexf_candle_upper_shadow_ratio"),
        (lower_shadow / (hl_range + eps)).alias("imoexf_candle_lower_shadow_ratio"),
        clv.alias("imoexf_clv_1"),
    ])

    pos_vol_exprs = []
    vol_float = pl.col("imoexf_volume").cast(pl.Float64)
    for w in [15, 30, 60]:
        r_high = rolling_within_day(pl.col("imoexf_high").rolling_max(w).over("trade_date"), w)
        r_low = rolling_within_day(pl.col("imoexf_low").rolling_min(w).over("trade_date"), w)
        v_mean = rolling_within_day(vol_float.rolling_mean(w).over("trade_date"), w)
        v_std = rolling_within_day(vol_float.rolling_std(w).over("trade_date"), w)
        pos_vol_exprs.extend([
            ((pl.col("imoexf_close") - r_low) / (r_high - r_low + eps)).alias(f"imoexf_price_pos_{w}"),
            (vol_float / (v_mean + eps)).alias(f"imoexf_rvol_{w}"),
            ((vol_float - v_mean) / (v_std + eps)).alias(f"imoexf_vol_zscore_{w}"),
        ])
    df = df.with_columns(pos_vol_exprs)

    # Базис
    if "basis_rel" in df.columns and "spot_close" in df.columns:
        b_mean = rolling_within_day(pl.col("basis_rel").rolling_mean(60).over("trade_date"), 60)
        b_std = rolling_within_day(pl.col("basis_rel").rolling_std(60).over("trade_date"), 60)
        df = df.with_columns([
            ((pl.col("basis_rel") - b_mean) / (b_std + eps)).alias("basis_zscore_60"),
            (pl.col("basis_rel") - pl.col("basis_rel").shift(5).over("trade_date")).alias("basis_diff_5"),
            (pl.col("basis_rel") - pl.col("basis_rel").shift(15).over("trade_date")).alias("basis_diff_15"),
            (
                (pl.col("spot_close") / pl.col("spot_close").shift(3).over("trade_date")).log()
                - pl.col("imoexf_ret_3")
            ).alias("spot_lead_lag_3"),
        ])

    # Корзина поводырей
    available_leaders = {t: w for t, w in BASKET_WEIGHTS.items() if f"{t}_close" in df.columns}
    if available_leaders:
        total_w = sum(available_leaders.values())
        norm_w = {t: w / total_w for t, w in available_leaders.items()}
        n_l = len(norm_w)

        df = df.with_columns([
            (pl.col(f"{t}_close") / pl.col(f"{t}_close").shift(k).over("trade_date")).log().alias(f"_{t}_ret_{k}")
            for t in norm_w
            for k in [1, 3, 5]
        ])

        b_exprs = []
        for k in [1, 3, 5]:
            cols_k = [pl.col(f"_{t}_ret_{k}").fill_null(0.0) for t in norm_w]
            w_mean = sum(pl.col(f"_{t}_ret_{k}").fill_null(0.0) * w for t, w in norm_w.items())
            eq_mean = sum(cols_k) / n_l
            c_var = sum((c - eq_mean) ** 2 for c in cols_k) / n_l
            breadth = sum((pl.col(f"_{t}_ret_{k}") > 0).cast(pl.Float64).fill_null(0.5) for t in norm_w) / n_l
            b_exprs.extend([
                w_mean.alias(f"basket_ret_{k}"),
                breadth.alias(f"basket_breadth_{k}"),
                (c_var + eps).sqrt().alias(f"basket_dispersion_{k}"),
            ])
        df = df.with_columns(b_exprs)
        df = df.with_columns([
            (pl.col("basket_ret_1") - pl.col("imoexf_ret_1")).alias("basket_vs_fut_diff_1"),
            (pl.col("basket_ret_3") - pl.col("imoexf_ret_3")).alias("basket_vs_fut_diff_3"),
            (pl.col("basket_ret_5") - pl.col("imoexf_ret_5")).alias("basket_vs_fut_diff_5"),
        ])

    # Макро-поводыри
    macro_exprs = []
    for m in MACRO_TICKERS:
        if f"{m}_close" in df.columns:
            for k in [5, 15, 60]:
                macro_exprs.append(
                    (pl.col(f"{m}_close") / pl.col(f"{m}_close").shift(k).over("trade_date")).log().alias(f"{m}_ret_{k}")
                )
    if macro_exprs:
        df = df.with_columns(macro_exprs)

    # Время
    day_angle = 2.0 * np.pi * pl.col("mins_of_day_msk").cast(pl.Float64) / 1440.0
    week_angle = 2.0 * np.pi * (pl.col("weekday").cast(pl.Float64) - 1.0) / 5.0
    df = df.with_columns([
        day_angle.sin().alias("time_sin"),
        day_angle.cos().alias("time_cos"),
        week_angle.sin().alias("weekday_sin"),
        week_angle.cos().alias("weekday_cos"),
        (1130 - pl.col("mins_of_day_msk")).clip(lower_bound=0).alias("mins_to_evening_clearing"),
    ])

    return df.drop([c for c in df.columns if c.startswith("_")])


@njit
def label_single_side_numba(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    sigma: np.ndarray,
    day_id: np.ndarray,
    can_enter: np.ndarray,
    horizon: int,
    tp_mult: float,
    sl_mult: float,
    min_sigma: float,
    cost: float,
    is_long: bool,
):
    n = len(close)
    y = np.full(n, -99, dtype=np.int8)
    end_idx = np.full(n, -1, dtype=np.int64)
    realized_ret = np.full(n, np.nan, dtype=np.float64)
    sqrt_h = np.sqrt(float(horizon))

    for i in range(n):
        if can_enter[i] == 0 or np.isnan(sigma[i]) or np.isnan(close[i]):
            continue

        entry = close[i]
        vol = max(sigma[i], min_sigma) * sqrt_h

        if is_long:
            tp_p = entry * (1.0 + tp_mult * vol + cost)
            sl_p = entry * (1.0 - sl_mult * vol)
        else:
            tp_p = entry * (1.0 - tp_mult * vol - cost)
            sl_p = entry * (1.0 + sl_mult * vol)

        res = 0
        end_i = i
        for j in range(1, horizon + 1):
            idx = i + j
            if idx >= n or day_id[idx] != day_id[i]:
                break
            end_i = idx

            if is_long:
                hit_sl = low[idx] <= sl_p
                hit_tp = high[idx] >= tp_p
            else:
                hit_sl = high[idx] >= sl_p
                hit_tp = low[idx] <= tp_p

            if hit_sl:
                res = -1
                break
            if hit_tp:
                res = 1
                break

        y[i] = res
        end_idx[i] = end_i

        if res == 1:
            realized_ret[i] = tp_mult * vol
        elif res == -1:
            realized_ret[i] = -(sl_mult * vol + cost)
        else:
            raw_r = (close[end_i] - entry) / entry if is_long else (entry - close[end_i]) / entry
            realized_ret[i] = raw_r - cost

    return y, end_idx, realized_ret


def directional_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    touched = y_true != 1
    if touched.sum() < 10:
        return 0.5
    y_dir = (y_true[touched] == 2).astype(int)
    p_cond = probs[touched, 2] / (probs[touched, 2] + probs[touched, 0] + 1e-12)
    return float(roc_auc_score(y_dir, p_cond))


def simulate_no_overlap(
    ts_start: np.ndarray,
    ts_end: np.ndarray,
    realized_ret: np.ndarray,
    probs: np.ndarray,
    sigma: np.ndarray,
    horizon: int,
    tp_mult: float,
    sl_mult: float,
    min_sigma: float,
):
    vol = np.maximum(np.nan_to_num(sigma, nan=min_sigma), min_sigma) * np.sqrt(float(horizon))
    ev_bps = (
        probs[:, 2] * (tp_mult * vol)
        - probs[:, 0] * (sl_mult * vol + ROUNDTRIP_COST)
        - probs[:, 1] * ROUNDTRIP_COST
    ) * 10000.0

    trades = []
    busy_until = -1
    for i in range(len(ts_start)):
        if ts_start[i] <= busy_until:
            continue
        if ev_bps[i] >= 0.0:
            trades.append(realized_ret[i])
            busy_until = ts_end[i]

    if not trades:
        return 0, 0.0, 0.0
    arr = np.array(trades, dtype=np.float64)
    avg_bps = float(arr.mean() * 10000.0)
    win_sum = arr[arr > 0].sum()
    loss_sum = -arr[arr < 0].sum()
    pf = float(win_sum / loss_sum) if loss_sum > 0 else float("inf")
    return len(arr), avg_bps, pf


def run_horizon_sweep():
    raw_df = pl.read_parquet(RAW_DATASET_FILE)
    feat_df = build_base_features_once(raw_df)

    feature_cols = [
        c for c in feat_df.columns
        if c not in META_COLS
        and not c.endswith(("_open", "_high", "_low", "_close", "_volume", "_value"))
        and not c.startswith("futoi_")
        and c not in {"basis_abs", "bar_idx_day", "day_id", "can_trade", "has_futoi"}
    ]

    close_arr = feat_df["imoexf_close"].to_numpy().astype(np.float64)
    high_arr = feat_df["imoexf_high"].to_numpy().astype(np.float64)
    low_arr = feat_df["imoexf_low"].to_numpy().astype(np.float64)
    sigma_arr = feat_df["imoexf_vol_gk_60"].to_numpy().astype(np.float64)
    day_id_arr = feat_df["day_id"].to_numpy().astype(np.int32)
    mins_arr = feat_df["mins_of_day_msk"].to_numpy().astype(np.int32)
    main_sess_arr = feat_df["is_main_session"].to_numpy().astype(np.int8)
    boundary_arr = feat_df["is_session_boundary"].to_numpy().astype(np.int8)
    ts_all_sec = feat_df["ts_utc"].dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").to_numpy()
    X_all = feat_df.select([pl.col(c).cast(pl.Float32) for c in feature_cols]).to_numpy()

    for side in SIDES:
        is_long = side == "long"
        tp_m = TP_MULT_LONG if is_long else TP_MULT_SHORT
        sl_m = SL_MULT_LONG if is_long else SL_MULT_SHORT
        min_sig = MIN_SIGMA_1M_LONG if is_long else MIN_SIGMA_1M_SHORT

        print(f"\n{'=' * 92}")
        print(f"ПЕРЕБОР ГОРИЗОНТОВ (15м .. 120м, шаг 15м) | НАПРАВЛЕНИЕ: {side.upper()} | Порог EV >= 0 б.п.")
        print(f"{'=' * 92}")

        for h in HORIZONS:
            last_entry = 1130 - h - 5
            if last_entry <= 615:
                print(f"  H={h:3d}м -> пропущен (слишком мало минут до 18:50)")
                continue

            can_enter = (
                (main_sess_arr == 1)
                & (mins_arr >= 615)
                & (mins_arr <= last_entry)
                & (boundary_arr == 0)
                & (~np.isnan(sigma_arr))
            ).astype(np.int8)

            y_raw, end_idx, ret_raw = label_single_side_numba(
                close_arr, high_arr, low_arr, sigma_arr, day_id_arr, can_enter,
                h, tp_m, sl_m, min_sig, ROUNDTRIP_COST, is_long,
            )

            valid_mask = np.where(can_enter == 1)[0]
            X = X_all[valid_mask]
            y = y_raw[valid_mask].astype(np.int32) + 1
            ret = ret_raw[valid_mask]
            sig = sigma_arr[valid_mask]
            ts_s = ts_all_sec[valid_mask]
            ts_e = ts_all_sec[np.maximum(end_idx[valid_mask], 0)]

            n_v = len(valid_mask)
            test_start_idx = int(n_v * (1.0 - TEST_FRACTION))
            embargo_sec = EMBARGO_HOURS * 3600
            idx_v = np.arange(n_v)
            dev_idx = np.where((idx_v < test_start_idx) & (ts_e < (ts_s[test_start_idx] - embargo_sec)))[0]

            block_size = len(dev_idx) // (N_CV_SPLITS + 1)
            fold_avgs, fold_aucs, fold_losses = [], [], []
            oof_probs, oof_y, oof_ret, oof_sig, oof_ts_s, oof_ts_e = [], [], [], [], [], []

            for fold in range(1, N_CV_SPLITS + 1):
                val_pos_s = fold * block_size
                val_pos_e = (fold + 1) * block_size if fold < N_CV_SPLITS else len(dev_idx)
                val_idx = dev_idx[val_pos_s:val_pos_e]
                raw_tr = dev_idx[:val_pos_s]
                tr_idx = raw_tr[ts_e[raw_tr] < (ts_s[val_idx[0]] - embargo_sec)]

                model = CatBoostClassifier(**CB_PARAMS)
                model.fit(Pool(X[tr_idx], y[tr_idx]), eval_set=Pool(X[val_idx], y[val_idx]), early_stopping_rounds=80, verbose=False)
                probs = model.predict_proba(X[val_idx])

                fold_losses.append(log_loss(y[val_idx], probs, labels=[0, 1, 2]))
                fold_aucs.append(directional_auc(y[val_idx], probs))
                _, f_avg, _ = simulate_no_overlap(
                    ts_s[val_idx], ts_e[val_idx], ret[val_idx], probs, sig[val_idx], h, tp_m, sl_m, min_sig
                )
                fold_avgs.append(f_avg)

                oof_probs.append(probs)
                oof_y.append(y[val_idx])
                oof_ret.append(ret[val_idx])
                oof_sig.append(sig[val_idx])
                oof_ts_s.append(ts_s[val_idx])
                oof_ts_e.append(ts_e[val_idx])

            n_tr_oof, oof_avg_bps, oof_pf = simulate_no_overlap(
                np.concatenate(oof_ts_s),
                np.concatenate(oof_ts_e),
                np.concatenate(oof_ret),
                np.vstack(oof_probs),
                np.concatenate(oof_sig),
                h, tp_m, sl_m, min_sig,
            )
            pos_folds = sum(1 for x in fold_avgs if x > 0)

            print(
                f"  H={h:3d}м | Loss: {np.mean(fold_losses):.4f} | DirAUC: {np.mean(fold_aucs):.4f} | "
                f"OOF Сделок: {n_tr_oof:4d} | OOF Avg: {oof_avg_bps:+6.2f} б.п. | OOF PF: {oof_pf:4.2f} | "
                f"Фолдов в +: {pos_folds}/{N_CV_SPLITS}"
            )


if __name__ == "__main__": 
    run_horizon_sweep()