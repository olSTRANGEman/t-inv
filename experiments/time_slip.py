from pathlib import Path
import numpy as np
import polars as pl
from numba import njit

RAW_DATASET_FILE = Path("data/processed/dataset_imoexf_1m.parquet")
ARTIFACTS_DIR = Path("models")

HORIZON_MINS = 30
ROUNDTRIP_COST = 0.0004  # 4 б.п. на круг

SIDE_CONFIG = {
    "long": {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000214, "threshold_bps": 0.0},
    "short": {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000283, "threshold_bps": 0}, 
}

LONG_CFG = {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000214, "thr_bps": 2}
SHORT_CFG = {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000283, "thr_bps": 2}


@njit
def simulate_combined_numba(
    ts_sec_arr: np.ndarray,
    open_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
    sigma_arr: np.ndarray,
    day_id_arr: np.ndarray,
    ev_long_arr: np.ndarray,
    ev_short_arr: np.ndarray,
    thr_long: float,
    thr_short: float,
    delay_bars: int,
    entry_mode: int,  # 0 = close, 1 = open, 2 = adverse
    horizon: int,
    tp_long_m: float,
    sl_long_m: float,
    min_sig_long: float,
    tp_short_m: float,
    sl_short_m: float,
    min_sig_short: float,
    cost: float,
):
    """
    Единый симулятор: максимум 1 позиция в рынке.
    При одновременном сигнале выбирается сторона с большим EV.
    Возвращает: rets, outcomes (1=TP, 0=TO, -1=SL), sides (1=long, -1=short).
    """
    n = len(close_arr)
    sqrt_h = np.sqrt(float(horizon))

    rets = np.empty(n, dtype=np.float64)
    outcomes = np.empty(n, dtype=np.int8)
    sides = np.empty(n, dtype=np.int8)
    count = 0
    busy_until_ts = -1

    for i in range(n):
        if ts_sec_arr[i] <= busy_until_ts:
            continue

        ok_l = (not np.isnan(ev_long_arr[i])) and (ev_long_arr[i] >= thr_long)
        ok_s = (not np.isnan(ev_short_arr[i])) and (ev_short_arr[i] >= thr_short)

        if not ok_l and not ok_s:
            continue

        if ok_l and ok_s:
            is_long = ev_long_arr[i] >= ev_short_arr[i]
        elif ok_l:
            is_long = True
        else:
            is_long = False

        entry_i = i + delay_bars
        if entry_i >= n or day_id_arr[entry_i] != day_id_arr[i]:
            continue

        if entry_mode == 0:
            entry_price = close_arr[entry_i]
        elif entry_mode == 1:
            entry_price = open_arr[entry_i]
        else:
            entry_price = high_arr[entry_i] if is_long else low_arr[entry_i]

        if np.isnan(entry_price) or entry_price <= 0.0:
            continue

        sig_val = sigma_arr[i]
        min_sig = min_sig_long if is_long else min_sig_short
        tp_m = tp_long_m if is_long else tp_short_m
        sl_m = sl_long_m if is_long else sl_short_m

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
                hit_sl = low_arr[idx] <= sl_price
                hit_tp = high_arr[idx] >= tp_price
            else:
                hit_sl = high_arr[idx] >= sl_price
                hit_tp = low_arr[idx] <= tp_price

            if hit_sl:
                res = -1
                break
            if hit_tp:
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
        outcomes[count] = res
        sides[count] = 1 if is_long else -1
        count += 1
        busy_until_ts = ts_sec_arr[exit_i]

    return rets[:count], outcomes[:count], sides[:count]


def run_combined():
    df = pl.read_parquet(RAW_DATASET_FILE).sort("ts_utc")
    eps = 1e-9

    df = df.with_columns([
        pl.col("ts_msk").dt.date().alias("trade_date"),
        pl.col("ts_utc").dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").alias("ts_utc_sec"),
    ])

    log_hl = (pl.col("imoexf_high") / (pl.col("imoexf_low") + eps)).log()
    log_co = (pl.col("imoexf_close") / (pl.col("imoexf_open") + eps)).log()
    gk_var = 0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)

    df = df.with_columns([
        gk_var.alias("_gk_var"),
        pl.int_range(0, pl.len()).over("trade_date").alias("_bar_idx"),
        pl.col("trade_date").rank("dense").cast(pl.Int32).alias("day_id"),
    ]).with_columns(
        pl.when(pl.col("_bar_idx") >= 59)
        .then(pl.col("_gk_var").rolling_mean(60).over("trade_date").clip(lower_bound=0.0).sqrt())
        .otherwise(None)
        .alias("vol_gk_60")
    )

    long_preds = pl.read_parquet(ARTIFACTS_DIR / "holdout_preds_3cls_long.parquet").select([
        "ts_utc_sec",
        pl.col("ev_bps").alias("ev_long"),
    ])
    short_preds = pl.read_parquet(ARTIFACTS_DIR / "holdout_preds_3cls_short.parquet").select([
        "ts_utc_sec",
        pl.col("ev_bps").alias("ev_short"),
    ])

    df = (
        df.join(long_preds, on="ts_utc_sec", how="left")
        .join(short_preds, on="ts_utc_sec", how="left")
        .sort("ts_utc_sec")
    )

    ts_sec_arr = df["ts_utc_sec"].to_numpy()
    open_arr = df["imoexf_open"].to_numpy().astype(np.float64)
    high_arr = df["imoexf_high"].to_numpy().astype(np.float64)
    low_arr = df["imoexf_low"].to_numpy().astype(np.float64)
    close_arr = df["imoexf_close"].to_numpy().astype(np.float64)
    sigma_arr = df["vol_gk_60"].to_numpy().astype(np.float64)
    day_id_arr = df["day_id"].to_numpy().astype(np.int32)
    ev_long_arr = df["ev_long"].to_numpy().astype(np.float64)
    ev_short_arr = df["ev_short"].to_numpy().astype(np.float64)

    scenarios = [
        ("0. Без задержки (Close[t])", 0, 0),
        ("1. Задержка +1 бар (Open[t+1])", 1, 1),
        ("2. Задержка +1 бар (Close[t+1])", 1, 0),
        ("3. Стресс-тест (Худшая цена t+1)", 1, 2),
        ("4. Задержка +2 бара (Close[t+2])", 2, 0),
    ]

    print(f"\n{'=' * 90}")
    print(f"ОБЪЕДИНЕННЫЙ ПОРТФЕЛЬ (LONG + SHORT, 1 ПОЗИЦИЯ) НА HOLDOUT | H={HORIZON_MINS}м")
    print(f"{'=' * 90}")

    for name, delay_b, mode in scenarios:
        rets, outcomes, sides = simulate_combined_numba(
            ts_sec_arr, open_arr, high_arr, low_arr, close_arr, sigma_arr, day_id_arr,
            ev_long_arr, ev_short_arr,
            LONG_CFG["thr_bps"], SHORT_CFG["thr_bps"],
            delay_b, mode, HORIZON_MINS,
            LONG_CFG["tp"], LONG_CFG["sl"], LONG_CFG["min_sigma"],
            SHORT_CFG["tp"], SHORT_CFG["sl"], SHORT_CFG["min_sigma"],
            ROUNDTRIP_COST,
        )

        if len(rets) == 0:
            print(f"  {name:<36s} -> сделок: 0")
            continue

        cum_r = np.cumsum(rets)
        peak = np.maximum.accumulate(np.insert(cum_r, 0, 0.0))[1:]
        max_dd = float(np.min(cum_r - peak)) * 100
        win_sum = rets[rets > 0].sum()
        loss_sum = -rets[rets < 0].sum()
        pf = float(win_sum / loss_sum) if loss_sum > 0 else float("inf")

        n_l = int((sides == 1).sum())
        n_s = int((sides == -1).sum())

        print(
            f"  {name:<36s} -> Сделок: {len(rets):3d} (L:{n_l}/S:{n_s}) | "
            f"Avg: {rets.mean() * 10000:+5.2f} б.п. | Total: {rets.sum() * 100:+6.2f}% | "
            f"PF: {pf:4.2f} | MaxDD: {max_dd:+6.2f}%"
        )


@njit
def simulate_with_latency_numba(
    signal_bar_idx: np.ndarray,
    ev_bps: np.ndarray,
    threshold_bps: float,
    delay_bars: int,
    entry_mode: int,  # 0 = close, 1 = open, 2 = adverse (high for long / low for short)
    is_long: bool,
    open_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
    sigma_arr: np.ndarray,
    day_id_arr: np.ndarray,
    ts_sec_arr: np.ndarray,
    horizon: int,
    tp_mult: float,
    sl_mult: float,
    min_sigma: float,
    cost: float,
):
    """
    Последовательный бэктест (1 позиция одновременно) с задержкой входа на delay_bars минут.
    """
    n_total = len(close_arr)
    n_signals = len(signal_bar_idx)
    sqrt_h = np.sqrt(float(horizon))

    rets = np.empty(n_signals, dtype=np.float64)
    outcomes = np.empty(n_signals, dtype=np.int8)  # 1=TP, 0=TO, -1=SL
    count = 0
    busy_until_ts = -1

    for k in range(n_signals):
        sig_i = signal_bar_idx[k]
        if sig_i < 0:
            continue

        # Не входим, пока открыта предыдущая позиция
        if ts_sec_arr[sig_i] <= busy_until_ts:
            continue

        if ev_bps[k] < threshold_bps:
            continue

        entry_i = sig_i + delay_bars
        if entry_i >= n_total:
            break

        # Запрещаем вход, если задержка перебросила нас на следующий торговый день
        if day_id_arr[entry_i] != day_id_arr[sig_i]:
            continue

        # Определяем цену фактического входа с учетом задержки
        if entry_mode == 0:
            entry_price = close_arr[entry_i]
        elif entry_mode == 1:
            entry_price = open_arr[entry_i]
        else:
            entry_price = high_arr[entry_i] if is_long else low_arr[entry_i]

        if np.isnan(entry_price) or entry_price <= 0.0:
            continue

        # Волатильность берем строго на момент генерации сигнала (sig_i), без подглядывания в будущее
        sig_val = sigma_arr[sig_i]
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

        # Если вошли по open[entry_i], барьеры могут сработать уже внутри самого entry_i
        start_offset = 0 if entry_mode == 1 else 1

        for j in range(start_offset, horizon + 1):
            idx = entry_i + j
            if idx >= n_total or day_id_arr[idx] != day_id_arr[entry_i]:
                break
            exit_i = idx

            if is_long:
                hit_sl = low_arr[idx] <= sl_price
                hit_tp = high_arr[idx] >= tp_price
            else:
                hit_sl = high_arr[idx] >= sl_price
                hit_tp = low_arr[idx] <= tp_price

            if hit_sl:
                res = -1
                break
            if hit_tp:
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
        outcomes[count] = res
        count += 1
        busy_until_ts = ts_sec_arr[exit_i]

    return rets[:count], outcomes[:count]


def prepare_market_arrays():
    """Загружает минутные бары и считает внутридневную волатильность Гармана-Класса."""
    df = pl.read_parquet(RAW_DATASET_FILE).sort("ts_utc")
    eps = 1e-9

    df = df.with_columns([
        pl.col("ts_msk").dt.date().alias("trade_date"),
        pl.col("ts_utc").dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").alias("ts_utc_sec"),
    ])

    log_hl = (pl.col("imoexf_high") / (pl.col("imoexf_low") + eps)).log()
    log_co = (pl.col("imoexf_close") / (pl.col("imoexf_open") + eps)).log()
    gk_var = 0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)

    df = df.with_columns([
        gk_var.alias("_gk_var"),
        pl.int_range(0, pl.len()).over("trade_date").alias("_bar_idx"),
        pl.col("trade_date").rank("dense").cast(pl.Int32).alias("day_id"),
    ])

    df = df.with_columns(
        pl.when(pl.col("_bar_idx") >= 59)
        .then(pl.col("_gk_var").rolling_mean(60).over("trade_date").clip(lower_bound=0.0).sqrt())
        .otherwise(None)
        .alias("vol_gk_60")
    )

    return df


def run_latency_check():
    mkt_df = prepare_market_arrays()

    ts_sec_arr = mkt_df["ts_utc_sec"].to_numpy()
    open_arr = mkt_df["imoexf_open"].to_numpy().astype(np.float64)
    high_arr = mkt_df["imoexf_high"].to_numpy().astype(np.float64)
    low_arr = mkt_df["imoexf_low"].to_numpy().astype(np.float64)
    close_arr = mkt_df["imoexf_close"].to_numpy().astype(np.float64)
    sigma_arr = mkt_df["vol_gk_60"].to_numpy().astype(np.float64)
    day_id_arr = mkt_df["day_id"].to_numpy().astype(np.int32)

    # Карта: unix_sec -> индекс строки в mkt_df
    ts_to_idx = {int(ts): idx for idx, ts in enumerate(ts_sec_arr)}

    scenarios = [
        ("0. Без задержки (Close[t])", 0, 0),
        ("1. Задержка +1 бар (Open[t+1])", 1, 1),
        ("2. Задержка +1 бар (Close[t+1])", 1, 0),
        ("3. Стресс-тест (Худшая цена t+1)", 1, 2),
        ("4. Задержка +2 бара (Close[t+2])", 2, 0),
    ]

    for side in ["long", "short"]:
        preds_path = ARTIFACTS_DIR / f"holdout_preds_3cls_{side}.parquet"
        if not preds_path.exists():
            print(f"Файл {preds_path} не найден, пропускаем.")
            continue

        preds_df = pl.read_parquet(preds_path).sort("ts_utc_sec")
        sig_ts = preds_df["ts_utc_sec"].to_numpy()
        ev_bps = preds_df["ev_bps"].to_numpy().astype(np.float64)
        sig_indices = np.array([ts_to_idx.get(int(t), -1) for t in sig_ts], dtype=np.int64)

        cfg = SIDE_CONFIG[side]
        thr = cfg["threshold_bps"]

        print(f"\n{'=' * 82}")
        print(f"ТЕСТ ЗАДЕРЖКИ ИСПОЛНЕНИЯ НА HOLDOUT: {side.upper()} (Порог EV >= {thr:+.2f} б.п.)")
        print(f"{'=' * 82}")

        for name, delay_b, mode in scenarios:
            rets, outcomes = simulate_with_latency_numba(
                signal_bar_idx=sig_indices,
                ev_bps=ev_bps,
                threshold_bps=thr,
                delay_bars=delay_b,
                entry_mode=mode,
                is_long=(side == "long"),
                open_arr=open_arr,
                high_arr=high_arr,
                low_arr=low_arr,
                close_arr=close_arr,
                sigma_arr=sigma_arr,
                day_id_arr=day_id_arr,
                ts_sec_arr=ts_sec_arr,
                horizon=HORIZON_MINS,
                tp_mult=cfg["tp"],
                sl_mult=cfg["sl"],
                min_sigma=cfg["min_sigma"],
                cost=ROUNDTRIP_COST,
            )

            if len(rets) == 0:
                print(f"  {name:<36s} -> сделок: 0")
                continue

            cum_r = np.cumsum(rets)
            peak = np.maximum.accumulate(np.insert(cum_r, 0, 0.0))[1:]
            max_dd = float(np.min(cum_r - peak)) * 100
            gross_win = rets[rets > 0].sum()
            gross_loss = -rets[rets < 0].sum()
            pf = float(gross_win / gross_loss) if gross_loss > 0 else float("inf")

            tp_p = (outcomes == 1).mean() * 100
            to_p = (outcomes == 0).mean() * 100
            sl_p = (outcomes == -1).mean() * 100

            print(
                f"  {name:<36s} -> Сделок: {len(rets):3d} | "
                f"TP/TO/SL: {tp_p:4.1f}/{to_p:4.1f}/{sl_p:4.1f}% | "
                f"Avg: {rets.mean() * 10000:+5.2f} б.п. | Total: {rets.sum() * 100:+6.2f}% | "
                f"PF: {pf:4.2f} | MaxDD: {max_dd:+6.2f}%"
            )


if __name__ == "__main__":
    # run_latency_check()
    run_combined()

