from pathlib import Path
import numpy as np
import polars as pl
from numba import njit
from dataset_features import build_features

INPUT_FILE = Path("data/processed/dataset_imoexf_1m.parquet")
TRAIN_FRACTION = 0.65       # Калибруемся строго на первых 65% истории
ROUNDTRIP_COST = 0.0004     # 4 б.п. на круг (комиссия + проскальзывание)


@njit
def evaluate_barrier_grid_numba(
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
    """Возвращает статистику исходов (TP, SL, Timeout) и средние чистые доходности по каждому исходу."""
    n = len(close)
    sqrt_h = np.sqrt(float(horizon))

    cnt_total = 0
    cnt_tp = 0
    cnt_sl = 0
    cnt_to = 0

    sum_ret_tp = 0.0
    sum_ret_sl = 0.0
    sum_ret_to = 0.0

    for i in range(n):
        if can_enter[i] == 0 or np.isnan(sigma[i]) or np.isnan(close[i]):
            continue

        entry = close[i]
        vol = max(sigma[i], min_sigma) * sqrt_h

        if is_long:
            tp_price = entry * (1.0 + tp_mult * vol + cost)
            sl_price = entry * (1.0 - sl_mult * vol)
        else:
            tp_price = entry * (1.0 - tp_mult * vol - cost)
            sl_price = entry * (1.0 + sl_mult * vol)

        outcome = 0  # 1 = TP, -1 = SL, 0 = Timeout
        exit_price = entry

        for j in range(1, horizon + 1):
            idx = i + j
            if idx >= n or day_id[idx] != day_id[i]:
                break
            exit_price = close[idx]

            if is_long:
                hit_sl = low[idx] <= sl_price
                hit_tp = high[idx] >= tp_price
            else:
                hit_sl = high[idx] >= sl_price
                hit_tp = low[idx] <= tp_price

            if hit_sl:
                outcome = -1
                break
            if hit_tp:
                outcome = 1
                break

        cnt_total += 1
        if outcome == 1:
            cnt_tp += 1
            # Чистая прибыль по TP (сверх издержек)
            sum_ret_tp += tp_mult * vol
        elif outcome == -1:
            cnt_sl += 1
            # Чистый убыток по SL с учетом издержек
            sum_ret_sl += -(sl_mult * vol + cost)
        else:
            cnt_to += 1
            raw_ret = (exit_price - entry) / entry if is_long else (entry - exit_price) / entry
            sum_ret_to += (raw_ret - cost)

    if cnt_total == 0:
        return 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    tp_rate = cnt_tp / cnt_total
    sl_rate = cnt_sl / cnt_total
    to_rate = cnt_to / cnt_total

    avg_tp = sum_ret_tp / max(cnt_tp, 1)
    avg_sl = sum_ret_sl / max(cnt_sl, 1)
    avg_to = sum_ret_to / max(cnt_to, 1)

    return cnt_total, tp_rate, sl_rate, to_rate, avg_tp, avg_sl, avg_to


def run_calibration():
    df = pl.read_parquet(INPUT_FILE)
    df = build_features(df)

    # Берем только train-период по времени
    cutoff_idx = int(df.height * TRAIN_FRACTION)
    train_df = df.slice(0, cutoff_idx)
    print(f"Период калибровки (Train): {train_df['ts_msk'].min()} -> {train_df['ts_msk'].max()}")

    # 1. Смотрим эмпирические перцентили 1m волатильности Гармана-Класса в основную сессию
    main_vol = (
        train_df.filter((pl.col("is_main_session") == 1) & pl.col("imoexf_vol_gk_60").is_not_null())
        ["imoexf_vol_gk_60"]
        .to_numpy()
    )

    quantiles = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.75, 0.90]
    print("\n=== ЭМПИРИЧЕСКИЕ ПЕРЦЕНТИЛИ ВОЛАТИЛЬНОСТИ (imoexf_vol_gk_60) ===")
    for q in quantiles:
        val = np.quantile(main_vol, q)
        print(f"  P{int(q*100):02d}: {val:.6f}  (за 30m: {val * np.sqrt(30) * 10000:.1f} б.п., за 60m: {val * np.sqrt(60) * 10000:.1f} б.п.)")

    # 2. Перебор конфигураций барьеров для LONG и SHORT
    p20 = float(np.quantile(main_vol, 0.20))
    p35 = float(np.quantile(main_vol, 0.35))

    configs = [
        # (horizon, tp_mult, sl_mult, min_sigma)
        (30, 1.5, 1.0, p20),
        (30, 1.2, 1.0, p20),
        (45, 1.25, 1.0, p20),
        (60, 1.25, 1.0, p20),
        (45, 1.25, 1.0, p35),
        (60, 1.25, 1.0, p35),
    ]

    for side_name, is_long in [("LONG", True), ("SHORT", False)]:
        print(f"\n=== КАЛИБРОВКА БАРЬЕРОВ: {side_name} ===")
        rows = []
        for horizon, tp_m, sl_m, min_sig in configs:
            last_entry_min = 1130 - horizon - 5
            can_enter = (
                (train_df["is_main_session"] == 1)
                & (train_df["mins_of_day_msk"] >= 615)
                & (train_df["mins_of_day_msk"] <= last_entry_min)
                & (train_df["is_session_boundary"] == 0)
                & train_df["imoexf_vol_gk_60"].is_not_null()
            ).to_numpy().astype(np.int8)

            total, tp_r, sl_r, to_r, avg_tp, avg_sl, avg_to = evaluate_barrier_grid_numba(
                close=train_df["imoexf_close"].to_numpy(),
                high=train_df["imoexf_high"].to_numpy(),
                low=train_df["imoexf_low"].to_numpy(),
                sigma=train_df["imoexf_vol_gk_60"].to_numpy(),
                day_id=train_df["day_id"].to_numpy(),
                can_enter=can_enter,
                horizon=horizon,
                tp_mult=tp_m,
                sl_mult=sl_m,
                min_sigma=min_sig,
                cost=ROUNDTRIP_COST,
                is_long=is_long,
            )

            # Оценка требуемой точности p* (при сохранении пропорции между SL и Timeout)
            non_tp_rate = max(sl_r + to_r, 1e-9)
            avg_non_tp = (sl_r * avg_sl + to_r * avg_to) / non_tp_rate
            breakeven_p = -avg_non_tp / (avg_tp - avg_non_tp + 1e-12)

            rows.append({
                "H (мин)": horizon,
                "TP/SL": f"{tp_m}/{sl_m}",
                "min_sigma": round(min_sig, 6),
                "TP %": round(tp_r * 100, 1),
                "SL %": round(sl_r * 100, 1),
                "Timeout %": round(to_r * 100, 1),
                "Avg TP (б.п.)": round(avg_tp * 10000, 1),
                "Avg SL (б.п.)": round(avg_sl * 10000, 1),
                "Нужный WinRate %": round(breakeven_p * 100, 1),
            })

        print(pl.DataFrame(rows))


if __name__ == "__main__":
    run_calibration()