from pathlib import Path
import numpy as np
import polars as pl
from numba import njit

INPUT_FILE = Path("data/processed/dataset_imoexf_1m.parquet")
OUTPUT_FILE = Path("data/processed/ml_dataset_imoexf_1m.parquet")

HORIZON_MINS = 60          # Максимальное время удержания позиции (минут)
ROUNDTRIP_COST = 0.0004    # Издержки на круг (комиссия + проскальзывание = 4 б.п.)

# Откалиброванные пороги для LONG (P20 волатильности) и SHORT (P35 волатильности)
MIN_SIGMA_1M_LONG = 0.000214
TP_MULT_LONG = 1.25
SL_MULT_LONG = 1.0

MIN_SIGMA_1M_SHORT = 0.000283
TP_MULT_SHORT = 1.25
SL_MULT_SHORT = 1.0

# Веса топ-10 бумаг индекса для синтетической корзины поводырей
BASKET_WEIGHTS = {
    "sber": 0.16,
    "lkoh": 0.16,
    "gazp": 0.12,
    "rosn": 0.08,
    "nvtk": 0.07,
    "tatn": 0.07,
    "gmkn": 0.07,
    "plzl": 0.05,
    "ydex": 0.05,
    "t": 0.05,
}
MACRO_TICKERS = ["cnyrubf", "usdrubf", "gldrubf"]


def rolling_within_day(expr: pl.Expr, window: int, bar_idx_col: str = "bar_idx_day") -> pl.Expr:
    """Гарантирует, что скользящее окно не захватывает данные предыдущего торгового дня."""
    return pl.when(pl.col(bar_idx_col) >= (window - 1)).then(expr).otherwise(None)


def build_features(df: pl.DataFrame) -> pl.DataFrame:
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

    # 1. Многомасштабные лог-доходности (включая 2, 10, 20 минут)
    ret_horizons = [1, 2, 3, 5, 10, 15, 20, 30, 60]
    ret_exprs = [
        (pl.col("imoexf_close") / pl.col("imoexf_close").shift(k).over("trade_date"))
        .log()
        .alias(f"imoexf_ret_{k}")
        for k in ret_horizons
    ]
    df = df.with_columns(ret_exprs)

    # 2. Волатильность: Гарман-Класс, Realized Volatility и std доходностей (5, 15, 30, 60)
    log_hl = (pl.col("imoexf_high") / (pl.col("imoexf_low") + eps)).log()
    log_co = (pl.col("imoexf_close") / (pl.col("imoexf_open") + eps)).log()
    gk_var = 0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)

    df = df.with_columns([
        gk_var.alias("_gk_var"),
        (pl.col("imoexf_ret_1") ** 2).alias("_ret1_sq"),
    ])

    vol_windows = [5, 15, 30, 60]
    vol_exprs = []
    for w in vol_windows:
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

    # Нормированный моментум (Sharpe-импульс) и расширение волатильности (режим рынка)
    regime_and_mom_exprs = [
        (pl.col("imoexf_vol_rv_5") / (pl.col("imoexf_vol_rv_30") + eps)).alias("imoexf_vol_exp_rv_5_30"),
        (pl.col("imoexf_vol_rv_15") / (pl.col("imoexf_vol_rv_60") + eps)).alias("imoexf_vol_exp_rv_15_60"),
        (pl.col("imoexf_vol_gk_15") / (pl.col("imoexf_vol_gk_60") + eps)).alias("imoexf_vol_exp_gk_15_60"),
        (
            (pl.col("imoexf_vol_rv_15") - rolling_within_day(pl.col("imoexf_vol_rv_15").rolling_mean(60).over("trade_date"), 60))
            / (rolling_within_day(pl.col("imoexf_vol_rv_15").rolling_std(60).over("trade_date"), 60) + eps)
        ).alias("imoexf_vol_rv_zscore_60"),
    ]
    for k in [2, 3, 5, 10, 15, 20, 30, 60]:
        regime_and_mom_exprs.append(
            (pl.col(f"imoexf_ret_{k}") / (pl.col("imoexf_vol_gk_60") * np.sqrt(k) + eps)).alias(f"imoexf_sharpe_mom_{k}")
        )
    df = df.with_columns(regime_and_mom_exprs)

    # 3. Эффективность тренда (Kaufman Efficiency Ratio) на окнах 5, 15, 30
    df = df.with_columns(
        (pl.col("imoexf_close") - pl.col("imoexf_close").shift(1).over("trade_date")).abs().alias("_abs_step_1")
    )
    trend_exprs = []
    for w in [5, 15, 30]:
        net_change = (pl.col("imoexf_close") - pl.col("imoexf_close").shift(w).over("trade_date")).abs()
        path_length = rolling_within_day(pl.col("_abs_step_1").rolling_sum(w).over("trade_date"), w)
        trend_exprs.append((net_change / (path_length + eps)).alias(f"imoexf_trend_eff_{w}"))
    df = df.with_columns(trend_exprs)

    # 4. Морфология свечи: тело, верхняя и нижняя тени, относительный диапазон, CLV
    hl_range = pl.col("imoexf_high") - pl.col("imoexf_low")
    body_abs = (pl.col("imoexf_close") - pl.col("imoexf_open")).abs()
    body_signed = pl.col("imoexf_close") - pl.col("imoexf_open")
    upper_shadow = pl.col("imoexf_high") - pl.max_horizontal("imoexf_open", "imoexf_close")
    lower_shadow = pl.min_horizontal("imoexf_open", "imoexf_close") - pl.col("imoexf_low")
    clv = ((pl.col("imoexf_close") - pl.col("imoexf_low")) - (pl.col("imoexf_high") - pl.col("imoexf_close"))) / (
        hl_range + eps
    )

    df = df.with_columns([
        (hl_range / (pl.col("imoexf_close") + eps)).alias("imoexf_candle_rel_range"),
        (body_abs / (hl_range + eps)).alias("imoexf_candle_body_ratio"),
        (body_signed / (pl.col("imoexf_close") + eps)).alias("imoexf_candle_body_signed"),
        (upper_shadow / (hl_range + eps)).alias("imoexf_candle_upper_shadow_ratio"),
        (lower_shadow / (hl_range + eps)).alias("imoexf_candle_lower_shadow_ratio"),
        (upper_shadow / (pl.col("imoexf_close") + eps)).alias("imoexf_candle_upper_shadow_rel"),
        (lower_shadow / (pl.col("imoexf_close") + eps)).alias("imoexf_candle_lower_shadow_rel"),
        clv.alias("imoexf_clv_1"),
    ])
    df = df.with_columns(
        rolling_within_day(pl.col("imoexf_clv_1").rolling_mean(5).over("trade_date"), 5).alias("imoexf_clv_mean_5")
    )

    # 5. Положение цены закрытия в диапазонах 15, 30, 60 минут
    pos_exprs = []
    for w in [15, 30, 60]:
        roll_high = rolling_within_day(pl.col("imoexf_high").rolling_max(w).over("trade_date"), w)
        roll_low = rolling_within_day(pl.col("imoexf_low").rolling_min(w).over("trade_date"), w)
        pos_exprs.append(
            ((pl.col("imoexf_close") - roll_low) / (roll_high - roll_low + eps)).alias(f"imoexf_price_pos_{w}")
        )
    df = df.with_columns(pos_exprs)

    # 6. Объем: RVOL и Z-score на окнах 15, 30, 60 минут
    vol_float = pl.col("imoexf_volume").cast(pl.Float64)
    vol_exprs = []
    for w in [15, 30, 60]:
        v_mean = rolling_within_day(vol_float.rolling_mean(w).over("trade_date"), w)
        v_std = rolling_within_day(vol_float.rolling_std(w).over("trade_date"), w)
        vol_exprs.extend([
            (vol_float / (v_mean + eps)).alias(f"imoexf_rvol_{w}"),
            ((vol_float - v_mean) / (v_std + eps)).alias(f"imoexf_vol_zscore_{w}"),
        ])
    df = df.with_columns(vol_exprs)
    df = df.with_columns(
        (pl.col("imoexf_clv_1") * pl.col("imoexf_rvol_30")).alias("imoexf_signed_rvol_30")
    )

    # 6b. Отклонение от скользящего VWAP на окнах 30 и 60 минут
    pv = pl.col("imoexf_close") * vol_float
    vwap_exprs = []
    for w in [30, 60]:
        vw = rolling_within_day(pv.rolling_sum(w).over("trade_date"), w) / (
            rolling_within_day(vol_float.rolling_sum(w).over("trade_date"), w) + eps
        )
        vwap_exprs.append(((pl.col("imoexf_close") - vw) / (vw + eps)).alias(f"imoexf_vwap_dev_{w}"))
    df = df.with_columns(vwap_exprs)

    # 7. Арбитражный базис (IMOEXF vs спот IMOEX)
    if "basis_rel" in df.columns and "spot_close" in df.columns:
        basis_mean_60 = rolling_within_day(pl.col("basis_rel").rolling_mean(60).over("trade_date"), 60)
        basis_std_60 = rolling_within_day(pl.col("basis_rel").rolling_std(60).over("trade_date"), 60)
        basis_mean_15 = rolling_within_day(pl.col("basis_rel").rolling_mean(15).over("trade_date"), 15)
        basis_std_15 = rolling_within_day(pl.col("basis_rel").rolling_std(15).over("trade_date"), 15)

        df = df.with_columns([
            ((pl.col("basis_rel") - basis_mean_60) / (basis_std_60 + eps)).alias("basis_zscore_60"),
            ((pl.col("basis_rel") - basis_mean_15) / (basis_std_15 + eps)).alias("basis_zscore_15"),
            (pl.col("basis_rel") - pl.col("basis_rel").shift(5).over("trade_date")).alias("basis_diff_5"),
            (pl.col("basis_rel") - pl.col("basis_rel").shift(15).over("trade_date")).alias("basis_diff_15"),
            (
                (pl.col("spot_close") / pl.col("spot_close").shift(3).over("trade_date")).log()
                - pl.col("imoexf_ret_3")
            ).alias("spot_lead_lag_3"),
        ])

    # 8. Синтетическая корзина акций-поводырей: доходность, ширина рынка и разброс компонентов
    available_leaders = {t: w for t, w in BASKET_WEIGHTS.items() if f"{t}_close" in df.columns}
    if available_leaders:
        total_w = sum(available_leaders.values())
        norm_weights = {t: w / total_w for t, w in available_leaders.items()}
        n_leaders = len(norm_weights)

        lead_ret_exprs = []
        for t in norm_weights:
            for k in [1, 3, 5]:
                lead_ret_exprs.append(
                    (pl.col(f"{t}_close") / pl.col(f"{t}_close").shift(k).over("trade_date"))
                    .log()
                    .alias(f"_{t}_ret_{k}")
                )
        df = df.with_columns(lead_ret_exprs)

        basket_exprs = []
        for k in [1, 3, 5]:
            ret_cols_k = [pl.col(f"_{t}_ret_{k}").fill_null(0.0) for t in norm_weights]
            weighted_mean = sum(pl.col(f"_{t}_ret_{k}").fill_null(0.0) * w for t, w in norm_weights.items())
            equal_mean = sum(ret_cols_k) / n_leaders
            # Кросс-секционный разброс (std) доходностей акций корзины на горизонте k
            cross_var = sum((col - equal_mean) ** 2 for col in ret_cols_k) / n_leaders
            # Ширина рынка: доля бумаг с положительной доходностью за k минут
            breadth = sum((pl.col(f"_{t}_ret_{k}") > 0).cast(pl.Float64).fill_null(0.5) for t in norm_weights) / n_leaders

            basket_exprs.extend([
                weighted_mean.alias(f"basket_ret_{k}"),
                breadth.alias(f"basket_breadth_{k}"),
                (cross_var + eps).sqrt().alias(f"basket_dispersion_{k}"),
            ])

        df = df.with_columns(basket_exprs)

        df = df.with_columns([
            (pl.col("basket_ret_1") - pl.col("imoexf_ret_1")).alias("basket_vs_fut_diff_1"),
            (pl.col("basket_ret_3") - pl.col("imoexf_ret_3")).alias("basket_vs_fut_diff_3"),
            (pl.col("basket_ret_5") - pl.col("imoexf_ret_5")).alias("basket_vs_fut_diff_5"),
        ])

    # 9. Валютные и товарные поводыри (CNYRUBF, USDRUBF, GLDRUBF)
    macro_exprs = []
    for m in MACRO_TICKERS:
        if f"{m}_close" in df.columns:
            for k in [5, 15, 60]:
                macro_exprs.append(
                    (pl.col(f"{m}_close") / pl.col(f"{m}_close").shift(k).over("trade_date"))
                    .log()
                    .alias(f"{m}_ret_{k}")
                )
    if macro_exprs:
        df = df.with_columns(macro_exprs)
    if "basket_ret_5" in df.columns and "usdrubf_ret_5" in df.columns:
        df = df.with_columns(
            (pl.col("basket_ret_5") - pl.col("usdrubf_ret_5")).alias("basket_vs_usdrubf_5")
        )

    # 10. Циклическое время внутри дня и день недели
    day_angle = 2.0 * np.pi * pl.col("mins_of_day_msk").cast(pl.Float64) / 1440.0
    week_angle = 2.0 * np.pi * (pl.col("weekday").cast(pl.Float64) - 1.0) / 5.0
    df = df.with_columns([
        day_angle.sin().alias("time_sin"),
        day_angle.cos().alias("time_cos"),
        week_angle.sin().alias("weekday_sin"),
        week_angle.cos().alias("weekday_cos"),
        (1130 - pl.col("mins_of_day_msk")).clip(lower_bound=0).alias("mins_to_evening_clearing"),
    ])

    temp_cols = [c for c in df.columns if c.startswith("_")]
    return df.drop(temp_cols)




@njit
def compute_triple_barrier_numba(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    sigma: np.ndarray,
    day_id: np.ndarray,
    can_enter: np.ndarray,
    horizon: int,
    tp_mult_long: float,
    sl_mult_long: float,
    min_sigma_long: float,
    tp_mult_short: float,
    sl_mult_short: float,
    min_sigma_short: float,
    cost: float,
):
    """
    Возвращает 3-классовые таргеты {-1, 0, 1}, индексы закрытия и
    фактическую чистую доходность каждой сделки (с учетом cost на всех исходах).
    """
    n = len(close)
    y_long = np.full(n, -99, dtype=np.int8)
    y_short = np.full(n, -99, dtype=np.int8)
    end_idx_long = np.full(n, -1, dtype=np.int64)
    end_idx_short = np.full(n, -1, dtype=np.int64)
    ret_long = np.full(n, np.nan, dtype=np.float64)
    ret_short = np.full(n, np.nan, dtype=np.float64)

    sqrt_h = np.sqrt(float(horizon))

    for i in range(n):
        if can_enter[i] == 0 or np.isnan(sigma[i]) or np.isnan(close[i]):
            continue

        entry = close[i]

        # --- LONG ---
        vol_long = max(sigma[i], min_sigma_long) * sqrt_h
        tp_long = entry * (1.0 + tp_mult_long * vol_long + cost)
        sl_long = entry * (1.0 - sl_mult_long * vol_long)

        res_l = 0
        end_l = i
        for j in range(1, horizon + 1):
            idx = i + j
            if idx >= n or day_id[idx] != day_id[i]:
                break
            end_l = idx
            if low[idx] <= sl_long:
                res_l = -1
                break
            if high[idx] >= tp_long:
                res_l = 1
                break

        y_long[i] = res_l
        end_idx_long[i] = end_l
        if res_l == 1:
            ret_long[i] = tp_mult_long * vol_long
        elif res_l == -1:
            ret_long[i] = -(sl_mult_long * vol_long + cost)
        else:
            ret_long[i] = (close[end_l] - entry) / entry - cost

        # --- SHORT ---
        vol_short = max(sigma[i], min_sigma_short) * sqrt_h
        tp_short = entry * (1.0 - tp_mult_short * vol_short - cost)
        sl_short = entry * (1.0 + sl_mult_short * vol_short)

        res_s = 0
        end_s = i
        for j in range(1, horizon + 1):
            idx = i + j
            if idx >= n or day_id[idx] != day_id[i]:
                break
            end_s = idx
            if high[idx] >= sl_short:
                res_s = -1
                break
            if low[idx] <= tp_short:
                res_s = 1
                break

        y_short[i] = res_s
        end_idx_short[i] = end_s
        if res_s == 1:
            ret_short[i] = tp_mult_short * vol_short
        elif res_s == -1:
            ret_short[i] = -(sl_mult_short * vol_short + cost)
        else:
            ret_short[i] = (entry - close[end_s]) / entry - cost

    return y_long, y_short, end_idx_long, end_idx_short, ret_long, ret_short




def build_ml_dataset():
    df = pl.read_parquet(INPUT_FILE)
    print(f"Загружен датасет: {df.height:,} строк x {df.width} колонок")

    df = build_features(df)

    last_entry_min = 1130 - HORIZON_MINS - 5
    df = df.with_columns(
        (
            (pl.col("is_main_session") == 1)
            & (pl.col("mins_of_day_msk") >= 615)
            & (pl.col("mins_of_day_msk") <= last_entry_min)
            & (pl.col("is_session_boundary") == 0)
            & pl.col("imoexf_vol_gk_60").is_not_null()
        )
        .cast(pl.Int8)
        .alias("can_trade")
    )

    y_long, y_short, end_idx_l, end_idx_s, ret_l, ret_s = compute_triple_barrier_numba(
        close=df["imoexf_close"].to_numpy(),
        high=df["imoexf_high"].to_numpy(),
        low=df["imoexf_low"].to_numpy(),
        sigma=df["imoexf_vol_gk_60"].to_numpy(),
        day_id=df["day_id"].to_numpy(),
        can_enter=df["can_trade"].to_numpy(),
        horizon=HORIZON_MINS,
        tp_mult_long=TP_MULT_LONG,
        sl_mult_long=SL_MULT_LONG,
        min_sigma_long=MIN_SIGMA_1M_LONG,
        tp_mult_short=TP_MULT_SHORT,
        sl_mult_short=SL_MULT_SHORT,
        min_sigma_short=MIN_SIGMA_1M_SHORT,
        cost=ROUNDTRIP_COST,
    )

    ts_arr = df["ts_utc"].to_numpy()
    t_end_long = np.where(end_idx_l >= 0, ts_arr[np.maximum(end_idx_l, 0)], np.datetime64("NaT"))
    t_end_short = np.where(end_idx_s >= 0, ts_arr[np.maximum(end_idx_s, 0)], np.datetime64("NaT"))

    df = df.with_columns([
        pl.Series("target_long", y_long),
        pl.Series("target_short", y_short),
        pl.Series("t_end_long_utc", t_end_long),
        pl.Series("t_end_short_utc", t_end_short),
        pl.Series("realized_ret_long", ret_l),
        pl.Series("realized_ret_short", ret_s),
    ])

    ml_df = df.filter(pl.col("can_trade") == 1)
    if ml_df.height == 0:
        raise RuntimeError("После фильтрации can_trade == 1 не осталось ни одной строки.")

    feature_cols = [
        c for c in ml_df.columns
        if not c.endswith(("_open", "_high", "_low", "_close", "_volume", "_value"))
        and not c.startswith("futoi_")
        and c not in {"basis_abs", "bar_idx_day", "day_id", "can_trade", "has_futoi"}
    ]

    ml_df = ml_df.select(feature_cols)
    ml_df.write_parquet(OUTPUT_FILE, compression="zstd")

    long_rate = float(ml_df["target_long"].mean()) * 100
    short_rate = float(ml_df["target_short"].mean()) * 100
    print(f"Готово! ML-датасет сохранен в {OUTPUT_FILE}")
    print(f"Строк для обучения/валидации: {ml_df.height:,} x {ml_df.width} колонок")
    print(f"Баланс классов: target_long=1 -> {long_rate:.2f}%, target_short=1 -> {short_rate:.2f}%")


if __name__ == "__main__":
    build_ml_dataset()






# @njit
# def compute_triple_barrier_numba(
#     close: np.ndarray,
#     high: np.ndarray,
#     low: np.ndarray,
#     sigma: np.ndarray,
#     day_id: np.ndarray,
#     can_enter: np.ndarray,
#     horizon: int,
#     tp_mult_long: float,
#     sl_mult_long: float,
#     min_sigma_long: float,
#     tp_mult_short: float,
#     sl_mult_short: float,
#     min_sigma_short: float,
#     cost: float,
# ):
#     """
#     Вычисляет асимметричные бинарные таргеты y_long и y_short с раздельными
#     порогами минимальной волатильности и множителями барьеров.
#     """
#     n = len(close)
#     y_long = np.full(n, -1, dtype=np.int8)
#     y_short = np.full(n, -1, dtype=np.int8)
#     end_idx_long = np.full(n, -1, dtype=np.int64)
#     end_idx_short = np.full(n, -1, dtype=np.int64)

#     sqrt_h = np.sqrt(float(horizon))

#     for i in range(n):
#         if can_enter[i] == 0 or np.isnan(sigma[i]) or np.isnan(close[i]):
#             continue

#         entry = close[i]

#         # --- LONG BARRIERS ---
#         vol_long = max(sigma[i], min_sigma_long) * sqrt_h
#         tp_long = entry * (1.0 + tp_mult_long * vol_long + cost)
#         sl_long = entry * (1.0 - sl_mult_long * vol_long)

#         res_l = 0
#         end_l = i
#         for j in range(1, horizon + 1):
#             idx = i + j
#             if idx >= n or day_id[idx] != day_id[i]:
#                 break
#             end_l = idx
#             hit_sl = low[idx] <= sl_long
#             hit_tp = high[idx] >= tp_long
#             if hit_sl:
#                 res_l = 0
#                 break
#             if hit_tp:
#                 res_l = 1
#                 break

#         y_long[i] = res_l
#         end_idx_long[i] = end_l

#         # --- SHORT BARRIERS ---
#         vol_short = max(sigma[i], min_sigma_short) * sqrt_h
#         tp_short = entry * (1.0 - tp_mult_short * vol_short - cost)
#         sl_short = entry * (1.0 + sl_mult_short * vol_short)

#         res_s = 0
#         end_s = i
#         for j in range(1, horizon + 1):
#             idx = i + j
#             if idx >= n or day_id[idx] != day_id[i]:
#                 break
#             end_s = idx
#             hit_sl = high[idx] >= sl_short
#             hit_tp = low[idx] <= tp_short
#             if hit_sl:
#                 res_s = 0
#                 break
#             if hit_tp:
#                 res_s = 1
#                 break

#         y_short[i] = res_s
#         end_idx_short[i] = end_s

#     return y_long, y_short, end_idx_long, end_idx_short
# почему то сдвиг в проценте шорта!!!!