from datetime import timedelta
from pathlib import Path
import polars as pl

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

LEADERS = [
    "CNYRUBF", "USDRUBF", "GLDRUBF",
    "SBER", "LKOH", "GAZP", "ROSN", "NVTK", "TATN", "GMKN", "PLZL", "YDEX", "T",
]


def load_tinvest_1m(ticker: str, prefix: str) -> pl.DataFrame:
    """Загружает 1m свечи из T-Invest и сдвигает метку времени на +1m (момент закрытия бара)."""
    path = RAW_DIR / "tinvest_1m" / f"{ticker}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")

    df = pl.read_parquet(path)
    df = (
        df.with_columns(
            (pl.col("ts_open_utc").dt.convert_time_zone("UTC") + pl.duration(minutes=1)).alias("ts_utc")
        )
        .drop("ts_open_utc")
        .unique(subset=["ts_utc"], keep="last")
        .sort("ts_utc")
    )

    rename_map = {col: f"{prefix}_{col}" for col in df.columns if col != "ts_utc"}
    return df.rename(rename_map)


def load_moex_spot_1m() -> pl.DataFrame | None:
    """Загружает 1m свечи спотового индекса IMOEX из MOEX ISS (время открытия -> закрытия бара)."""
    path = RAW_DIR / "moex_iss" / "IMOEX_spot_1m.parquet"
    if not path.exists():
        print("Предупреждение: файл IMOEX_spot_1m.parquet не найден, слой спот-индекса пропущен.")
        return None

    df = pl.read_parquet(path)
    if df.height == 0:
        return None

    # В MOEX ISS колонка ts_msk — время начала свечи по Москве (UTC+3).
    # Приводим к UTC и добавляем +1 минуту, чтобы получить время закрытия бара.
    df = (
        df.with_columns(
            (
                pl.col("ts_msk")
                .dt.replace_time_zone("Europe/Moscow")
                .dt.convert_time_zone("UTC")
                + pl.duration(minutes=1)
            ).alias("ts_utc")
        )
        .select([
            "ts_utc",
            pl.col("open").cast(pl.Float64).alias("spot_open"),
            pl.col("high").cast(pl.Float64).alias("spot_high"),
            pl.col("low").cast(pl.Float64).alias("spot_low"),
            pl.col("close").cast(pl.Float64).alias("spot_close"),
            pl.col("value").cast(pl.Float64).alias("spot_value"),
        ])
        .unique(subset=["ts_utc"], keep="last")
        .sort("ts_utc")
    )
    return df


def load_moex_futoi_5m() -> pl.DataFrame | None:
    """Загружает 5m позиции FIZ/YUR из MOEX ISS и разворачивает их в широкий формат."""
    path = RAW_DIR / "moex_iss" / "IMOEX_futoi_5m.parquet"
    if not path.exists():
        print("Предупреждение: файл IMOEX_futoi_5m.parquet не найден, слой FUTOI пропущен.")
        return None

    df = pl.read_parquet(path)
    if df.height == 0 or "clgroup" not in df.columns:
        return None

    num_cols = [c for c in ["pos", "pos_long", "pos_short", "pos_long_num", "pos_short_num"] if c in df.columns]

    # В MOEX ISS ts_msk соответствует окончанию 5-минутного интервала
    df = (
        df.with_columns([
            pl.col("ts_msk")
            .dt.replace_time_zone("Europe/Moscow")
            .dt.convert_time_zone("UTC")
            .alias("ts_utc"),
            *[pl.col(c).cast(pl.Float64) for c in num_cols],
        ])
        .filter(pl.col("clgroup").is_in(["FIZ", "YUR"]))
    )

    pivoted = (
        df.pivot(
            on="clgroup",
            index="ts_utc",
            values=num_cols,
            aggregate_function="last",
        )
        .unique(subset=["ts_utc"], keep="last")
        .sort("ts_utc")
    )

    rename_map = {c: f"futoi_{c.lower()}" for c in pivoted.columns if c != "ts_utc"}
    return pivoted.rename(rename_map)


def apply_session_structure(df: pl.DataFrame) -> pl.DataFrame:
    """Фильтрует клиринговые паузы и добавляет календарные/сессионные признаки."""
    df = df.with_columns(
        pl.col("ts_utc").dt.convert_time_zone("Europe/Moscow").alias("ts_msk")
    )

    df = df.with_columns([
        pl.col("ts_msk").dt.hour().cast(pl.Int32).alias("hour_msk"),
        pl.col("ts_msk").dt.minute().cast(pl.Int32).alias("minute_msk"),
        pl.col("ts_msk").dt.weekday().cast(pl.Int8).alias("weekday"),
    ])

    mins_of_day = pl.col("hour_msk") * 60 + pl.col("minute_msk")
    df = df.with_columns(mins_of_day.alias("mins_of_day_msk"))

    # Убираем бары внутри клиринговых окон (14:01-14:05 и 18:51-19:05 МСК),
    # оставляя ровно закрытие перед клирингом (14:00 и 18:50)
    is_in_clearing_pause = (
        ((pl.col("mins_of_day_msk") > 840) & (pl.col("mins_of_day_msk") <= 845))
        | ((pl.col("mins_of_day_msk") > 1130) & (pl.col("mins_of_day_msk") <= 1145))
    )
    df = df.filter(~is_in_clearing_pause)

    df = df.with_columns([
        # Утренняя сессия FORTS: 09:00 - 10:00 МСК
        ((pl.col("mins_of_day_msk") > 540) & (pl.col("mins_of_day_msk") <= 600))
        .cast(pl.Int8)
        .alias("is_morning_session"),
        # Основная сессия (открыт рынок акций): 10:01 - 18:50 МСК
        ((pl.col("mins_of_day_msk") > 600) & (pl.col("mins_of_day_msk") <= 1130))
        .cast(pl.Int8)
        .alias("is_main_session"),
        # Вечерняя сессия: 19:06 - 23:50 МСК
        ((pl.col("mins_of_day_msk") > 1145) & (pl.col("mins_of_day_msk") <= 1430))
        .cast(pl.Int8)
        .alias("is_evening_session"),
        # Зона повышенного риска: 5 минут до/после клирингов и открытия основной сессии
        (
            ((pl.col("mins_of_day_msk") - 600).abs() <= 5)
            | ((pl.col("mins_of_day_msk") - 840).abs() <= 5)
            | ((pl.col("mins_of_day_msk") - 1130).abs() <= 5)
        )
        .cast(pl.Int8)
        .alias("is_session_boundary"),
    ])

    return df


def build_unified_dataset():
    # 1. Базовая сетка — 1m свечи IMOEXF
    base_df = load_tinvest_1m("IMOEXF", prefix="imoexf")
    print(f"1. Базовый ряд IMOEXF: {base_df.height:,} баров ({base_df['ts_utc'].min()} -> {base_df['ts_utc'].max()})")

    # 2. Присоединяем спотовый индекс IMOEX (1m) и считаем базис
    spot_df = load_moex_spot_1m()
    if spot_df is not None:
        base_df = base_df.join_asof(
            spot_df,
            on="ts_utc",
            strategy="backward",
            tolerance=timedelta(minutes=5),
        )
        base_df = base_df.with_columns([
            pl.col("spot_close").is_not_null().cast(pl.Int8).alias("has_spot"),
            (pl.col("imoexf_close") - pl.col("spot_close")).alias("basis_abs"),
            ((pl.col("imoexf_close") - pl.col("spot_close")) / pl.col("spot_close")).alias("basis_rel"),
        ])
        print("2. Присоединен спотовый индекс IMOEX и рассчитан базис (basis_abs, basis_rel)")

    # 3. Присоединяем 1m свечи акций-поводырей и валютных/золотых фьючерсов
    attached_leaders = []
    for ticker in LEADERS:
        path = RAW_DIR / "tinvest_1m" / f"{ticker}.parquet"
        if not path.exists():
            continue

        lead_df = load_tinvest_1m(ticker, prefix=ticker.lower())
        base_df = base_df.join_asof(
            lead_df,
            on="ts_utc",
            strategy="backward",
            tolerance=timedelta(minutes=5),
        )
        attached_leaders.append(ticker)

    print(f"3. Присоединено поводырей ({len(attached_leaders)}): {', '.join(attached_leaders)}")

    # 4. Присоединяем 5m данные FUTOI (открытые позиции FIZ и YUR)
    futoi_df = load_moex_futoi_5m()
    if futoi_df is not None:
        base_df = base_df.join_asof(
            futoi_df,
            on="ts_utc",
            strategy="backward",
            tolerance=timedelta(minutes=15),
        )
        # Добавляем долю чистой позиции физлиц от общего числа открытых контрактов
        if "futoi_pos_fiz" in base_df.columns and "futoi_pos_long_fiz" in base_df.columns:
            base_df = base_df.with_columns([
                pl.col("futoi_pos_fiz").is_not_null().cast(pl.Int8).alias("has_futoi"),
                (
                    (pl.col("futoi_pos_long_fiz") - pl.col("futoi_pos_short_fiz"))
                    / (pl.col("futoi_pos_long_fiz") + pl.col("futoi_pos_short_fiz") + 1e-9)
                ).alias("futoi_fiz_net_ratio"),
            ])
        print("4. Присоединен слой FUTOI (FIZ/YUR)")

    # 5. Очищаем клиринговые паузы и добавляем структуру сессий
    base_df = apply_session_structure(base_df)

    out_file = PROCESSED_DIR / "dataset_imoexf_1m.parquet"
    base_df.write_parquet(out_file, compression="zstd")

    size_mb = out_file.stat().st_size / (1024 * 1024)
    print(f"\nГотово! Файл сохранен: {out_file} ({size_mb:.2f} МБ)")
    print(f"Итоговая размерность: {base_df.height:,} строк x {base_df.width} колонок")


if __name__ == "__main__":
    build_unified_dataset() 