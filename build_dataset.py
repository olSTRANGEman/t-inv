from datetime import timedelta
from pathlib import Path
import polars as pl

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def load_tinvest_bar(ticker: str, prefix: str) -> pl.DataFrame:
    """Загружает 1m свечи и сдвигает метку времени на +1 минуту (время закрытия бара)."""
    path = RAW_DIR / "tinvest_1m" / f"{ticker}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")

    df = pl.read_parquet(path)

    # Приводим к UTC без смещения и сдвигаем на +1m: бар [10:00, 10:01) доступен в 10:01:00
    df = (
        df.with_columns(
            (pl.col("ts_open_utc").dt.convert_time_zone("UTC") + pl.duration(minutes=1)).alias("ts_utc")
        )
        .drop("ts_open_utc")
        .sort("ts_utc")
    )

    # Переименовываем колонки с префиксом тикера
    rename_map = {col: f"{prefix}_{col}" for col in df.columns if col != "ts_utc"}
    return df.rename(rename_map)


def load_moexalgo_table(name: str, prefix: str) -> pl.DataFrame | None:
    """Загружает 5m таблицу AlgoPack/FUTOI, переводит MSK -> UTC и фильтрует лишние колонки."""
    path = RAW_DIR / "moexalgo_5m" / f"IMOEXF_{name}.parquet"
    if not path.exists():
        print(f"Пропуск {name}: файл отсутствует")
        return None

    df = pl.read_parquet(path)
    if "ts" not in df.columns or df.height == 0:
        return None

    # В moexalgo ts задан в МСК (UTC+3) и соответствует окончанию 5m интервала
    df = df.with_columns(
        pl.col("ts")
        .dt.replace_time_zone("Europe/Moscow")
        .dt.convert_time_zone("UTC")
        .alias("ts_utc")
    )

    # Для FUTOI обычно две строки на один ts: FIZ (физлица) и YUR (юрлица) — разворачиваем в широкий формат
    if name == "futoi" and "clgroup" in df.columns:
        num_cols = [c for c in ["pos", "pos_long", "pos_short", "pos_long_num", "pos_short_num"] if c in df.columns]
        df = df.pivot(on="clgroup", index="ts_utc", values=num_cols, aggregate_function="first")

    drop_cols = {"ts", "ticker", "secid", "boardid", "systime", "tradedate", "tradetime"}
    keep_cols = [c for c in df.columns if c not in drop_cols and c != "ts_utc"]

    df = df.select(["ts_utc"] + keep_cols).unique(subset=["ts_utc"]).sort("ts_utc")
    rename_map = {c: f"{prefix}_{c}" for c in keep_cols}
    return df.rename(rename_map)


def add_session_flags(df: pl.DataFrame) -> pl.DataFrame:
    """Добавляет московское время, торговые сессии и дистанцию до клирингов."""
    df = df.with_columns(
        pl.col("ts_utc").dt.convert_time_zone("Europe/Moscow").alias("ts_msk")
    )

    df = df.with_columns([
        pl.col("ts_msk").dt.hour().alias("hour_msk"),
        pl.col("ts_msk").dt.minute().alias("minute_msk"),
        pl.col("ts_msk").dt.weekday().alias("weekday"),
    ])

    # Минуты от начала суток (МСК)
    mins_of_day = pl.col("hour_msk") * 60 + pl.col("minute_msk")

    df = df.with_columns([
        mins_of_day.alias("mins_of_day_msk"),
        # Основная сессия рынка акций: 10:00 (600) - 18:50 (1130)
        ((mins_of_day >= 600) & (mins_of_day < 1130)).cast(pl.Int8).alias("is_main_session"),
        # Вечерняя сессия: 19:05 (1145) - 23:50 (1430)
        ((mins_of_day >= 1145) & (mins_of_day <= 1430)).cast(pl.Int8).alias("is_evening_session"),
        # Опасные зоны: 5 минут до и после дневного (14:00 = 840) и вечернего (18:50 = 1130) клиринга
        (
            ((mins_of_day - 840).abs() <= 5) |
            ((mins_of_day - 1130).abs() <= 5)
        ).cast(pl.Int8).alias("is_near_clearing"),
    ])

    return df


def build_unified_dataset():
    # 1. Базовая сетка времени — минутные бары самого IMOEXF
    base_df = load_tinvest_bar("IMOEXF", prefix="imoexf")
    print(f"Базовый ряд IMOEXF: {base_df.height:,} строк ({base_df['ts_utc'].min()} -> {base_df['ts_utc'].max()})")

    # 2. Подтягиваем поводыри (акции индекса и валютные/товарные фьючерсы)
    # tolerance="5m": если по акции не было сделок больше 5 минут (например, вечерняя пауза), ставим null, а не тянем старую цену
    leaders = [
        "CNYRUBF", "USDRUBF", "GLDRUBF",
        "SBER", "LKOH", "GAZP", "ROSN", "NVTK", "TATN", "GMKN", "PLZL", "YDEX", "T"
    ]

    for ticker in leaders:
        path = RAW_DIR / "tinvest_1m" / f"{ticker}.parquet"
        if not path.exists():
            print(f"Поводырь {ticker} не найден, пропускаем")
            continue

        lead_df = load_tinvest_bar(ticker, prefix=ticker.lower())
        base_df = base_df.join_asof(
            lead_df,
            on="ts_utc",
            strategy="backward",
            tolerance=timedelta(minutes=5),
        )

    # 3. Подтягиваем 5-минутные данные MOEX AlgoPack и FUTOI
    # tolerance="15m": 5m стата актуальна до выхода следующей 5-минутки (с небольшим запасом на задержку публикации)
    algo_sources = ["tradestats", "orderstats", "obstats", "futoi"]
    for src in algo_sources:
        algo_df = load_moexalgo_table(src, prefix=src)
        if algo_df is not None:
            base_df = base_df.join_asof(
                algo_df,
                on="ts_utc",
                strategy="backward",
                tolerance=timedelta(minutes=15),
            )
            print(f"Присоединен слой: {src}")

    # 4. Добавляем временные флаги и сессии
    base_df = add_session_flags(base_df)

    # Сохраняем итоговый датасет
    out_file = PROCESSED_DIR / "dataset_imoexf_1m.parquet"
    base_df.write_parquet(out_file, compression="zstd")
    print(f"\nГотово! Итоговый датасет: {out_file}")
    print(f"Размерность: {base_df.height:,} строк x {base_df.width} колонок")


if __name__ == "__main__":
    build_unified_dataset()