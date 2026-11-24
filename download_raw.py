import io
import os
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import polars as pl
import requests
from dotenv import load_dotenv
from moexalgo import Ticker, session
from t_tech.invest import CandleInterval, Client, InstrumentStatus
from t_tech.invest.exceptions import RequestError
from tqdm import tqdm
import urllib3

load_dotenv()

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

TINVEST_TOKEN = os.getenv("TINVEST_TOKEN")
MOEX_API_KEY = os.getenv("MOEX_API_KEY")
DEFAULT_START_DATE = datetime.fromisoformat(os.getenv("START_DATE", "2022-06-01")).replace(tzinfo=timezone.utc)
END_DATE = datetime.now(timezone.utc)

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

FUTURES_TICKERS = ["IMOEXF", "CNYRUBF", "USDRUBF", "GLDRUBF"]
SHARES_TICKERS = ["SBER", "LKOH", "GAZP", "ROSN", "NVTK", "TATN", "GMKN", "PLZL", "YDEX", "T"]

HISTORY_ARCHIVE_URL = "https://invest-public-api.tbank.ru/history-data"
MOEX_ISS_BASE = "https://iss.moex.com/iss"


def q_to_float(q) -> float:
    return q.units + q.nano / 1e9


def resolve_instruments(client: Client) -> dict[str, str]:
    """Находит instrument_uid по тикерам среди фьючерсов и акций Мосбиржи."""
    uid_map = {}

    futures = client.instruments.futures(instrument_status=InstrumentStatus.INSTRUMENT_STATUS_BASE).instruments
    for f in futures:
        if f.ticker in FUTURES_TICKERS:
            uid_map[f.ticker] = f.uid

    shares = client.instruments.shares(instrument_status=InstrumentStatus.INSTRUMENT_STATUS_BASE).instruments
    for s in shares:
        if s.ticker in SHARES_TICKERS and s.class_code == "TQBR":
            uid_map[s.ticker] = s.uid

    return uid_map

def download_yearly_zip(uid: str, year: int) -> pl.DataFrame | None:
    """Скачивает годовой ZIP-архив 1m свечей из T-Invest с ретраями при обрыве соединения."""
    headers = {
        "Authorization": f"Bearer {TINVEST_TOKEN}",
        "Connection": "close",
    }
    params = {"instrumentId": uid, "year": year}
    buf = None

    for attempt in range(5):
        try:
            with requests.get(
                HISTORY_ARCHIVE_URL,
                headers=headers,
                params=params,
                timeout=(15, 120),
                verify=False,
                stream=True,
            ) as resp:
                if resp.status_code == 404:
                    return None
                if resp.status_code == 429:
                    time.sleep(10 * (attempt + 1))
                    continue
                resp.raise_for_status()

                tmp_buf = io.BytesIO()
                for chunk in resp.iter_content(chunk_size=256 * 1024):
                    if chunk:
                        tmp_buf.write(chunk)
                tmp_buf.seek(0)
                buf = tmp_buf
                break
        except requests.exceptions.RequestException:
            if attempt == 4:
                raise
            time.sleep(3 * (attempt + 1))

    if buf is None:
        return None

    csv_frames = []
    col_names = ["uid", "ts_open_utc", "open", "close", "high", "low", "volume"]
    col_dtypes = {
        "uid": pl.Utf8,
        "ts_open_utc": pl.Utf8,
        "open": pl.Float64,
        "close": pl.Float64,
        "high": pl.Float64,
        "low": pl.Float64,
        "volume": pl.Int64,
    }

    with zipfile.ZipFile(buf) as zf:
        for member in zf.namelist():
            if not member.endswith(".csv"):
                continue
            raw_bytes = zf.read(member)
            if not raw_bytes.strip():
                continue

            day_df = pl.read_csv(
                io.BytesIO(raw_bytes),
                has_header=False,
                separator=";",
                new_columns=col_names,
                schema_overrides=col_dtypes,
                extra_columns="ignore",
            )
            csv_frames.append(day_df)

    if not csv_frames:
        return None

    year_df = pl.concat(csv_frames, how="vertical")
    return (
        year_df.with_columns(pl.col("ts_open_utc").str.to_datetime(time_zone="UTC"))
        .select(["ts_open_utc", "open", "high", "low", "close", "volume"])
        .sort("ts_open_utc")
    )

def fetch_grpc_tail(client: Client, uid: str, start_dt: datetime, end_dt: datetime) -> pl.DataFrame | None:
    """Докачивает свежий хвост минутных свечей через gRPC get_all_candles."""
    if start_dt >= end_dt - timedelta(minutes=1):
        return None

    rows = []
    current_from = start_dt
    backoff = 5

    while True:
        try:
            candles = client.get_all_candles(
                instrument_id=uid,
                from_=current_from,
                to=end_dt,
                interval=CandleInterval.CANDLE_INTERVAL_1_MIN,
            )
            for c in candles:
                if not c.is_complete:
                    continue
                rows.append({
                    "ts_open_utc": c.time,
                    "open": q_to_float(c.open),
                    "high": q_to_float(c.high),
                    "low": q_to_float(c.low),
                    "close": q_to_float(c.close),
                    "volume": c.volume,
                })
                current_from = c.time
            break
        except RequestError as e:
            if "RESOURCE_EXHAUSTED" in str(e) or getattr(e, "code", None) == 8:
                time.sleep(backoff)
                backoff = min(backoff * 2, 60)
                continue
            raise

    if not rows:
        return None

    return (
        pl.DataFrame(rows)
        .with_columns(pl.col("ts_open_utc").dt.convert_time_zone("UTC"))
        .sort("ts_open_utc")
    )


def download_tinvest_data():
    if not TINVEST_TOKEN:
        raise ValueError("Не задан TINVEST_TOKEN в файле .env")

    out_dir = RAW_DIR / "tinvest_1m"
    out_dir.mkdir(exist_ok=True)

    with Client(TINVEST_TOKEN) as client:
        uid_map = resolve_instruments(client)
        tqdm.write(f"Найдено инструментов в T-Invest: {len(uid_map)}")

        pbar = tqdm(uid_map.items(), desc="T-Invest (архивы + хвост)", unit="тикер")
        for ticker, uid in pbar:
            pbar.set_postfix_str(ticker)
            file_path = out_dir / f"{ticker}.parquet"

            existing_df = None
            start_dt = DEFAULT_START_DATE

            if file_path.exists():
                existing_df = pl.read_parquet(file_path)
                if existing_df.height > 0:
                    max_ts = existing_df["ts_open_utc"].max()
                    if max_ts.tzinfo is None:
                        max_ts = max_ts.replace(tzinfo=timezone.utc)
                    start_dt = max(DEFAULT_START_DATE, max_ts - timedelta(minutes=10))

            if start_dt >= END_DATE - timedelta(minutes=1):
                tqdm.write(f"  [T-Invest] {ticker}: уже актуален")
                continue

            parts = []
            if existing_df is not None and existing_df.height > 0:
                parts.append(existing_df)

            tail_start = start_dt

            # Если нужно догрузить больше 7 дней, качаем годовые ZIP-архивы
            if (END_DATE - start_dt) > timedelta(days=7):
                for year in range(start_dt.year, END_DATE.year + 1):
                    year_df = download_yearly_zip(uid, year)
                    if year_df is not None and year_df.height > 0:
                        year_df = year_df.filter(pl.col("ts_open_utc") >= start_dt)
                        if year_df.height > 0:
                            parts.append(year_df)
                            last_archive_ts = year_df["ts_open_utc"].max()
                            if last_archive_ts > tail_start:
                                tail_start = last_archive_ts - timedelta(minutes=10)

            # Добираем самые свежие минуты (текущий день), которых еще нет в годовом ZIP
            tail_df = fetch_grpc_tail(client, uid, tail_start, END_DATE)
            if tail_df is not None and tail_df.height > 0:
                parts.append(tail_df)

            if not parts:
                tqdm.write(f"  [T-Invest] {ticker}: данных не найдено")
                continue

            # Приводим все куски к единой схеме перед конкатенацией
            target_schema = parts[0].schema
            aligned_parts = [p.select(list(target_schema.keys())).cast(target_schema) for p in parts]

            combined_df = (
                pl.concat(aligned_parts, how="vertical")
                .unique(subset=["ts_open_utc"], keep="last")
                .sort("ts_open_utc")
            )
            combined_df.write_parquet(file_path, compression="zstd")

            prev_rows = existing_df.height if existing_df is not None else 0
            added_rows = combined_df.height - prev_rows
            tqdm.write(f"  [T-Invest] {ticker}: +{added_rows:,} баров (всего {combined_df.height:,})")


MOEX_ISS_BASE = "https://iss.moex.com/iss"


def fetch_moex_iss_paginated(url: str, block_name: str, params: dict, desc: str) -> pl.DataFrame:
    """Выгружает все страницы из MOEX ISS JSON API по смещению start."""
    all_rows = []
    columns = None
    start = 0

    pbar = tqdm(desc=f"  [MOEX ISS] {desc}", unit=" стр.")
    while True:
        req_params = {**params, "start": start, "iss.meta": "off"}
        for attempt in range(4):
            try:
                resp = requests.get(url, params=req_params, timeout=30, verify=False,)
                resp.raise_for_status()
                payload = resp.json()
                break
            except requests.exceptions.RequestException:
                if attempt == 3:
                    pbar.close()
                    raise
                time.sleep(3 * (attempt + 1))

        block = payload.get(block_name, {})
        if columns is None:
            columns = block.get("columns", [])

        rows = block.get("data", [])
        if not rows:
            break

        all_rows.extend(rows)
        start += len(rows)
        pbar.update(1)

    pbar.close()

    if not all_rows or not columns:
        return pl.DataFrame()

    return pl.DataFrame(all_rows, schema=columns, orient="row")


def download_moexalgo_data():
    """Инкрементально выгружает бесплатные данные с MOEX ISS: спот-индекс IMOEX (1m) и архив FUTOI (5m)."""
    out_dir = RAW_DIR / "moex_iss"
    out_dir.mkdir(exist_ok=True)

    # 1. Спотовый индекс IMOEX (1-минутные свечи без задержки)
    spot_path = out_dir / "IMOEX_spot_1m.parquet"
    existing_spot = None
    spot_start = DEFAULT_START_DATE.date()

    if spot_path.exists():
        existing_spot = pl.read_parquet(spot_path)
        if existing_spot.height > 0:
            max_ts = existing_spot["ts_msk"].max()
            spot_start = max(spot_start, (max_ts - timedelta(days=1)).date())

    spot_url = f"{MOEX_ISS_BASE}/engines/stock/markets/index/securities/IMOEX/candles.json"
    spot_params = {
        "from": spot_start.strftime("%Y-%m-%d"),
        "till": END_DATE.strftime("%Y-%m-%d"),
        "interval": 1,
    }

    try:
        new_spot = fetch_moex_iss_paginated(spot_url, "candles", spot_params, "IMOEX spot 1m")
        if new_spot.height > 0:
            new_spot = (
                new_spot.with_columns(
                    pl.col("begin").str.to_datetime("%Y-%m-%d %H:%M:%S").alias("ts_msk")
                )
                .select(["ts_msk", "open", "high", "low", "close", "value", "volume"])
            )

            if existing_spot is not None and existing_spot.height > 0:
                new_spot = new_spot.cast(existing_spot.schema)
                combined_spot = pl.concat([existing_spot, new_spot], how="vertical")
            else:
                combined_spot = new_spot

            combined_spot = combined_spot.unique(subset=["ts_msk"], keep="last").sort("ts_msk")
            combined_spot.write_parquet(spot_path, compression="zstd")

            prev_rows = existing_spot.height if existing_spot is not None else 0
            tqdm.write(f"  [MOEX ISS] IMOEX spot 1m: +{combined_spot.height - prev_rows:,} баров (всего {combined_spot.height:,})")
        else:
            tqdm.write("  [MOEX ISS] IMOEX spot 1m: новых данных нет")
    except Exception as e:
        tqdm.write(f"  [MOEX ISS] Ошибка при загрузке IMOEX spot: {e}")

    # 2. FUTOI по базовому активу IMOEX (бесплатно доступны данные старше 15 дней)
    futoi_path = out_dir / "IMOEX_futoi_5m.parquet"
    existing_futoi = None
    futoi_start = DEFAULT_START_DATE.date()
    # Ограничение бесплатного контура MOEX: отступаем на 15 дней от текущей даты
    futoi_till = (END_DATE - timedelta(days=15)).date()

    if futoi_path.exists():
        existing_futoi = pl.read_parquet(futoi_path)
        if existing_futoi.height > 0:
            max_ts = existing_futoi["ts_msk"].max()
            futoi_start = max(futoi_start, (max_ts - timedelta(days=1)).date())

    if futoi_start <= futoi_till:
        futoi_url = f"{MOEX_ISS_BASE}/analyticalproducts/futoi/securities/imoex.json"
        futoi_params = {
            "from": futoi_start.strftime("%Y-%m-%d"),
            "till": futoi_till.strftime("%Y-%m-%d"),
        }

        try:
            new_futoi = fetch_moex_iss_paginated(futoi_url, "futoi", futoi_params, "IMOEX FUTOI 5m")
            if new_futoi.height > 0:
                new_futoi = new_futoi.with_columns(
                    (pl.col("tradedate") + " " + pl.col("tradetime"))
                    .str.to_datetime("%Y-%m-%d %H:%M:%S")
                    .alias("ts_msk")
                )

                if existing_futoi is not None and existing_futoi.height > 0:
                    common_cols = [c for c in existing_futoi.columns if c in new_futoi.columns]
                    new_futoi = new_futoi.select(common_cols).cast(existing_futoi.select(common_cols).schema)
                    combined_futoi = pl.concat([existing_futoi.select(common_cols), new_futoi], how="vertical")
                else:
                    combined_futoi = new_futoi

                combined_futoi = combined_futoi.unique(subset=["ts_msk", "clgroup"], keep="last").sort(["ts_msk", "clgroup"])
                combined_futoi.write_parquet(futoi_path, compression="zstd")

                prev_rows = existing_futoi.height if existing_futoi is not None else 0
                tqdm.write(f"  [MOEX ISS] IMOEX FUTOI: +{combined_futoi.height - prev_rows:,} строк (всего {combined_futoi.height:,})")
            else:
                tqdm.write("  [MOEX ISS] IMOEX FUTOI: новых данных нет")
        except Exception as e:
            tqdm.write(f"  [MOEX ISS] Ошибка при загрузке FUTOI: {e}")
    else:
        tqdm.write("  [MOEX ISS] IMOEX FUTOI: актуально до границы 15-дневного лага")


if __name__ == "__main__":
    # download_tinvest_data()
    download_moexalgo_data()
    tqdm.write("Выгрузка завершена.")