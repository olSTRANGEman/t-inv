import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import polars as pl
from dotenv import load_dotenv
from tqdm import tqdm

# Поддержка актуального SDK t-tech-investments и старого неймспейса tinkoff.invest
try:
    from t_tech.invest import CandleInterval, Client, InstrumentStatus
    from t_tech.invest.exceptions import RequestError
except ImportError:
    from tinkoff.invest import CandleInterval, Client, InstrumentStatus
    from tinkoff.invest.exceptions import RequestError

from moexalgo import Ticker, session

load_dotenv()

TINVEST_TOKEN = os.getenv("TINVEST_TOKEN")
MOEX_API_KEY = os.getenv("MOEX_API_KEY")
START_DATE = datetime.fromisoformat(os.getenv("START_DATE", "2022-06-01")).replace(tzinfo=timezone.utc)
END_DATE = datetime.now(timezone.utc)

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Инструменты для выгрузки через T-Invest API
FUTURES_TICKERS = ["IMOEXF", "CNYRUBF", "USDRUBF", "GLDRUBF"]
SHARES_TICKERS = ["SBER", "LKOH", "GAZP", "ROSN", "NVTK", "TATN", "GMKN", "PLZL", "YDEX", "T"]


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


def fetch_1m_candles_with_retry(client: Client, ticker: str, uid: str, start: datetime, end: datetime) -> pl.DataFrame:
    """Выкачивает 1m свечи с автоматической обработкой rate-limit."""
    rows = []
    current_from = start

    while True:
        try:
            candles = client.get_all_candles(
                instrument_id=uid,
                from_=current_from,
                to=end,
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
            # При превышении лимита запросов (RESOURCE_EXHAUSTED) ждем и продолжаем с последней свечи
            if "RESOURCE_EXHAUSTED" in str(e) or getattr(e, "code", None) == 8:
                time.sleep(15)
                continue
            raise

    if not rows:
        return pl.DataFrame()

    df = pl.DataFrame(rows).unique(subset=["ts_open_utc"]).sort("ts_open_utc")
    return df


def download_tinvest_data():
    if not TINVEST_TOKEN:
        raise ValueError("Не задан TINVEST_TOKEN в файле .env")

    out_dir = RAW_DIR / "tinvest_1m"
    out_dir.mkdir(exist_ok=True)

    with Client(TINVEST_TOKEN) as client:
        uid_map = resolve_instruments(client)
        print(f"Найдено инструментов в T-Invest: {list(uid_map.keys())}")

        for ticker, uid in tqdm(uid_map.items(), desc="Выгрузка 1m свечей"):
            file_path = out_dir / f"{ticker}.parquet"
            df = fetch_1m_candles_with_retry(client, ticker, uid, START_DATE, END_DATE)
            if df.height > 0:
                df.write_parquet(file_path, compression="zstd")
                print(f"  {ticker}: сохранено {df.height:,} баров")
            else:
                print(f"  {ticker}: данных не найдено")


def download_moexalgo_data():
    """Выгружает SuperCandles (tradestats, orderstats, obstats) и FUTOI по IMOEXF."""
    if MOEX_API_KEY:
        session.authorize(api_key=MOEX_API_KEY)

    out_dir = RAW_DIR / "moexalgo_5m"
    out_dir.mkdir(exist_ok=True)

    imoexf = Ticker("IMOEXF")
    start_str = START_DATE.strftime("%Y-%m-%d")
    end_str = END_DATE.strftime("%Y-%m-%d")

    endpoints = {
        "tradestats": lambda: imoexf.tradestats(start=start_str, end=end_str),
        "orderstats": lambda: imoexf.orderstats(start=start_str, end=end_str),
        "obstats": lambda: imoexf.obstats(start=start_str, end=end_str),
        "futoi": lambda: imoexf.futoi(start=start_str, end=end_str),
    }

    for name, fetch_fn in endpoints.items():
        print(f"Выгрузка MOEX AlgoPack: {name}...")
        try:
            raw_obj = fetch_fn()
            pdf = raw_obj if isinstance(raw_obj, pd.DataFrame) else pd.DataFrame(raw_obj)
            if pdf.empty:
                print(f"  {name}: пустой ответ (проверьте доступность подписки AlgoPack)")
                continue

            # Приводим колонку времени к стандарту
            if "ts" in pdf.columns:
                pdf["ts"] = pd.to_datetime(pdf["ts"])

            pl_df = pl.from_pandas(pdf)
            pl_df.write_parquet(out_dir / f"IMOEXF_{name}.parquet", compression="zstd")
            print(f"  {name}: сохранено {pl_df.height:,} строк")
        except Exception as e:
            print(f"  Ошибка при загрузке {name}: {e}")


if __name__ == "__main__":
    download_tinvest_data()
    download_moexalgo_data()