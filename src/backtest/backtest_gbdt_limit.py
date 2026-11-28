import argparse
import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl

from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
from nautilus_trader.backtest.models import FillModel, MakerTakerFeeModel
from nautilus_trader.config import LoggingConfig, StrategyConfig
from nautilus_trader.core.data import Data
from nautilus_trader.model.currencies import RUB
from nautilus_trader.model.data import Bar, BarSpecification, BarType, CustomData, DataType
from nautilus_trader.model.enums import (
    AccountType,
    AggregationSource,
    AssetClass,
    BarAggregation,
    OmsType,
    OrderSide,
    PriceType,
    TimeInForce,
)
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import ClientId, InstrumentId, Symbol, Venue
from nautilus_trader.model.instruments import FuturesContract
from nautilus_trader.model.objects import Money, Price, Quantity
from nautilus_trader.trading.strategy import Strategy

RAW_DATASET_FILE = Path("data/processed/dataset_imoexf_1m.parquet")
RAW_5M_FILE = Path("data/processed/dataset_imoexf_5m.parquet")
ARTIFACTS_DIR = Path("models/gbdt_ensemble")
ARTIFACTS_DIR_5M = Path("models/gbdt_ensemble_5m")

HORIZON_MINS = 60
ROUNDTRIP_COST = 0.0004
ONE_SIDE_FEE = Decimal("0.0002")

SIDE_CFG = {
    "long": {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000214},
    "short": {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000283},
}

MOEX = Venue("MOEX")
IMOEXF_ID = InstrumentId(Symbol("IMOEXF"), MOEX)
BAR_SPEC = BarSpecification(1, BarAggregation.MINUTE, PriceType.LAST)
IMOEXF_BAR_TYPE = BarType(IMOEXF_ID, BAR_SPEC, AggregationSource.EXTERNAL)


class ModelSignal(Data):
    """1m bar-close signal carrying EV estimates, volatility, close price, and entry gate."""

    def __init__(
        self,
        instrument_id: InstrumentId,
        ev_long_bps: float,
        ev_short_bps: float,
        sigma_1m: float,
        close_px: float,
        day_id: int,
        mins_of_day_msk: int,
        can_enter: bool,
        ts_event: int,
        ts_init: int,
    ):
        self.instrument_id = instrument_id
        self.ev_long_bps = ev_long_bps
        self.ev_short_bps = ev_short_bps
        self.sigma_1m = sigma_1m
        self.close_px = close_px
        self.day_id = day_id
        self.mins_of_day_msk = mins_of_day_msk
        self.can_enter = can_enter
        self._ts_event = ts_event
        self._ts_init = ts_init

    @property
    def ts_event(self) -> int:
        return self._ts_event

    @property
    def ts_init(self) -> int:
        return self._ts_init


SIGNAL_DATA_TYPE = DataType(ModelSignal)
SIGNAL_CLIENT_ID = ClientId("MODEL_SIGNALS")


class ImoexfLimitEvConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ev_threshold_bps: float = 1.5
    ev_threshold_short_bps: float = 1.5
    horizon_mins: int = 60
    horizon_bars: int = 60
    entry_timeout_mins: int = 5
    pullback_long: float = 0.15
    pullback_short: float = 0.25
    tp_long: float = 1.25
    sl_long: float = 1.0
    min_sigma_long: float = 0.000214
    tp_short: float = 1.25
    sl_short: float = 1.0
    min_sigma_short: float = 0.000283
    min_sigma_filter: float = 0.0
    max_sigma_filter: float = 0.0
    max_entry_mins_msk: int = 0
    cooldown_bars: int = 0
    daily_max_loss_bps: float = 0.0
    breakeven_r: float = 0.0
    trail_r: float = 0.0
    roundtrip_cost: float = 0.0004
    tp_cost_offset: bool = True
    trade_qty: int = 1


class ImoexfLimitEvStrategy(Strategy):
    """Passive pullback limit-entry strategy with bar-based timeouts and 0.50 tick snapping."""

    def __init__(self, config: ImoexfLimitEvConfig):
        super().__init__(config)
        self.instrument = None
        self.current_day_id: int | None = None

        self.entry_order_id = None
        self.tp_order_id = None
        self.sl_order_id = None
        self.pending_vol: float = 0.0
        self.pending_is_long: bool = True

        self.entry_bars_left: int = 0
        self.pos_bars_left: int = 0
        self.pos_deadline_ns: int = 0
        self.cooldown_left: int = 0
        self.day_start_equity: float | None = None
        self.entry_fill_px: float = 0.0
        self.current_sl_px: float = 0.0
        self.moved_to_be: bool = False

        self.signals_submitted: int = 0
        self.entries_filled: int = 0

    def _snap_price(self, raw_px: float) -> Price:
        snapped = round(raw_px * 2.0) / 2.0
        return self.instrument.make_price(snapped)

    def on_start(self):
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument {self.config.instrument_id} not found in cache")
            self.stop()
            return
        self.subscribe_bars(self.config.bar_type)
        self.subscribe_data(SIGNAL_DATA_TYPE, client_id=SIGNAL_CLIENT_ID)

    def on_bar(self, bar: Bar):
        if self.cooldown_left > 0:
            self.cooldown_left -= 1

        if self.entry_order_id is not None:
            self.entry_bars_left -= 1
            if self.entry_bars_left <= 0:
                self.cancel_all_orders(self.config.instrument_id)
                self.entry_order_id = None

        if not self.portfolio.is_flat(self.config.instrument_id) and self.pos_bars_left > 0:
            self._maybe_update_stop(bar)
            self.pos_bars_left -= 1
            if self.pos_bars_left <= 0 or (self.pos_deadline_ns > 0 and bar.ts_event >= self.pos_deadline_ns):
                self._flatten_and_cleanup()

    def _maybe_update_stop(self, bar: Bar):
        if self.sl_order_id is None or self.entry_fill_px <= 0.0:
            return
        sl_order = self.cache.order(self.sl_order_id)
        if sl_order is None or sl_order.is_closed:
            return

        vol = self.pending_vol
        hi, lo, cl = float(bar.high), float(bar.low), float(bar.close)
        tp_mult = self.config.tp_long if self.pending_is_long else self.config.tp_short
        sl_mult = self.config.sl_long if self.pending_is_long else self.config.sl_short
        new_sl: float | None = None

        if self.config.breakeven_r > 0.0 and not self.moved_to_be:
            if self.pending_is_long and hi >= self.entry_fill_px * (1.0 + self.config.breakeven_r * tp_mult * vol):
                be_px = round(self.entry_fill_px * (1.0 + self.config.roundtrip_cost) * 2.0) / 2.0
                if be_px > self.current_sl_px:
                    new_sl = be_px
                    self.moved_to_be = True
            elif (not self.pending_is_long) and lo <= self.entry_fill_px * (1.0 - self.config.breakeven_r * tp_mult * vol):
                be_px = round(self.entry_fill_px * (1.0 - self.config.roundtrip_cost) * 2.0) / 2.0
                if be_px < self.current_sl_px:
                    new_sl = be_px
                    self.moved_to_be = True

        if self.config.trail_r > 0.0 and (self.moved_to_be or self.config.breakeven_r <= 0.0):
            if self.pending_is_long:
                cand = round(cl * (1.0 - self.config.trail_r * sl_mult * vol) * 2.0) / 2.0
                if cand >= (new_sl or self.current_sl_px) + 0.50:
                    new_sl = cand
            else:
                cand = round(cl * (1.0 + self.config.trail_r * sl_mult * vol) * 2.0) / 2.0
                if cand <= (new_sl or self.current_sl_px) - 0.50:
                    new_sl = cand

        if new_sl is not None:
            self.current_sl_px = new_sl
            self.modify_order(sl_order, trigger_price=self.instrument.make_price(new_sl))

    def on_data(self, data: Data):
        payload = data.data if isinstance(data, CustomData) else data
        if not isinstance(payload, ModelSignal):
            return

        if self.current_day_id is not None and payload.day_id != self.current_day_id:
            self.cooldown_left = 0
            if not self.portfolio.is_flat(self.config.instrument_id) or self.cache.orders_open(
                instrument_id=self.config.instrument_id
            ):
                self._flatten_and_cleanup()
            acct = self.cache.account_for_venue(MOEX)
            self.day_start_equity = float(acct.balance_total(RUB)) if acct is not None else None
        elif self.day_start_equity is None:
            acct = self.cache.account_for_venue(MOEX)
            self.day_start_equity = float(acct.balance_total(RUB)) if acct is not None else None
        self.current_day_id = payload.day_id

        if payload.mins_of_day_msk >= 1125 and (
            not self.portfolio.is_flat(self.config.instrument_id)
            or self.cache.orders_open(instrument_id=self.config.instrument_id)
        ):
            self._flatten_and_cleanup()
            return

        if not payload.can_enter or self.cooldown_left > 0:
            return
        if self.config.daily_max_loss_bps > 0.0 and self.day_start_equity is not None:
            acct = self.cache.account_for_venue(MOEX)
            if acct is not None:
                day_pnl_bps = ((float(acct.balance_total(RUB)) - self.day_start_equity) / max(payload.close_px, 1.0)) * 10000.0
                if day_pnl_bps <= -self.config.daily_max_loss_bps:
                    return
        if self.config.max_entry_mins_msk > 0 and payload.mins_of_day_msk > self.config.max_entry_mins_msk:
            return
        if not self.portfolio.is_flat(self.config.instrument_id):
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id):
            return

        if self.config.min_sigma_filter > 0.0 and (
            np.isnan(payload.sigma_1m) or payload.sigma_1m < self.config.min_sigma_filter
        ):
            return
        if self.config.max_sigma_filter > 0.0 and (
            np.isnan(payload.sigma_1m) or payload.sigma_1m > self.config.max_sigma_filter
        ):
            return

        ok_l = (not np.isnan(payload.ev_long_bps)) and (payload.ev_long_bps >= self.config.ev_threshold_bps)
        ok_s = (not np.isnan(payload.ev_short_bps)) and (payload.ev_short_bps >= self.config.ev_threshold_short_bps)
        if not ok_l and not ok_s:
            return

        is_long = (payload.ev_long_bps >= payload.ev_short_bps) if (ok_l and ok_s) else ok_l
        min_sig = self.config.min_sigma_long if is_long else self.config.min_sigma_short
        sig_val = min_sig if np.isnan(payload.sigma_1m) else max(payload.sigma_1m, min_sig)
        vol = sig_val * np.sqrt(float(self.config.horizon_bars))

        self._send_limit_entry(is_long, payload.close_px, vol)

    def _send_limit_entry(self, is_long: bool, close_px: float, vol: float):
        self.pending_vol = vol
        self.pending_is_long = is_long

        if is_long:
            limit_raw = close_px * (1.0 - self.config.pullback_long * vol)
            side = OrderSide.BUY
        else:
            limit_raw = close_px * (1.0 + self.config.pullback_short * vol)
            side = OrderSide.SELL

        limit_px = self._snap_price(limit_raw)
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=Quantity.from_int(self.config.trade_qty),
            price=limit_px,
            time_in_force=TimeInForce.GTC,
        )
        self.entry_order_id = order.client_order_id
        self.entry_bars_left = self.config.entry_timeout_mins
        self.signals_submitted += 1
        self.submit_order(order)

    def on_order_filled(self, event: OrderFilled):
        if event.client_order_id == self.entry_order_id:
            self.entry_order_id = None
            self.entry_bars_left = 0
            self.entries_filled += 1

            fill_px = float(event.last_px)
            vol = self.pending_vol
            cost = self.config.roundtrip_cost if self.config.tp_cost_offset else 0.0

            if self.pending_is_long:
                tp_raw = fill_px * (1.0 + self.config.tp_long * vol + cost)
                sl_raw = fill_px * (1.0 - self.config.sl_long * vol)
                exit_side = OrderSide.SELL
            else:
                tp_raw = fill_px * (1.0 - self.config.tp_short * vol - cost)
                sl_raw = fill_px * (1.0 + self.config.sl_short * vol)
                exit_side = OrderSide.BUY

            tp_price = self._snap_price(tp_raw)
            sl_price = self._snap_price(sl_raw)
            qty = Quantity.from_int(self.config.trade_qty)

            tp_order = self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=qty,
                price=tp_price,
                time_in_force=TimeInForce.GTC,
                reduce_only=True,
            )
            sl_order = self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=qty,
                trigger_price=sl_price,
                time_in_force=TimeInForce.GTC,
                reduce_only=True,
            )
            self.tp_order_id = tp_order.client_order_id
            self.sl_order_id = sl_order.client_order_id
            self.entry_fill_px = fill_px
            self.current_sl_px = float(sl_price)
            self.moved_to_be = False
            self.pos_bars_left = self.config.horizon_mins
            self.pos_deadline_ns = event.ts_event + (self.config.horizon_mins + 5) * 60_000_000_000
            self.submit_order(tp_order)
            self.submit_order(sl_order)

        elif event.client_order_id in (self.tp_order_id, self.sl_order_id):
            if event.client_order_id == self.sl_order_id and self.config.cooldown_bars > 0:
                self.cooldown_left = self.config.cooldown_bars
            self.pos_bars_left = 0
            self.pos_deadline_ns = 0
            self.cancel_all_orders(self.config.instrument_id)
            self.tp_order_id = None
            self.sl_order_id = None

    def _flatten_and_cleanup(self):
        self.entry_bars_left = 0
        self.pos_bars_left = 0
        self.pos_deadline_ns = 0
        self.cancel_all_orders(self.config.instrument_id)
        if not self.portfolio.is_flat(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id)
        self.entry_order_id = None
        self.tp_order_id = None
        self.sl_order_id = None

    def on_stop(self):
        self._flatten_and_cleanup()


def create_imoexf_instrument() -> FuturesContract:
    return FuturesContract(
        instrument_id=IMOEXF_ID,
        raw_symbol=Symbol("IMOEXF"),
        asset_class=AssetClass.INDEX,
        currency=RUB,
        price_precision=2,
        price_increment=Price.from_str("0.50"),
        multiplier=Quantity.from_int(1),
        lot_size=Quantity.from_int(1),
        underlying="IMOEX",
        activation_ns=0,
        expiration_ns=int(datetime(2030, 1, 1, tzinfo=timezone.utc).timestamp() * 1e9),
        ts_event=0,
        ts_init=0,
        maker_fee=ONE_SIDE_FEE,
        taker_fee=ONE_SIDE_FEE,
    )


def _load_side_preds(artifacts_dir: Path, split_mode: str, side: str, ev_col: str) -> pl.DataFrame | None:
    path = artifacts_dir / f"gbdt_{split_mode}_{side}.parquet"
    if not path.exists():
        return None
    return (
        pl.read_parquet(path)
        .select(["ts_utc_sec", pl.col(ev_col).alias(f"ev_{side}")])
        .unique(subset=["ts_utc_sec"], keep="last")
    )


def _join_side_preds(df: pl.DataFrame, loaded: dict[str, pl.DataFrame]) -> pl.DataFrame:
    for s in ("long", "short"):
        if s in loaded:
            df = df.join(loaded[s], on="ts_utc_sec", how="left")
        else:
            df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias(f"ev_{s}"))
    return df.sort("ts_utc_sec")


def prepare_market_and_signals(
    split_mode: str,
    side_mode: str,
    use_calibrated: bool,
    freq: str = "1m",
    artifacts_dir: Path = ARTIFACTS_DIR,
    horizon_mins: int = HORIZON_MINS,
) -> tuple[list[Bar], list[CustomData], list[str]]:
    ev_col = "ev_cal_bps" if use_calibrated else "ev_raw_bps"
    want_sides = ["long", "short"] if side_mode == "both" else [side_mode]
    loaded: dict[str, pl.DataFrame] = {}
    for s in want_sides:
        pred_df = _load_side_preds(artifacts_dir, split_mode, s, ev_col)
        if pred_df is not None:
            loaded[s] = pred_df
        elif side_mode != "both":
            raise FileNotFoundError(f"Prediction file not found: {artifacts_dir / f'gbdt_{split_mode}_{s}.parquet'}")

    if not loaded:
        raise FileNotFoundError(f"No prediction files found in {artifacts_dir} for split={split_mode}")

    min_pred_ts = min(int(df["ts_utc_sec"].min()) for df in loaded.values())
    max_pred_ts = max(int(df["ts_utc_sec"].max()) for df in loaded.values())

    eps = 1e-9
    raw_df = (
        pl.read_parquet(RAW_DATASET_FILE)
        .filter(
            pl.col("imoexf_open").is_not_null()
            & pl.col("imoexf_high").is_not_null()
            & pl.col("imoexf_low").is_not_null()
            & pl.col("imoexf_close").is_not_null()
        )
        .sort("ts_utc")
        .with_columns([
            pl.col("ts_msk").dt.date().alias("trade_date"),
            (pl.col("ts_msk").dt.hour().cast(pl.Int32) * 60 + pl.col("ts_msk").dt.minute().cast(pl.Int32)).alias(
                "mins_of_day_msk"
            ),
            pl.col("ts_utc").dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").alias("ts_utc_sec"),
        ])
        .unique(subset=["ts_utc_sec"], keep="last")
        .sort("ts_utc_sec")
    )

    if freq == "1m":
        gk_var = 0.5 * ((pl.col("imoexf_high") / (pl.col("imoexf_low") + eps)).log() ** 2) - (
            2.0 * np.log(2.0) - 1.0
        ) * ((pl.col("imoexf_close") / (pl.col("imoexf_open") + eps)).log() ** 2)

        raw_df = raw_df.with_columns([
            gk_var.alias("_gk_var"),
            (pl.col("imoexf_close") / (pl.col("imoexf_close").shift(1).over("trade_date") + eps)).log().alias("_ret_1"),
            pl.int_range(0, pl.len()).over("trade_date").alias("_b_idx"),
            pl.col("trade_date").rank("dense").cast(pl.Int32).alias("day_id"),
        ]).with_columns([
            pl.when(pl.col("_b_idx") >= 59)
            .then(pl.col("_gk_var").rolling_mean(60).over("trade_date").clip(lower_bound=0.0).sqrt())
            .otherwise(None)
            .alias("vol_gk_60"),
            pl.when(pl.col("_b_idx") >= 59)
            .then(pl.col("_ret_1").rolling_std(60).over("trade_date"))
            .otherwise(None)
            .alias("vol_rv_60"),
        ]).with_columns(
            (0.7 * pl.col("vol_rv_60") + 0.3 * pl.col("vol_gk_60")).alias("vol_blend_60")
        )

    bar_df = raw_df.filter(
        (pl.col("ts_utc_sec") >= min_pred_ts - 300)
        & (pl.col("ts_utc_sec") <= max_pred_ts + horizon_mins * 60 + 1800)
    )

    b_ts_sec = bar_df["ts_utc_sec"].to_numpy()
    op = bar_df["imoexf_open"].to_numpy()
    hi = bar_df["imoexf_high"].to_numpy()
    lo = bar_df["imoexf_low"].to_numpy()
    cl = bar_df["imoexf_close"].to_numpy()
    vol_arr = bar_df["imoexf_volume"].fill_null(1).to_numpy()

    bars: list[Bar] = []
    for i in range(len(bar_df)):
        o_val, c_val = float(op[i]), float(cl[i])
        h_val = max(float(hi[i]), o_val, c_val)
        l_val = min(float(lo[i]), o_val, c_val)
        ts_close_ns = int(b_ts_sec[i]) * 1_000_000_000
        bars.append(
            Bar(
                bar_type=IMOEXF_BAR_TYPE,
                open=Price(o_val, 2),
                high=Price(h_val, 2),
                low=Price(l_val, 2),
                close=Price(c_val, 2),
                volume=Quantity.from_int(max(1, int(vol_arr[i]))),
                ts_event=ts_close_ns,
                ts_init=ts_close_ns,
            )
        )

    signals: list[CustomData] = []
    if freq == "1m":
        sig_df = _join_side_preds(
            bar_df.filter((pl.col("ts_utc_sec") >= min_pred_ts) & (pl.col("ts_utc_sec") <= max_pred_ts)),
            loaded,
        )
        ts_sec = sig_df["ts_utc_sec"].to_numpy()
        sig_cl = sig_df["imoexf_close"].to_numpy()
        day_arr = sig_df["day_id"].to_numpy()
        mins_arr = sig_df["mins_of_day_msk"].to_numpy()
        sigma = sig_df["vol_blend_60"].to_numpy().astype(np.float64)
        ev_l = sig_df["ev_long"].fill_null(np.nan).to_numpy().astype(np.float64)
        ev_s = sig_df["ev_short"].fill_null(np.nan).to_numpy().astype(np.float64)
        n = len(sig_df)
        for i in range(n):
            can_enter = (i + 1 < n) and (day_arr[i + 1] == day_arr[i]) and ((ts_sec[i + 1] - ts_sec[i]) <= 300)
            ts_close_ns = int(ts_sec[i]) * 1_000_000_000 + 1
            sig = ModelSignal(
                instrument_id=IMOEXF_ID,
                ev_long_bps=float(ev_l[i]),
                ev_short_bps=float(ev_s[i]),
                sigma_1m=float(sigma[i]),
                close_px=float(sig_cl[i]),
                day_id=int(day_arr[i]),
                mins_of_day_msk=int(mins_arr[i]),
                can_enter=bool(can_enter),
                ts_event=ts_close_ns,
                ts_init=ts_close_ns,
            )
            signals.append(CustomData(SIGNAL_DATA_TYPE, sig))
    else:
        sig_5m_raw = (
            pl.read_parquet(RAW_5M_FILE)
            .with_columns(
                pl.col("ts_utc").dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").alias("ts_utc_sec")
            )
            .select([
                "ts_utc_sec",
                "imoexf_close",
                "imoexf_vol_blend_24",
                "day_id",
                "mins_of_day_msk",
                "is_main_session",
                "is_session_boundary",
                "n_1m_bars",
            ])
            .filter((pl.col("ts_utc_sec") >= min_pred_ts) & (pl.col("ts_utc_sec") <= max_pred_ts))
            .unique(subset=["ts_utc_sec"], keep="last")
        )
        sig_df = _join_side_preds(sig_5m_raw, loaded)
        ts_sec = sig_df["ts_utc_sec"].to_numpy()
        sig_cl = sig_df["imoexf_close"].to_numpy()
        day_arr = sig_df["day_id"].to_numpy()
        mins_arr = sig_df["mins_of_day_msk"].to_numpy()
        main_arr = sig_df["is_main_session"].to_numpy()
        bound_arr = sig_df["is_session_boundary"].to_numpy()
        n1m_arr = sig_df["n_1m_bars"].to_numpy()
        sigma = sig_df["imoexf_vol_blend_24"].to_numpy().astype(np.float64)
        ev_l = sig_df["ev_long"].fill_null(np.nan).to_numpy().astype(np.float64)
        ev_s = sig_df["ev_short"].fill_null(np.nan).to_numpy().astype(np.float64)
        n = len(sig_df)
        for i in range(n):
            can_enter = (
                (i + 1 < n)
                and (day_arr[i + 1] == day_arr[i])
                and ((ts_sec[i + 1] - ts_sec[i]) <= 600)
                and bool(main_arr[i])
                and (not bool(bound_arr[i]))
                and (int(n1m_arr[i]) == 5)
            )
            ts_sig_ns = int(ts_sec[i]) * 1_000_000_000 + 1
            sig = ModelSignal(
                instrument_id=IMOEXF_ID,
                ev_long_bps=float(ev_l[i]),
                ev_short_bps=float(ev_s[i]),
                sigma_1m=float(sigma[i]),
                close_px=float(sig_cl[i]),
                day_id=int(day_arr[i]),
                mins_of_day_msk=int(mins_arr[i]),
                can_enter=bool(can_enter),
                ts_event=ts_sig_ns,
                ts_init=ts_sig_ns,
            )
            signals.append(CustomData(SIGNAL_DATA_TYPE, sig))

    return bars, signals, list(loaded.keys())


def run_backtest(args: argparse.Namespace):
    freq = args.freq
    if freq == "5m":
        artifacts_dir = ARTIFACTS_DIR_5M
        horizon_mins = 180
        horizon_bars = 36
        default_tp = 1.5
        default_entry_timeout = 10
        min_sigma_long = 0.000560
        min_sigma_short = 0.000735
    else:
        artifacts_dir = ARTIFACTS_DIR
        horizon_mins = HORIZON_MINS
        horizon_bars = HORIZON_MINS
        default_tp = SIDE_CFG["long"]["tp"]
        default_entry_timeout = 5
        min_sigma_long = SIDE_CFG["long"]["min_sigma"]
        min_sigma_short = SIDE_CFG["short"]["min_sigma"]

    tp_mult = args.tp_mult if args.tp_mult is not None else default_tp
    entry_timeout_mins = args.entry_timeout_mins if args.entry_timeout_mins is not None else default_entry_timeout

    engine = BacktestEngine(
        config=BacktestEngineConfig(trader_id="BACKTESTER-IMOEXF-LIMIT", logging=LoggingConfig(log_level="ERROR"))
    )
    engine.add_venue(
        venue=MOEX,
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        base_currency=RUB,
        starting_balances=[Money(10_000, RUB)],
        fill_model=FillModel(prob_fill_on_limit=1.0, prob_slippage=args.slippage_prob, random_seed=42),
        fee_model=MakerTakerFeeModel(),
        bar_execution=True,
    )
    engine.add_instrument(create_imoexf_instrument())

    bars, signals, active_sides = prepare_market_and_signals(
        args.split,
        args.side,
        args.use_calibrated,
        freq=freq,
        artifacts_dir=artifacts_dir,
        horizon_mins=horizon_mins,
    )
    engine.add_data(bars)
    engine.add_data(signals, client_id=SIGNAL_CLIENT_ID)

    min_sigma_filter = args.min_sigma_filter
    max_sigma_filter = args.max_sigma_filter
    meta_path = artifacts_dir / "ensemble_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if args.use_lowvol_filter and min_sigma_filter <= 0.0:
            q25_vals = [meta[s]["low_vol_q25"] for s in active_sides if s in meta and "low_vol_q25" in meta[s]]
            if q25_vals:
                min_sigma_filter = float(min(q25_vals))
        if args.use_highvol_filter and max_sigma_filter <= 0.0:
            q95_vals = [meta[s]["high_vol_q95"] for s in active_sides if s in meta and "high_vol_q95" in meta[s]]
            if q95_vals:
                max_sigma_filter = float(max(q95_vals))

    ev_thr_short = args.ev_threshold_short if args.ev_threshold_short is not None else args.ev_threshold
    strategy = ImoexfLimitEvStrategy(
        config=ImoexfLimitEvConfig(
            instrument_id=IMOEXF_ID,
            bar_type=IMOEXF_BAR_TYPE,
            ev_threshold_bps=args.ev_threshold,
            ev_threshold_short_bps=ev_thr_short,
            horizon_mins=horizon_mins,
            horizon_bars=horizon_bars,
            entry_timeout_mins=entry_timeout_mins,
            pullback_long=args.pullback_long,
            pullback_short=args.pullback_short,
            tp_long=tp_mult,
            sl_long=SIDE_CFG["long"]["sl"],
            min_sigma_long=min_sigma_long,
            tp_short=tp_mult,
            sl_short=SIDE_CFG["short"]["sl"],
            min_sigma_short=min_sigma_short,
            min_sigma_filter=min_sigma_filter,
            max_sigma_filter=max_sigma_filter,
            max_entry_mins_msk=args.max_entry_mins_msk,
            cooldown_bars=args.cooldown_bars,
            daily_max_loss_bps=args.daily_max_loss_bps,
            breakeven_r=args.breakeven_r,
            trail_r=args.trail_r,
            roundtrip_cost=ROUNDTRIP_COST,
            tp_cost_offset=not args.no_tp_cost_offset,
            trade_qty=1,
        )
    )
    engine.add_strategy(strategy)
    engine.run()

    positions_df = engine.trader.generate_positions_report()
    if len(positions_df) > 0 and "ts_closed" in positions_df.columns:
        positions_df = positions_df[positions_df["ts_closed"].notna()].copy()
    fill_rate = (strategy.entries_filled / strategy.signals_submitted * 100.0) if strategy.signals_submitted > 0 else 0.0
    ev_kind = "cal" if args.use_calibrated else "raw"

    print(
        f"\n=== NAUTILUS LIMIT BACKTEST ({freq}, {args.split.upper()}, sides={','.join(active_sides)}, "
        f"ev_{ev_kind}>={args.ev_threshold:+.1f} bps, pb_L={args.pullback_long}, pb_S={args.pullback_short}) ==="
    )
    print(
        f"Signals: {strategy.signals_submitted} | Filled: {strategy.entries_filled} | "
        f"FillRate: {fill_rate:.1f}% | Closed positions: {len(positions_df)}"
    )

    if len(positions_df) > 0:
        entry_px = positions_df["avg_px_open"].astype(float)
        is_long_pos = positions_df["entry"].astype(str) == "BUY"
        realized_rub = positions_df["realized_pnl"].astype(str).str.replace(" RUB", "", regex=False).astype(float)
        net_bps = (realized_rub / entry_px) * 10000.0
        cum_r = np.cumsum(realized_rub / entry_px)
        peak = np.maximum.accumulate(np.insert(cum_r, 0, 0.0))[1:]
        max_dd = float(np.min(cum_r - peak)) * 100.0

        for mask, label in [
            (np.ones(len(net_bps), dtype=bool), "ALL"),
            (is_long_pos.to_numpy(), "LONG"),
            ((~is_long_pos).to_numpy(), "SHORT"),
        ]:
            r = net_bps[mask]
            if len(r) == 0:
                print(f"  {label:<6s} -> Trades:   0")
                continue
            w, l = float(r[r > 0].sum()), float(-r[r < 0].sum())
            pf = float(w / l) if l > 0 else float("inf")
            wr = float((r > 0).mean() * 100.0)
            print(
                f"  {label:<6s} -> Trades: {len(r):3d} | WinRate: {wr:5.1f}% | "
                f"Avg: {r.mean():+6.2f} bps | Total: {r.sum()/100:+6.2f}% | PF: {pf:4.2f}"
            )
        print(f"  MaxDD: {max_dd:+.2f}%")

        if "ts_opened" in positions_df.columns and "ts_closed" in positions_df.columns:
            t_op = pd.to_datetime(positions_df["ts_opened"])
            t_cl = pd.to_datetime(positions_df["ts_closed"])
            dur = (t_cl - t_op).dt.total_seconds() / 60.0
            print(f"  Duration (min): mean={dur.mean():.1f} | median={dur.median():.1f}")

            if args.monthly:
                months = t_op.dt.tz_localize(None).dt.to_period("M").astype(str)
                print("\n  Monthly breakdown:")
                for m_str in sorted(months.unique()):
                    m_r = net_bps[(months == m_str).to_numpy()]
                    mw, ml = float(m_r[m_r > 0].sum()), float(-m_r[m_r < 0].sum())
                    mpf = float(mw / ml) if ml > 0 else float("inf")
                    mwr = float((m_r > 0).mean() * 100.0)
                    print(f"    {m_str} | Trades: {len(m_r):3d} | WR: {mwr:5.1f}% | Avg: {m_r.mean():+6.2f} bps | Total: {m_r.sum()/100:+5.2f}% | PF: {mpf:4.2f}")

            if args.save_report:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                rep_dir = Path("reports")
                rep_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({
                    "ts_opened": t_op.values, "ts_closed": t_cl.values,
                    "side": np.where(is_long_pos.to_numpy(), "LONG", "SHORT"),
                    "entry_px": entry_px.values, "net_bps": net_bps.values,
                }).to_csv(rep_dir / f"trades_{args.freq}_{args.split}_{args.side}.csv", index=False)

                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
                ax1.plot(t_cl.values, cum_r * 100.0, linewidth=1.8, color="#1f77b4")
                ax1.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
                ax1.set_title(f"IMOEXF Limit Backtest ({args.freq}, {args.split.upper()}, {args.side.upper()}, PF={float(net_bps[net_bps>0].sum()/max(-net_bps[net_bps<0].sum(),1e-9)):.2f})")
                ax1.set_ylabel("Cum Return (%)")
                ax1.grid(alpha=0.3)
                dd_pct = (cum_r - peak) * 100.0
                ax2.fill_between(t_cl.values, dd_pct, 0.0, color="#d62728", alpha=0.35)
                ax2.set_ylabel("Drawdown (%)")
                ax2.grid(alpha=0.3)
                fig.tight_layout()
                fig.savefig(rep_dir / f"backtest_{args.freq}_{args.split}_{args.side}.png", dpi=140)
                plt.close(fig)
                print(f"\n  Saved report -> reports/backtest_{args.freq}_{args.split}_{args.side}.png & trades_{args.freq}_{args.split}_{args.side}.csv")

    engine.dispose()


def main():
    p = argparse.ArgumentParser(description="NautilusTrader passive limit pullback backtest for IMOEXF GBDT ensemble")
    p.add_argument("--freq", choices=["1m", "5m"], default="1m")
    p.add_argument("--split", choices=["oof", "holdout"], default="holdout")
    p.add_argument("--side", choices=["long", "short", "both"], default="both")
    p.add_argument("--ev-threshold", type=float, default=1.5)
    p.add_argument("--ev-threshold-short", type=float, default=None)
    p.add_argument("--use-calibrated", action="store_true")
    p.add_argument("--no-tp-cost-offset", action="store_true")
    p.add_argument("--pullback-long", type=float, default=0.10)
    p.add_argument("--pullback-short", type=float, default=0.15)
    p.add_argument("--entry-timeout-mins", type=int, default=None)
    p.add_argument("--min-sigma-filter", type=float, default=0.0)
    p.add_argument("--max-sigma-filter", type=float, default=0.0)
    p.add_argument("--use-lowvol-filter", action="store_true")
    p.add_argument("--use-highvol-filter", action="store_true")
    p.add_argument("--max-entry-mins-msk", type=int, default=0)
    p.add_argument("--cooldown-bars", type=int, default=0)
    p.add_argument("--daily-max-loss-bps", type=float, default=0.0)
    p.add_argument("--tp-mult", type=float, default=None)
    p.add_argument("--breakeven-r", type=float, default=0.0)
    p.add_argument("--trail-r", type=float, default=0.0)
    p.add_argument("--monthly", action="store_true")
    p.add_argument("--save-report", action="store_true")
    p.add_argument("--slippage-prob", type=float, default=0.5)
    run_backtest(p.parse_args())


if __name__ == "__main__":
    main()
