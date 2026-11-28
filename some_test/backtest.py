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
ARTIFACTS_DIR = Path("models/final_artifacts")

SPLIT_MODE = "holdout"          # "holdout", "oof" или "forward"
HORIZON_MINS = 30
EV_THRESHOLD_BPS = 1.5
ROUNDTRIP_COST = 0.0004
ONE_SIDE_FEE = Decimal("0.0002")  # 2 б.п. на сторону = 4 б.п. на круг

# Реалистичность исполнения:
# SLIPPAGE_PROB = 0.5 -> в половине рыночных/стоп-исполнений добавляется 1 тик (0.50 п.) проскальзывания
# ENTRY_NEXT_BAR_CLOSE = True -> жесткий стресс-тест со входом на закрытии следующего бара (t+1)
SLIPPAGE_PROB = 0.5
ENTRY_NEXT_BAR_CLOSE = False

LONG_CFG = {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000214, "w_rnn": 0.25}
SHORT_CFG = {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000283, "w_rnn": 0.0}

MOEX = Venue("MOEX")
IMOEXF_ID = InstrumentId(Symbol("IMOEXF"), MOEX)
BAR_SPEC = BarSpecification(1, BarAggregation.MINUTE, PriceType.LAST)
IMOEXF_BAR_TYPE = BarType(IMOEXF_ID, BAR_SPEC, AggregationSource.EXTERNAL)


class ModelSignal(Data):
    """Событие с оценками EV, волатильностью и флагом допустимости входа на закрытии 1m бара."""

    def __init__(
        self,
        instrument_id: InstrumentId,
        ev_long_bps: float,
        ev_short_bps: float,
        sigma_1m: float,
        day_id: int,
        can_enter: bool,
        ts_event: int,
        ts_init: int,
    ):
        self.instrument_id = instrument_id
        self.ev_long_bps = ev_long_bps
        self.ev_short_bps = ev_short_bps
        self.sigma_1m = sigma_1m
        self.day_id = day_id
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


class ImoexfEvStrategyConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ev_threshold_bps: float = 1.5
    horizon_mins: int = 30
    tp_long: float = 1.25
    sl_long: float = 1.0
    min_sigma_long: float = 0.000214
    tp_short: float = 1.25
    sl_short: float = 1.0
    min_sigma_short: float = 0.000283
    roundtrip_cost: float = 0.0004
    trade_qty: int = 1
    entry_next_bar_close: bool = False


class ImoexfEvStrategy(Strategy):
    def __init__(self, config: ImoexfEvStrategyConfig):
        super().__init__(config)
        self.instrument = None
        self.current_day_id: int | None = None

        self.entry_order_id = None
        self.tp_order_id = None
        self.sl_order_id = None
        self.pending_vol: float = 0.0
        self.pending_is_long: bool = True
        self.queued_entry: tuple[bool, float] | None = None
        self.timeout_timer_name = "position_timeout"

    def on_start(self):
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Инструмент {self.config.instrument_id} не найден в кэше")
            self.stop()
            return

        self.subscribe_bars(self.config.bar_type)
        self.subscribe_data(SIGNAL_DATA_TYPE, client_id=SIGNAL_CLIENT_ID)

    def on_bar(self, bar: Bar):
        if self.config.entry_next_bar_close and self.queued_entry is not None:
            is_long, vol = self.queued_entry
            self.queued_entry = None
            if self.portfolio.is_flat(self.config.instrument_id) and not self.cache.orders_open(
                instrument_id=self.config.instrument_id
            ):
                self._send_entry_order(is_long, vol)

    def on_data(self, data: Data):
        payload = data.data if isinstance(data, CustomData) else data
        if not isinstance(payload, ModelSignal):
            return

        if self.current_day_id is not None and payload.day_id != self.current_day_id:
            self.queued_entry = None
            has_pos = not self.portfolio.is_flat(self.config.instrument_id)
            has_orders = bool(self.cache.orders_open(instrument_id=self.config.instrument_id))
            if has_pos or has_orders:
                self._flatten_and_cleanup()

        self.current_day_id = payload.day_id

        if not payload.can_enter:
            self.queued_entry = None
            return
        if not self.portfolio.is_flat(self.config.instrument_id):
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id):
            return

        ok_l = (not np.isnan(payload.ev_long_bps)) and (payload.ev_long_bps >= self.config.ev_threshold_bps)
        ok_s = (not np.isnan(payload.ev_short_bps)) and (payload.ev_short_bps >= self.config.ev_threshold_bps)
        if not ok_l and not ok_s:
            return

        is_long = (payload.ev_long_bps >= payload.ev_short_bps) if (ok_l and ok_s) else ok_l
        min_sig = self.config.min_sigma_long if is_long else self.config.min_sigma_short
        sig_val = min_sig if np.isnan(payload.sigma_1m) else max(payload.sigma_1m, min_sig)
        vol = sig_val * np.sqrt(float(self.config.horizon_mins))

        if self.config.entry_next_bar_close:
            self.queued_entry = (is_long, vol)
        else:
            self._send_entry_order(is_long, vol)

    def _send_entry_order(self, is_long: bool, vol: float):
        self.pending_vol = vol
        self.pending_is_long = is_long

        side = OrderSide.BUY if is_long else OrderSide.SELL
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=Quantity.from_int(self.config.trade_qty),
            time_in_force=TimeInForce.GTC,
        )
        self.entry_order_id = order.client_order_id
        self.submit_order(order)

    def on_order_filled(self, event: OrderFilled):
        if event.client_order_id == self.entry_order_id:
            self.entry_order_id = None
            fill_px = float(event.last_px)
            vol = self.pending_vol
            cost = self.config.roundtrip_cost

            if self.pending_is_long:
                tp_raw = fill_px * (1.0 + self.config.tp_long * vol + cost)
                sl_raw = fill_px * (1.0 - self.config.sl_long * vol)
                exit_side = OrderSide.SELL
            else:
                tp_raw = fill_px * (1.0 - self.config.tp_short * vol - cost)
                sl_raw = fill_px * (1.0 + self.config.sl_short * vol)
                exit_side = OrderSide.BUY

            tp_price = self.instrument.make_price(tp_raw)
            sl_price = self.instrument.make_price(sl_raw)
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

            self.submit_order(tp_order)
            self.submit_order(sl_order)

            if self.timeout_timer_name in self.clock.timer_names:
                self.clock.cancel_timer(self.timeout_timer_name)
            self.clock.set_time_alert(
                name=self.timeout_timer_name,
                alert_time=self.clock.utc_now() + timedelta(minutes=self.config.horizon_mins),
                callback=self._on_timeout,
            )

        elif event.client_order_id in (self.tp_order_id, self.sl_order_id):
            if self.timeout_timer_name in self.clock.timer_names:
                self.clock.cancel_timer(self.timeout_timer_name)
            self.cancel_all_orders(self.config.instrument_id)
            self.tp_order_id = None
            self.sl_order_id = None

    def _on_timeout(self, event):
        self._flatten_and_cleanup()

    def _flatten_and_cleanup(self):
        if self.timeout_timer_name in self.clock.timer_names:
            self.clock.cancel_timer(self.timeout_timer_name)
        self.cancel_all_orders(self.config.instrument_id)
        if not self.portfolio.is_flat(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id)
        self.entry_order_id = None
        self.tp_order_id = None
        self.sl_order_id = None
        self.queued_entry = None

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


def prepare_market_and_signals() -> tuple[list[Bar], list[CustomData]]:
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
            pl.col("ts_utc").dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").alias("ts_utc_sec"),
        ])
        .unique(subset=["ts_utc_sec"], keep="last")
        .sort("ts_utc_sec")
    )

    gk_var = 0.5 * ((pl.col("imoexf_high") / (pl.col("imoexf_low") + eps)).log() ** 2) - (
        2.0 * np.log(2.0) - 1.0
    ) * ((pl.col("imoexf_close") / (pl.col("imoexf_open") + eps)).log() ** 2)

    raw_df = raw_df.with_columns([
        gk_var.alias("_gk_var"),
        pl.int_range(0, pl.len()).over("trade_date").alias("_b_idx"),
        pl.col("trade_date").rank("dense").cast(pl.Int32).alias("day_id"),
    ]).with_columns(
        pl.when(pl.col("_b_idx") >= 59)
        .then(pl.col("_gk_var").rolling_mean(60).over("trade_date").clip(lower_bound=0.0).sqrt())
        .otherwise(None)
        .alias("vol_gk_60")
    )

    long_df = (
        pl.read_parquet(ARTIFACTS_DIR / f"{SPLIT_MODE}_long.parquet")
        .unique(subset=["ts_utc_sec"], keep="last")
    )
    short_df = (
        pl.read_parquet(ARTIFACTS_DIR / f"{SPLIT_MODE}_short.parquet")
        .unique(subset=["ts_utc_sec"], keep="last")
    )

    min_ts = int(min(long_df["ts_utc_sec"].min(), short_df["ts_utc_sec"].min()))
    max_ts = int(max(long_df["ts_utc_sec"].max(), short_df["ts_utc_sec"].max()))
    df = (
        raw_df.filter((pl.col("ts_utc_sec") >= min_ts) & (pl.col("ts_utc_sec") <= max_ts))
        .join(long_df, on="ts_utc_sec", how="left")
        .join(short_df, on="ts_utc_sec", how="left", suffix="_s")
        .sort("ts_utc_sec")
    )

    sigma = df["vol_gk_60"].to_numpy().astype(np.float64)
    sqrt_h = np.sqrt(float(HORIZON_MINS))

    ev_l = np.full(len(df), np.nan, dtype=np.float64)
    mask_l = df["cb_p_tp"].is_not_null().to_numpy()
    if mask_l.any():
        w_r = LONG_CFG["w_rnn"]
        w_c = 1.0 - w_r
        p_sl = w_c * df["cb_p_sl"].to_numpy()[mask_l] + w_r * df["rnn_p_sl"].to_numpy()[mask_l]
        p_to = w_c * df["cb_p_to"].to_numpy()[mask_l] + w_r * df["rnn_p_to"].to_numpy()[mask_l]
        p_tp = w_c * df["cb_p_tp"].to_numpy()[mask_l] + w_r * df["rnn_p_tp"].to_numpy()[mask_l]
        vol_l = np.maximum(np.nan_to_num(sigma[mask_l], nan=LONG_CFG["min_sigma"]), LONG_CFG["min_sigma"]) * sqrt_h
        ev_l[mask_l] = (
            p_tp * (LONG_CFG["tp"] * vol_l)
            - p_sl * (LONG_CFG["sl"] * vol_l + ROUNDTRIP_COST)
            - p_to * ROUNDTRIP_COST
        ) * 10000.0

    ev_s = np.full(len(df), np.nan, dtype=np.float64)
    mask_s = df["cb_p_tp_s"].is_not_null().to_numpy()
    if mask_s.any():
        w_r = SHORT_CFG["w_rnn"]
        w_c = 1.0 - w_r
        p_sl = w_c * df["cb_p_sl_s"].to_numpy()[mask_s] + w_r * df["rnn_p_sl_s"].to_numpy()[mask_s]
        p_to = w_c * df["cb_p_to_s"].to_numpy()[mask_s] + w_r * df["rnn_p_to_s"].to_numpy()[mask_s]
        p_tp = w_c * df["cb_p_tp_s"].to_numpy()[mask_s] + w_r * df["rnn_p_tp_s"].to_numpy()[mask_s]
        vol_s = np.maximum(np.nan_to_num(sigma[mask_s], nan=SHORT_CFG["min_sigma"]), SHORT_CFG["min_sigma"]) * sqrt_h
        ev_s[mask_s] = (
            p_tp * (SHORT_CFG["tp"] * vol_s)
            - p_sl * (SHORT_CFG["sl"] * vol_s + ROUNDTRIP_COST)
            - p_to * ROUNDTRIP_COST
        ) * 10000.0

    bars: list[Bar] = []
    wrapped_signals: list[CustomData] = []

    ts_sec = df["ts_utc_sec"].to_numpy()
    op = df["imoexf_open"].to_numpy()
    hi = df["imoexf_high"].to_numpy()
    lo = df["imoexf_low"].to_numpy()
    cl = df["imoexf_close"].to_numpy()
    vol_arr = df["imoexf_volume"].fill_null(1).to_numpy()
    day_arr = df["day_id"].to_numpy()

    n = len(df)
    for i in range(n):
        o_val = float(op[i])
        c_val = float(cl[i])
        h_val = max(float(hi[i]), o_val, c_val)
        l_val = min(float(lo[i]), o_val, c_val)

        # Запрещаем вход на последнем баре дня и перед клиринговой паузой (> 5 мин)
        can_enter = (
            (i + 1 < n)
            and (day_arr[i + 1] == day_arr[i])
            and ((ts_sec[i + 1] - ts_sec[i]) <= 300)
        )

        ts_close_ns = int((ts_sec[i] + 60) * 1_000_000_000)
        bar = Bar(
            bar_type=IMOEXF_BAR_TYPE,
            open=Price(o_val, 2),
            high=Price(h_val, 2),
            low=Price(l_val, 2),
            close=Price(c_val, 2),
            volume=Quantity.from_int(max(1, int(vol_arr[i]))),
            ts_event=ts_close_ns,
            ts_init=ts_close_ns,
        )
        sig = ModelSignal(
            instrument_id=IMOEXF_ID,
            ev_long_bps=float(ev_l[i]),
            ev_short_bps=float(ev_s[i]),
            sigma_1m=float(sigma[i]),
            day_id=int(day_arr[i]),
            can_enter=bool(can_enter),
            ts_event=ts_close_ns,
            ts_init=ts_close_ns,
        )
        bars.append(bar)
        wrapped_signals.append(CustomData(SIGNAL_DATA_TYPE, sig))

    return bars, wrapped_signals


def main():
    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id="BACKTESTER-IMOEXF",
            logging=LoggingConfig(log_level="ERROR"),
        )
    )

    engine.add_venue(
        venue=MOEX,
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        base_currency=RUB,
        starting_balances=[Money(10_000, RUB)],
        fill_model=FillModel(prob_fill_on_limit=1.0, prob_slippage=SLIPPAGE_PROB, random_seed=42),
        fee_model=MakerTakerFeeModel(),
        bar_execution=True,
    )

    engine.add_instrument(create_imoexf_instrument())

    bars, signals = prepare_market_and_signals()
    engine.add_data(bars)
    engine.add_data(signals, client_id=SIGNAL_CLIENT_ID)

    strategy = ImoexfEvStrategy(
        config=ImoexfEvStrategyConfig(
            instrument_id=IMOEXF_ID,
            bar_type=IMOEXF_BAR_TYPE,
            ev_threshold_bps=EV_THRESHOLD_BPS,
            horizon_mins=HORIZON_MINS,
            tp_long=LONG_CFG["tp"],
            sl_long=LONG_CFG["sl"],
            min_sigma_long=LONG_CFG["min_sigma"],
            tp_short=SHORT_CFG["tp"],
            sl_short=SHORT_CFG["sl"],
            min_sigma_short=SHORT_CFG["min_sigma"],
            roundtrip_cost=ROUNDTRIP_COST,
            trade_qty=1,
            entry_next_bar_close=ENTRY_NEXT_BAR_CLOSE,
        )
    )
    engine.add_strategy(strategy)

    engine.run()

    positions_df = engine.trader.generate_positions_report()
    orders_df = engine.trader.generate_orders_report()
    fills_df = engine.trader.generate_fills_report()
    account_df = engine.trader.generate_account_report(MOEX)

    analyzer = engine.portfolio.analyzer
    stats_returns = analyzer.get_performance_stats_returns()
    stats_general = analyzer.get_performance_stats_general()
    stats_pnls = analyzer.get_performance_stats_pnls(RUB)

    print(
        f"\n=== NAUTILUSTRADER РЕАЛИСТИЧНЫЙ ОТЧЕТ ({SPLIT_MODE.upper()}, "
        f"EV >= {EV_THRESHOLD_BPS:+.1f} б.п., slip={SLIPPAGE_PROB:.2f}, next_bar={ENTRY_NEXT_BAR_CLOSE}) ==="
    )
    print(f"Закрытых позиций: {len(positions_df)} | Ордеров: {len(orders_df)} | Исполнений (fills): {len(fills_df)}")

    if len(positions_df) > 0:
        entry_px = positions_df["avg_px_open"].astype(float)
        is_long_pos = positions_df["entry"].astype(str) == "BUY"
        realized_rub = (
            positions_df["realized_pnl"]
            .astype(str)
            .str.replace(" RUB", "", regex=False)
            .astype(float)
        )
        net_ret = realized_rub / entry_px
        net_bps = net_ret * 10000.0

        cum_r = np.cumsum(net_ret)
        peak = np.maximum.accumulate(np.insert(cum_r, 0, 0.0))[1:]
        max_dd = float(np.min(cum_r - peak)) * 100.0

        def _side_summary(mask: np.ndarray, label: str):
            r = net_bps[mask]
            if len(r) == 0:
                print(f"  {label:<8s} -> Сделок: 0")
                return
            w = float(r[r > 0].sum())
            l = float(-r[r < 0].sum())
            pf_s = float(w / l) if l > 0 else float("inf")
            wr = float((r > 0).mean() * 100.0)
            print(
                f"  {label:<8s} -> Сделок: {len(r):3d} | WinRate: {wr:5.1f}% | "
                f"Avg: {r.mean():+6.2f} б.п. | Total: {r.sum()/100:+6.2f}% | PF: {pf_s:4.2f}"
            )

        print("\nРазбивка по направлениям (на 1 контракт, с учетом комиссий и проскальзывания):")
        _side_summary(np.ones(len(net_bps), dtype=bool), "ALL")
        _side_summary(is_long_pos.to_numpy(), "LONG")
        _side_summary((~is_long_pos).to_numpy(), "SHORT")
        print(f"  MaxDD по кумулятивной доходности контракта: {max_dd:+.2f}%")

        if "ts_opened" in positions_df.columns and "ts_closed" in positions_df.columns:
            t_open = pd.to_datetime(positions_df["ts_opened"])
            t_close = pd.to_datetime(positions_df["ts_closed"])
            dur_mins = (t_close - t_open).dt.total_seconds() / 60.0
            print(
                f"  Длительность позиции (мин): mean={dur_mins.mean():.1f} | "
                f"median={dur_mins.median():.1f} | min={dur_mins.min():.1f} | max={dur_mins.max():.1f}"
            )

        print("\nМетрики PortfolioAnalyzer:")
        for k, v in {**stats_general, **stats_returns, **stats_pnls}.items():
            if isinstance(v, float):
                print(f"  {k:<32s}: {v:.4f}")
            else:
                print(f"  {k:<32s}: {v}")

        if len(account_df) > 0 and "total" in account_df.columns:
            print(f"\nНачальный / финальный баланс: {account_df['total'].iloc[0]} -> {account_df['total'].iloc[-1]}")

    engine.dispose()


if __name__ == "__main__":
    main()