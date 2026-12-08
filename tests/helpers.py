"""Synthetic chain builders and backtest runner helpers for tests."""

from datetime import date, datetime

from backtest_options.costs import NSECostModel
from backtest_options.engine import BacktestEngine
from backtest_options.models import ChainSnapshot, OptionQuote
from backtest_options.portfolio import Portfolio
from backtest_options.risk import RiskRules
from backtest_options.strategies import ShortStraddle, Strategy

INITIAL_CAPITAL = 1_000_000.0
LOT_SIZE = 50
EXPIRY = date(2024, 1, 4)

STRADDLE_TICKS = [
    (datetime(2024, 1, 2, 9, 30), 22010.0, 120.0, 100.0),
    (datetime(2024, 1, 3, 9, 30), 22000.0, 80.0, 70.0),
    (datetime(2024, 1, 4, 15, 20), 22050.0, 60.0, 10.0),
]


def make_chain(
    ts: datetime,
    spot: float,
    specs: list[tuple],
    *,
    expiry: date = EXPIRY,
) -> ChainSnapshot:
    """Build a snapshot from ``(strike, opt_type, close, volume, delta, gamma, theta, vega)`` tuples."""

    quotes = [
        OptionQuote(
            symbol=f"NIFTY{strike}{opt_type}",
            expiry=expiry,
            strike=strike,
            option_type=opt_type,
            timestamp=ts,
            close=close,
            volume=volume,
            delta=delta,
            gamma=gamma,
            theta=theta,
            vega=vega,
        )
        for strike, opt_type, close, volume, delta, gamma, theta, vega in specs
    ]
    return ChainSnapshot.from_quotes(ts, spot, quotes)


def make_tick(
    ts: datetime,
    spot: float,
    ce_close: float | None,
    pe_close: float | None,
    volume: int = 100,
) -> ChainSnapshot:
    """Build a 22000-strike straddle snapshot for quick tick-level tests."""

    specs = [
        (22000, opt_type, close, volume, 0.0, 0.0, 0.0, 0.0)
        for opt_type, close in (("CE", ce_close), ("PE", pe_close))
        if close is not None
    ]
    return make_chain(ts, spot, specs)


def run(
    data: list[ChainSnapshot] | list[tuple],
    rules: RiskRules,
    strategy: Strategy | None = None,
    close_open_at_end: bool = True,
) -> Portfolio:
    """Run ``BacktestEngine`` over synthetic snapshots or ``make_tick`` tuples."""

    snapshots = [
        item if isinstance(item, ChainSnapshot) else make_tick(*item) for item in data
    ]
    portfolio = Portfolio(
        initial_capital=INITIAL_CAPITAL,
        lot_size=LOT_SIZE,
        cost_model=NSECostModel.zero(),
        margin_manager=None,
    )
    BacktestEngine(
        data=snapshots,
        strategy=strategy
        or ShortStraddle(target_dte=7, min_dte=0, max_dte=30, lots=1),
        portfolio=portfolio,
        risk_rules=rules,
        close_open_at_end=close_open_at_end,
    ).run()
    return portfolio
