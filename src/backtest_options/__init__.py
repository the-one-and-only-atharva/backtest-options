"""Nifty 50 options backtesting framework."""

from types import ModuleType as _ModuleType

__version__ = "0.1.0.post1"

from .analytics import (
    bootstrap_sharpe_ci,
    build_dataframes,
    compute_metrics,
    deflated_sharpe_ratio,
    period_breakdown,
    probabilistic_sharpe_ratio,
    walk_forward_splits,
)
from .calendar import MarketCalendar, MarketEvent, india_nifty_calendar
from .costs import NSECostModel
from .data import NiftyParquetData
from .engine import BacktestEngine
from .margin import (
    EWMAVolatilityTracker,
    MarginBreakdown,
    MarginLeg,
    MarginManager,
    NSEMarginModel,
    nifty_lot_size,
)
from .models import (
    AdjustmentRequest,
    ChainSnapshot,
    ExitReason,
    ExpiryCycle,
    Greeks,
    Leg,
    LegRemoval,
    LegRequest,
    OptionQuote,
    OrderRequest,
    Position,
    TradeRecord,
    buy,
    is_monthly_symbol,
    sell,
)
from .plotting import plot_results
from .portfolio import Portfolio
from .protocols import AccountView, CostModel, MarketData
from .risk import RiskRules
from .runner import BacktestResult, compare_strategies, run_backtest
from .signals import SignalSeries
from .strategies import (
    BaseStrategy,
    BearCallSpread,
    BearPutSpread,
    BrokenWingButterfly,
    BullCallSpread,
    BullPutSpread,
    CalendarSpread,
    CallBackspread,
    CallCondor,
    CallCreditSpread,
    CallDebitSpread,
    CallRatioSpread,
    CompositeStrategy,
    DiagonalSpread,
    DoubleCalendar,
    IronButterfly,
    IronCondor,
    JadeLizard,
    LongCall,
    LongCallButterfly,
    LongPut,
    LongPutButterfly,
    LongStraddle,
    LongStrangle,
    PutBackspread,
    PutCondor,
    PutCreditSpread,
    PutDebitSpread,
    PutRatioSpread,
    PutVertical,
    ReverseIronButterfly,
    ReverseIronCondor,
    ReverseJadeLizard,
    RiskReversal,
    ShortCall,
    ShortCallButterfly,
    ShortPut,
    ShortPutButterfly,
    ShortStraddle,
    ShortStrangle,
    SingleLegStrategy,
    Strategy,
    StrategyBook,
    SyntheticLong,
    SyntheticShort,
)
from .utils.formatting import format_summary, format_summary_html, format_table

__all__ = sorted(
    k
    for k, v in globals().items()
    if not k.startswith("_") and not isinstance(v, _ModuleType)
)
