"""Built-in options strategies and composition classes."""

from types import ModuleType as _ModuleType

from .base import (
    BaseStrategy,
    CompositeStrategy,
    Strategy,
    StrategyBook,
)
from .butterflies import (
    BrokenWingButterfly,
    CallBackspread,
    CallCondor,
    CallRatioSpread,
    LongCallButterfly,
    LongPutButterfly,
    PutBackspread,
    PutCondor,
    PutRatioSpread,
    ShortCallButterfly,
    ShortPutButterfly,
)
from .calendars import (
    CalendarSpread,
    DiagonalSpread,
    DoubleCalendar,
)
from .single_leg import (
    LongCall,
    LongPut,
    ShortCall,
    ShortPut,
    SingleLegStrategy,
)
from .verticals import (
    BearCallSpread,
    BearPutSpread,
    BullCallSpread,
    BullPutSpread,
    CallCreditSpread,
    CallDebitSpread,
    PutCreditSpread,
    PutDebitSpread,
    PutVertical,
    RiskReversal,
    SyntheticLong,
    SyntheticShort,
)
from .volatility import (
    IronButterfly,
    IronCondor,
    JadeLizard,
    LongStraddle,
    LongStrangle,
    ReverseIronButterfly,
    ReverseIronCondor,
    ReverseJadeLizard,
    ShortStraddle,
    ShortStrangle,
)

__all__ = sorted(
    k
    for k, v in globals().items()
    if not k.startswith("_") and not isinstance(v, _ModuleType)
)
