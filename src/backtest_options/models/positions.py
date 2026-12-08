"""Order requests, option legs, open positions, and closed trade records."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Literal

from .chain import ChainSnapshot, Greeks, OptionQuote

# Guard against dividing by ~0 entry credit/debit when computing pnl_pct.
_MIN_CREDIT_FOR_PCT = 1e-9


def _finite_or_zero(value: float) -> float:
    """Return ``value`` if finite, otherwise ``0.0``."""

    return value if math.isfinite(value) else 0.0


@dataclass(slots=True, frozen=True)
class LegRequest:
    """One option leg to buy or sell."""

    quote: OptionQuote
    side: int  # +1 = BUY, -1 = SELL
    lots: int = 1

    def with_lots_multiplied(self, multiplier: int) -> LegRequest:
        """Return a copy of this request with ``lots`` scaled by ``multiplier``."""

        return replace(self, lots=self.lots * multiplier)


def buy(quote: OptionQuote, lots: int = 1) -> LegRequest:
    """Create a BUY leg for ``quote``."""

    return LegRequest(quote=quote, side=+1, lots=lots)


def sell(quote: OptionQuote, lots: int = 1) -> LegRequest:
    """Create a SELL leg for ``quote``."""

    return LegRequest(quote=quote, side=-1, lots=lots)


@dataclass(slots=True, frozen=True)
class OrderRequest:
    """Order containing an immutable sequence of legs from a strategy."""

    strategy_name: str
    legs: Sequence[LegRequest]
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "legs", tuple(self.legs))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(slots=True, frozen=True)
class AdjustmentRequest:
    """Adjustment adding and/or removing legs on an open position."""

    add: Sequence[LegRequest] = ()
    remove: Sequence[LegRemoval] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "add", tuple(self.add))
        normalized_remove: list[LegRemoval] = []
        for item in self.remove:
            if isinstance(item, tuple):
                leg, lots = item
                if lots < 1:
                    raise ValueError("Lots must be >= 1")
                normalized_remove.append((leg, int(lots)))
            else:
                normalized_remove.append(item)
        object.__setattr__(self, "remove", tuple(normalized_remove))

    def __bool__(self) -> bool:
        return bool(self.add or self.remove)


@dataclass(slots=True)
class Leg:
    """Marked option leg inside an open position."""

    symbol: str
    expiry: date
    strike: int
    option_type: Literal["CE", "PE"]
    side: int  # +1 = long, -1 = short
    lots: int
    lot_size: int
    entry_price: float
    current_price: float
    stale: bool = False
    iv: float = 0.0
    delta: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0
    vega: float = 0.0

    @classmethod
    def from_request(cls, request: LegRequest, lot_size: int) -> Leg:
        """Build a marked ``Leg`` from a ``LegRequest`` and contract ``lot_size``."""

        if request.lots < 1:
            raise ValueError("Lots must be >= 1")

        q = request.quote
        return cls(
            symbol=q.symbol,
            expiry=q.expiry,
            strike=q.strike,
            option_type=q.option_type,
            side=request.side,
            lots=request.lots,
            lot_size=lot_size,
            entry_price=q.close,
            current_price=q.close,
            iv=q.iv,
            delta=q.delta,
            gamma=q.gamma,
            theta=q.theta,
            vega=q.vega,
        )

    @property
    def quantity(self) -> int:
        """Total number of units (``lots * lot_size``)."""

        return self.lots * self.lot_size

    @property
    def signed_greeks(self) -> Greeks:
        """Return quantity-scaled ``Greeks`` matching the direction of the position."""

        quant = self.side * self.quantity
        return Greeks(
            _finite_or_zero(self.delta) * quant,
            _finite_or_zero(self.gamma) * quant,
            _finite_or_zero(self.theta) * quant,
            _finite_or_zero(self.vega) * quant,
        )

    @property
    def pnl(self) -> float:
        """Current profit or loss on this leg."""

        price_change = self.current_price - self.entry_price
        return self.side * price_change * self.quantity

    def update(self, quote: OptionQuote) -> None:
        """Update this leg's price, IV, and Greeks from a new quote."""

        self.current_price = quote.close
        self.iv = quote.iv
        self.delta = quote.delta
        self.gamma = quote.gamma
        self.theta = quote.theta
        self.vega = quote.vega
        self.stale = False

    def settle_intrinsic(self, spot: float) -> None:
        """Set this leg's price to its payoff at expiry for ``spot``."""

        self.iv = self.delta = self.gamma = self.theta = self.vega = 0.0
        self.current_price = (
            max(0.0, spot - self.strike)
            if self.option_type == "CE"
            else max(0.0, self.strike - spot)
        )
        self.stale = False


LegRemoval = Leg | tuple[Leg, int]


@dataclass(slots=True)
class Position:
    """Open trade consisting of one or more option legs."""

    pos_id: int
    strategy_name: str
    entry_time: datetime
    entry_spot: float
    legs: list[Leg]
    costs: float = 0.0
    slippage: float = 0.0
    margin: float = 0.0
    peak_pnl_pct: float = 0.0
    trough_pnl_pct: float = 0.0
    initial_credit: float | None = None
    realized_pnl: float = 0.0
    settled_pnl: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.initial_credit is None:
            self.initial_credit = self.net_credit

    @property
    def expiry(self) -> date:
        """Earliest expiry date among all legs."""

        return min(leg.expiry for leg in self.legs)

    def dte(self, as_of: date) -> int:
        """Days left until the earliest leg expires relative to ``as_of``."""

        return (self.expiry - as_of).days

    @property
    def has_stale_legs(self) -> bool:
        """Return True if any leg did not receive a fresh quote on the last mark."""

        return any(leg.stale for leg in self.legs)

    @property
    def net_credit(self) -> float:
        """Money received at entry (positive for credit trades, negative for debit trades)."""

        return sum((-leg.side * leg.quantity * leg.entry_price) for leg in self.legs)

    @property
    def gross_pnl(self) -> float:
        """Total profit/loss across realized removals and remaining legs."""

        return self.realized_pnl + sum(leg.pnl for leg in self.legs)

    @property
    def net_pnl(self) -> float:
        """Gross PnL minus accumulated entry costs and slippage."""

        return self.gross_pnl - self.costs - self.slippage

    @property
    def unrealized_pnl(self) -> float:
        """Net PnL not yet settled into portfolio cash."""

        return self.net_pnl - self.settled_pnl

    @property
    def pnl_pct(self) -> float:
        """Gross PnL (before costs and slippage) as a percentage of initial entry credit or debit.

        Returns ``0.0`` when initial credit/debit is near zero (such as synthetic
        futures or risk reversals); use ``max_loss_amount`` or custom exits for those.
        """

        base = self.initial_credit if self.initial_credit is not None else self.net_credit
        init = abs(base)
        if init <= _MIN_CREDIT_FOR_PCT:
            return 0.0

        return (self.gross_pnl / init) * 100.0

    @property
    def greeks(self) -> Greeks:
        """Total value of each Greek across all legs."""

        return Greeks.total(leg.signed_greeks for leg in self.legs)

    def mark_to_market(
        self, chain: ChainSnapshot, *, min_volume: int = 0
    ) -> None:
        """Update this position's leg prices, Greeks, and peak/trough PnL percentages."""

        for leg in self.legs:
            if chain.date > leg.expiry:
                leg.settle_intrinsic(chain.spot)
                continue

            quote = chain.quote_by_strike(leg.expiry, leg.strike, leg.option_type)

            if quote is not None and quote.volume >= min_volume:
                leg.update(quote)
            else:
                leg.stale = True

        if not self.has_stale_legs:
            pnl_pct = self.pnl_pct
            self.peak_pnl_pct = max(self.peak_pnl_pct, pnl_pct)
            self.trough_pnl_pct = min(self.trough_pnl_pct, pnl_pct)

    def legs_summary(self) -> str:
        """Short readable label of the legs (e.g. ``'-1x22000CE -1x22000PE'``)."""

        parts = [
            f"{'+' if leg.side > 0 else '-'}{leg.lots}x{leg.strike}{leg.option_type}"
            for leg in self.legs
        ]
        return " ".join(parts)


class ExitReason(StrEnum):
    """Built-in reasons for closing a position.

    Because ``ExitReason`` is a ``StrEnum``, each member equals its string name
    (for example, ``ExitReason.EXPIRED == "EXPIRED"``). Custom exit hooks and
    strategy ``should_exit`` methods may still return plain strings.
    """

    EXPIRED = "EXPIRED"
    EXPIRY_EXIT = "EXPIRY_EXIT"
    DTE_EXIT = "DTE_EXIT"
    INTRADAY_EXIT = "INTRADAY_EXIT"
    PROFIT_TARGET = "PROFIT_TARGET"
    STOP_LOSS = "STOP_LOSS"
    MAX_LOSS = "MAX_LOSS"
    WING_BREACH_EXIT = "WING_BREACH_EXIT"
    SHORT_BREACH_EXIT = "SHORT_BREACH_EXIT"
    MARGIN_CALL = "MARGIN_CALL"
    EVENT_EXIT = "EVENT_EXIT"
    END_OF_BACKTEST = "END_OF_BACKTEST"
    TRAILING_PROFIT_EXIT = "TRAILING_PROFIT_EXIT"


@dataclass(slots=True, frozen=True)
class TradeRecord:
    """Record of a closed trade."""

    pos_id: int
    strategy_name: str
    entry_time: datetime
    exit_time: datetime
    expiry: date
    entry_spot: float
    exit_spot: float
    legs_summary: str
    net_credit: float
    gross_pnl: float
    net_pnl: float
    pnl_pct: float  # Gross PnL as a percentage of initial entry credit or debit.
    exit_reason: str
    costs: float = 0.0
    slippage: float = 0.0
    margin: float = 0.0
    mae_pct: float = 0.0
    mfe_pct: float = 0.0
