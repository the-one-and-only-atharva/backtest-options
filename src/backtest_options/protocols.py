"""Protocols for market data, cost models, and read-only account views."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from datetime import date
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from .models import (
        ChainSnapshot,
        Greeks,
        LegRequest,
        Position,
        TradeRecord,
    )


class MarketData(Protocol):
    """Chronological stream of option chain snapshots."""

    def __iter__(self) -> Iterator[ChainSnapshot]: ...


class CostModel(Protocol):
    """Transaction cost and slippage interface used by ``Portfolio``."""

    def leg_execution(self, market_price: float, quantity: int, side: int) -> tuple[float, float]: ...

    def expiry_cost(self, intrinsic_price: float, quantity: int, side: int) -> float: ...


class AccountView(Protocol):
    """Read-only view of portfolio state passed to strategy hooks."""

    @property
    def initial_capital(self) -> float: ...
    @property
    def cash(self) -> float: ...
    @property
    def equity(self) -> float: ...
    @property
    def unrealized_pnl(self) -> float: ...
    @property
    def used_margin(self) -> float: ...
    @property
    def available_margin(self) -> float: ...
    @property
    def margin_utilization(self) -> float: ...
    @property
    def total_greeks(self) -> Greeks: ...
    @property
    def open_positions(self) -> Sequence[Position]: ...
    @property
    def trades(self) -> Sequence[TradeRecord]: ...

    def last_entry_date(self, strategy_name: str | None = None) -> date | None: ...

    def max_lots_for_order(
        self,
        legs: Sequence[LegRequest],
        chain: ChainSnapshot,
        *,
        max_lots: int = 10_000,
    ) -> int: ...

    def scoped(
        self,
        strategy_name: str,
        *,
        pending_legs: Sequence[LegRequest] = (),
    ) -> AccountView: ...
