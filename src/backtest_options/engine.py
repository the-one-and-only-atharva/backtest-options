"""Main backtest loop for running an options strategy on market data."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import date, datetime

from .models import (
    AdjustmentRequest,
    ChainSnapshot,
    ExitReason,
    LegRemoval,
    LegRequest,
    OrderRequest,
    Position,
)
from .portfolio import Portfolio, ReadOnlyAccountView
from .protocols import MarketData
from .risk import RiskRules
from .strategies import Strategy


def legs_with_live_quotes(
    legs: Sequence[LegRequest], chain: ChainSnapshot
) -> list[LegRequest] | None:
    """Fetch each leg's current quote on ``chain``, or return None if any leg is missing."""

    updated: list[LegRequest] = []
    for leg in legs:
        quote = chain.quote_by_symbol(leg.quote.symbol, expiry=leg.quote.expiry)
        if quote is None:
            return None

        updated.append(replace(leg, quote=quote))

    return updated or None


def _normalize_adjustment(
    result: Sequence[LegRequest] | AdjustmentRequest,
) -> AdjustmentRequest:
    """Convert a strategy adjustment return value into an ``AdjustmentRequest``."""

    if isinstance(result, AdjustmentRequest):
        return result
    return AdjustmentRequest(add=result) if result else AdjustmentRequest()


class BacktestEngine:
    """Runs a strategy over market snapshots one timestamp at a time with a 1-bar fill delay."""

    def __init__(
        self,
        data: MarketData,
        strategy: Strategy,
        portfolio: Portfolio | None = None,
        risk_rules: RiskRules | None = None,
        close_open_at_end: bool = True,
        remargin_interval_minutes: int | None = 15,
    ):
        """Initialize the backtest engine with market data, strategy, portfolio, and risk rules."""

        if remargin_interval_minutes is not None and remargin_interval_minutes < 0:
            raise ValueError("remargin_interval_minutes must be >= 0 or None")
        self.data = data
        self.strategy = strategy
        self.portfolio: Portfolio = portfolio if portfolio is not None else Portfolio()
        self._account_view = ReadOnlyAccountView(self.portfolio)
        self.close_open_at_end = close_open_at_end
        self.risk_rules: RiskRules = risk_rules or RiskRules()
        self.remargin_interval_minutes = remargin_interval_minutes

        self._pending_exits: list[tuple[Position, str]] = []
        self._pending_adjustments: list[tuple[Position, AdjustmentRequest]] = []
        self._pending_orders: list[OrderRequest] = []
        self._last_remargin_ts: datetime | None = None
        self._last_date: date | None = None

    def __repr__(self) -> str:
        return (
            f"BacktestEngine(strategy={self.strategy!r}, \n"
            f"RiskRules={self.risk_rules!r}, \n"
            f"close_open_at_end={self.close_open_at_end!r})"
        )

    def _mark_open_positions(self, chain: ChainSnapshot) -> None:
        """Update causal EWMA volatility and mark every open position to market."""

        if self.portfolio.margin_manager is not None:
            self.portfolio.margin_manager.update_volatility(chain.date, chain.spot)
        min_volume = self.risk_rules.marking_min_volume
        for pos in self.portfolio.open_positions:
            pos.mark_to_market(chain, min_volume=min_volume)

    def _fill_pending_exits(self, chain: ChainSnapshot) -> None:
        """Execute exits queued on the previous bar at the current bar's quotes."""

        for pos, reason in self._pending_exits:
            if pos in self.portfolio.open_positions and self.risk_rules.allows_exit(pos, reason):
                self.portfolio.close_position(position=pos, chain=chain, reason=reason)
        self._pending_exits.clear()

    def _removals_liquid(
        self, remove: Sequence[LegRemoval], chain: ChainSnapshot
    ) -> bool:
        """Return True if every leg scheduled for removal has a liquid live quote on ``chain``."""

        for item in remove:
            leg = item[0] if isinstance(item, tuple) else item
            quote = chain.quote_by_symbol(
                leg.symbol, expiry=leg.expiry
            ) or chain.quote_by_strike(leg.expiry, leg.strike, leg.option_type)
            if quote is None or not self.risk_rules.quote_liquid(quote):
                return False
        return True

    def _fill_pending_adjustments(self, chain: ChainSnapshot) -> None:
        """Execute adjustments queued on the previous bar at the current bar's quotes."""

        for pos, adj in self._pending_adjustments:
            if pos not in self.portfolio.open_positions:
                continue

            updated_add: list[LegRequest] = []
            if adj.add:
                resolved = legs_with_live_quotes(adj.add, chain)
                if resolved is None or not self.risk_rules.legs_liquid(resolved):
                    continue
                updated_add = resolved
            if adj.remove and not self._removals_liquid(adj.remove, chain):
                continue
            self.portfolio.adjust_legs(
                position=pos, chain=chain, add=updated_add, remove=adj.remove
            )
        self._pending_adjustments.clear()

    def _fill_pending_entries(self, chain: ChainSnapshot) -> None:
        """Execute entry orders queued on the previous bar at the current bar's quotes."""

        for order in self._pending_orders:
            updated = legs_with_live_quotes(order.legs, chain)
            if updated is not None and self.risk_rules.allows_order(chain, updated):
                self.portfolio.open_position(
                    order=replace(order, legs=updated),
                    chain=chain,
                )
        self._pending_orders.clear()

    def _refresh_margin_if_due(self, chain: ChainSnapshot) -> None:
        """Recompute portfolio margin on session rollover or when the remargin interval elapses."""

        if self.portfolio.margin_manager is None or not self.portfolio.open_positions:
            if not self.portfolio.open_positions:
                self._last_remargin_ts = None
            return

        date_changed = self._last_date is not None and chain.date != self._last_date
        interval_due = self.remargin_interval_minutes is not None and (
            self._last_remargin_ts is None
            or (chain.timestamp - self._last_remargin_ts).total_seconds()
            >= self.remargin_interval_minutes * 60
        )
        
        if date_changed or interval_due or self._last_remargin_ts is None:
            self.portfolio.refresh_margin(chain)
            self._last_remargin_ts = chain.timestamp

    def _ids_queued_to_exit(self) -> set[int]:
        """Return the ``pos_id`` set of positions already scheduled to exit."""

        return {pos.pos_id for pos, _ in self._pending_exits}

    def _queue_exits(self, chain: ChainSnapshot) -> None:
        """Evaluate risk and strategy exits on bar t (EXPIRED settles immediately)."""

        for pos in list(self.portfolio.open_positions):
            reason = self.risk_rules.check_exit(pos, chain) or self.strategy.should_exit(pos, chain)
            if reason is None or not self.risk_rules.allows_exit(pos, reason):
                continue
            if reason == ExitReason.EXPIRED:
                self.portfolio.close_position(position=pos, chain=chain, reason=reason)
            else:
                self._pending_exits.append((pos, reason))

    def _queue_margin_call_exits(self) -> None:
        """Schedule remaining open positions to close when a margin call is active."""

        closing_ids = self._ids_queued_to_exit()
        for pos in self.portfolio.open_positions:
            if pos.pos_id not in closing_ids:
                self._pending_exits.append((pos, ExitReason.MARGIN_CALL))

    def _queue_adjustments(self, chain: ChainSnapshot) -> None:
        """Queue strategy adjustments on surviving positions not already exiting."""

        closing_ids = self._ids_queued_to_exit()
        for pos in list(self.portfolio.open_positions):
            if pos.pos_id in closing_ids:
                continue

            adj = _normalize_adjustment(
                self.strategy.adjust_position(pos, chain, self._account_view)
            )
            if not adj:
                continue
            if adj.add and not self.risk_rules.legs_liquid(adj.add):
                continue
            if adj.remove and not self._removals_liquid(adj.remove, chain):
                continue
            self._pending_adjustments.append((pos, adj))

    def _queue_entries(self, chain: ChainSnapshot) -> None:
        """Ask the strategy for new orders on bar t and queue liquid ones for bar t + 1."""

        for order in self.strategy.on_tick(chain=chain, portfolio=self._account_view):
            if self.risk_rules.allows_order(chain, order.legs):
                self._pending_orders.append(order)

    def run(self) -> Portfolio:
        """Run the backtest loop and return the final portfolio.

        Signals, exits, and adjustments queued on bar ``t`` execute on
        bar ``t + 1``. If ``close_open_at_end`` is True, remaining open
        positions close at the final snapshot.
        """
        last_chain: ChainSnapshot | None = None
        self._last_remargin_ts = None
        self._last_date = None
        self._pending_exits = []
        self._pending_adjustments = []
        self._pending_orders = []

        for chain in self.data:
            self._mark_open_positions(chain)
            self._fill_pending_exits(chain)
            self._fill_pending_adjustments(chain)
            self._fill_pending_entries(chain)
            self._refresh_margin_if_due(chain)
            self._queue_exits(chain)

            if self.portfolio.is_margin_call:
                self._queue_margin_call_exits()
            else:
                self._queue_adjustments(chain)
                self._queue_entries(chain)

            self.portfolio.record_snapshot(chain=chain)
            last_chain = chain
            self._last_date = chain.date

        if (
            last_chain is not None
            and self.close_open_at_end
            and self.portfolio.open_positions
        ):
            self.portfolio.close_all(chain=last_chain, reason=ExitReason.END_OF_BACKTEST)
            self.portfolio.record_snapshot(chain=last_chain)

        return self.portfolio
