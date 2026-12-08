"""Portfolio accounting: cash, positions, trade records, and equity curve snapshots."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from datetime import date
from typing import Any

from .costs import NSECostModel
from .margin import MarginBreakdown, MarginManager, nifty_lot_size
from .models import (
    ChainSnapshot,
    ExitReason,
    Greeks,
    Leg,
    LegRemoval,
    LegRequest,
    OrderRequest,
    Position,
    TradeRecord,
)
from .protocols import CostModel

# Sentinel distinguishing omitted ``margin_manager`` (default MarginManager) from explicit ``None``.
_UNSET: Any = object()


class Portfolio:
    """Tracks cash, open positions, and realized trades and uses ``MarginManager`` for margin checks."""

    def __init__(
        self,
        initial_capital: float = 1_000_000.0,
        lot_size: int | None = None,
        cost_model: CostModel | None = None,
        margin_manager: MarginManager | None = _UNSET,
    ):
        """Initialize a portfolio with NSE default cost and margin models."""

        if lot_size is not None and lot_size < 1:
            raise ValueError("lot_size must be >= 1")
        resolved_margin: MarginManager | None = (
            MarginManager() if margin_manager is _UNSET else margin_manager
        )

        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.lot_size = lot_size
        self.cost_model: CostModel = (
            cost_model if cost_model is not None else NSECostModel()
        )
        self.margin_manager: MarginManager | None = resolved_margin
        self.open_positions: list[Position] = []
        self.trades: list[TradeRecord] = []
        self._last_entry_date: date | None = None
        self._last_entry_by_strategy: dict[str, date] = {}
        self.equity_curve: dict[str, list] = {
            "timestamp": [],
            "spot": [],
            "delta": [],
            "gamma": [],
            "theta": [],
            "vega": [],
            "equity": [],
            "cash": [],
            "unrealized_pnl": [],
            "open_positions": [],
            "used_margin": [],
            "margin_utilization": [],
        }
        self._next_id: int = 1

    def lot_size_for(self, expiry: date) -> int:
        """Return the contract lot size for ``expiry`` (historical schedule or fixed override)."""

        return nifty_lot_size(expiry, fixed_lot_size=self.lot_size)

    def _all_open_legs(self) -> list[Leg]:
        return [leg for pos in self.open_positions for leg in pos.legs]

    def _build_legs(self, requests: Sequence[LegRequest]) -> list[Leg]:
        return [
            Leg.from_request(req, self.lot_size_for(req.quote.expiry))
            for req in requests
        ]

    def _entry_charges(self, legs: Sequence[Leg]) -> tuple[float, float]:
        """Compute total ``(costs, slippage)`` for opening ``legs``."""

        total_cost = 0.0
        total_slippage = 0.0
        for leg in legs:
            cost, slippage = self.cost_model.leg_execution(
                leg.entry_price, leg.quantity, leg.side
            )
            total_cost += cost
            total_slippage += slippage
        return total_cost, total_slippage

    def _leg_exit_charge(
        self,
        leg: Leg,
        quantity: int,
        exit_price: float,
        *,
        expired: bool,
    ) -> tuple[float, float]:
        """Compute ``(cost, slippage)`` for closing or expiring ``quantity`` of ``leg``."""

        if expired:
            return self.cost_model.expiry_cost(exit_price, quantity, leg.side), 0.0
        return self.cost_model.leg_execution(exit_price, quantity, -leg.side)

    def _exit_charges(
        self,
        legs: Sequence[Leg],
        reason: str,
        as_of: date | None = None,
    ) -> tuple[float, float]:
        """Compute total ``(costs, slippage)`` for closing or settling ``legs``.

        On ``EXPIRED`` exits, only legs whose expiry has passed (``leg.expiry < as_of``)
        settle via intrinsic ``expiry_cost``. Any still-live far leg in a calendar or
        diagonal spread pays active ``leg_execution`` closing charges.
        """

        total_cost = 0.0
        total_slippage = 0.0
        is_expired = reason == ExitReason.EXPIRED
        for leg in legs:
            expired = is_expired and (as_of is None or leg.expiry < as_of)
            cost, slippage = self._leg_exit_charge(
                leg, leg.quantity, leg.current_price, expired=expired
            )
            total_cost += cost
            total_slippage += slippage
        return total_cost, total_slippage

    def _resolve_leg_exit(
        self,
        leg: Leg,
        close_lots: int,
        chain: ChainSnapshot,
    ) -> tuple[float, float, float]:
        """Resolve ``(exit_price, cost, slippage)`` for closing ``close_lots`` of ``leg``."""

        close_qty = close_lots * leg.lot_size
        if chain.date > leg.expiry:
            exit_price = (
                max(0.0, chain.spot - leg.strike)
                if leg.option_type == "CE"
                else max(0.0, leg.strike - chain.spot)
            )
            cost, slippage = self._leg_exit_charge(
                leg, close_qty, exit_price, expired=True
            )
            return exit_price, cost, slippage

        quote = chain.quote_by_symbol(
            leg.symbol, expiry=leg.expiry
        ) or chain.quote_by_strike(leg.expiry, leg.strike, leg.option_type)
        exit_price = (
            quote.close
            if (quote is not None and math.isfinite(quote.close) and quote.close > 0.0)
            else leg.current_price
        )
        cost, slippage = self._leg_exit_charge(
            leg, close_qty, exit_price, expired=False
        )
        return exit_price, cost, slippage

    def last_entry_date(self, strategy_name: str | None = None) -> date | None:
        """Return the latest entry date across the portfolio or for one ``strategy_name``."""

        if strategy_name is None:
            return self._last_entry_date
        return self._last_entry_by_strategy.get(strategy_name)

    def scoped(
        self,
        strategy_name: str,
        *,
        pending_legs: Sequence[LegRequest] = (),
    ) -> ReadOnlyAccountView:
        """Return a read-only ``AccountView`` filtered to ``strategy_name``."""

        return ReadOnlyAccountView(
            self, strategy_name=strategy_name, pending_legs=pending_legs
        )

    def __repr__(self) -> str:
        return (
            f"Portfolio(initial_capital={self.initial_capital!r}, "
            f"cash={self.cash:.2f}, open_positions={len(self.open_positions)}, "
            f"trades={len(self.trades)})"
        )

    @property
    def total_greeks(self) -> Greeks:
        """Calculate total Greeks across all open positions."""

        return Greeks.total(pos.greeks for pos in self.open_positions)

    @property
    def unrealized_pnl(self) -> float:
        """Calculate unsettled unrealized profit/loss across open positions."""

        return sum(pos.unrealized_pnl for pos in self.open_positions)

    @property
    def equity(self) -> float:
        """Calculate total account equity (cash plus unrealized PnL)."""

        return self.cash + self.unrealized_pnl

    @property
    def used_margin(self) -> float:
        """Current portfolio maintenance margin in INR."""

        return (
            self.margin_manager.used_margin if self.margin_manager is not None else 0.0
        )

    @property
    def available_margin(self) -> float:
        """Margin headroom remaining under the manager's utilization cap."""

        if self.margin_manager is None:
            return max(0.0, self.equity)
        return self.margin_manager.available(self.equity)

    @property
    def margin_utilization(self) -> float:
        """Current fraction of equity committed to maintenance margin."""

        if self.margin_manager is None:
            return 0.0
        return self.margin_manager.utilization(self.equity)

    @property
    def is_margin_call(self) -> bool:
        """Return True if live maintenance margin exceeds account equity on open positions."""

        if self.margin_manager is None:
            return False
        return self.margin_manager.is_margin_call(
            self.equity, bool(self.open_positions)
        )

    def refresh_margin(self, chain: ChainSnapshot) -> MarginBreakdown:
        """Recompute portfolio-level maintenance margin at ``chain`` and store it."""

        if self.margin_manager is None:
            return MarginBreakdown()
        return self.margin_manager.refresh(
            self._all_open_legs(), chain.spot, chain.date
        )

    def max_lots_for_order(
        self,
        legs: Sequence[LegRequest],
        chain: ChainSnapshot,
        *,
        max_lots: int = 10_000,
        pending_legs: Sequence[LegRequest] = (),
    ) -> int:
        """Compute maximum affordable lot multiplier for ``legs`` under capital caps.

        When no ``margin_manager`` is configured on the portfolio, sizing still
        uses a default NSE ``MarginManager`` (fresh volatility tracker, 80% cap)
        because margin-free sizing would always hit ``max_lots``.
        """

        sizing_manager = (
            self.margin_manager if self.margin_manager is not None else MarginManager()
        )
        existing = self._all_open_legs()
        if pending_legs:
            existing = [*existing, *self._build_legs(pending_legs)]
        return sizing_manager.max_lots(
            existing,
            legs,
            chain.spot,
            chain.date,
            self.equity,
            build_legs=self._build_legs,
            friction_for=lambda legs: sum(self._entry_charges(legs)),
            max_lots=max_lots,
        )

    def open_position(
        self,
        order: OrderRequest,
        chain: ChainSnapshot,
    ) -> Position | None:
        """Open a position for ``order`` at ``chain`` marks."""

        if not order.legs:
            return None

        legs = self._build_legs(order.legs)
        costs, slippage = self._entry_charges(legs)
        pos_margin = 0.0

        if self.margin_manager is not None:
            checked = self.margin_manager.check_order(
                self._all_open_legs(),
                legs,
                chain.spot,
                chain.date,
                self.equity,
                entry_friction=costs + slippage,
            )
            if checked is None:
                return None
            order_margin, pos_margin = checked
            self.margin_manager.commit(order_margin)

        pos = Position(
            pos_id=self._next_id,
            strategy_name=order.strategy_name,
            entry_time=chain.timestamp,
            entry_spot=chain.spot,
            legs=legs,
            costs=costs,
            slippage=slippage,
            margin=pos_margin,
            metadata=dict(order.metadata),
        )
        self.open_positions.append(pos)
        self._next_id += 1
        entry_day = chain.date
        if self._last_entry_date is None or entry_day > self._last_entry_date:
            self._last_entry_date = entry_day
        prev_day = self._last_entry_by_strategy.get(order.strategy_name)
        if prev_day is None or entry_day > prev_day:
            self._last_entry_by_strategy[order.strategy_name] = entry_day
        return pos

    def adjust_legs(
        self,
        position: Position,
        chain: ChainSnapshot,
        *,
        add: Sequence[LegRequest] = (),
        remove: Sequence[LegRemoval] = (),
    ) -> bool:
        """Atomically add and/or remove legs on an open position."""

        if position not in self.open_positions or (not add and not remove):
            return False

        leg_index = {id(leg): idx for idx, leg in enumerate(position.legs)}
        lots_to_remove: dict[int, int] = {}
        for item in remove:
            if isinstance(item, tuple):
                leg, lots = item
                if lots < 1:
                    raise ValueError("Lots must be >= 1")
                lots = int(lots)
            else:
                leg = item
                lots = leg.lots

            idx = leg_index.get(id(leg))
            if idx is None:
                return False
            total = lots_to_remove.get(idx, 0) + lots
            if total > leg.lots:
                return False
            lots_to_remove[idx] = total

        remaining_pos_legs: list[Leg] = []
        removals: list[tuple[Leg, int, float, float, float]] = []
        for idx, leg in enumerate(position.legs):
            close_lots = lots_to_remove.get(idx, 0)
            if close_lots == 0:
                remaining_pos_legs.append(leg)
            else:
                exit_price, exit_cost, exit_slippage = self._resolve_leg_exit(
                    leg, close_lots, chain
                )
                removals.append(
                    (leg, close_lots, exit_price, exit_cost, exit_slippage)
                )
                if close_lots < leg.lots:
                    remaining_pos_legs.append(
                        replace(leg, lots=leg.lots - close_lots, current_price=exit_price)
                    )

        new_legs = self._build_legs(add)
        final_pos_legs = [*remaining_pos_legs, *new_legs]
        if not final_pos_legs:
            return False

        add_costs, add_slippage = self._entry_charges(new_legs)
        remove_costs = sum(r[3] for r in removals)
        remove_slippage = sum(r[4] for r in removals)
        total_friction = add_costs + add_slippage + remove_costs + remove_slippage
        remove_mtm_delta = sum(
            leg.side * (exit_price - leg.current_price) * (close_lots * leg.lot_size)
            for leg, close_lots, exit_price, _, _ in removals
        )

        if self.margin_manager is not None:
            other_legs = [
                leg
                for pos in self.open_positions
                if pos is not position
                for leg in pos.legs
            ]
            adjustment_margin = self.margin_manager.check_adjustment(
                [*other_legs, *remaining_pos_legs],
                new_legs,
                chain.spot,
                chain.date,
                self.equity + remove_mtm_delta,
                entry_friction=total_friction,
            )
            if adjustment_margin is None:
                return False
            self.margin_manager.commit(adjustment_margin)
            position.margin = self.margin_manager.position_margin(
                final_pos_legs, chain.spot, chain.date
            )

        position.legs = [
            *(leg for idx, leg in enumerate(position.legs) if lots_to_remove.get(idx, 0) < leg.lots),
            *new_legs,
        ]
        for leg, close_lots, _, _, _ in removals:
            if close_lots < leg.lots:
                leg.lots -= close_lots

        if removals:
            realized_gross = sum(
                leg.side * (exit_price - leg.entry_price) * (close_lots * leg.lot_size)
                for leg, close_lots, exit_price, _, _ in removals
            )
            settled_net = realized_gross - remove_costs - remove_slippage
            self.cash += settled_net
            position.realized_pnl += realized_gross
            position.settled_pnl += settled_net

        position.costs += add_costs + remove_costs
        position.slippage += add_slippage + remove_slippage
        return True

    def add_legs(
        self,
        position: Position,
        legs: Sequence[LegRequest],
        chain: ChainSnapshot,
    ) -> bool:
        """Add hedging or adjustment legs to an open position."""

        return self.adjust_legs(position, chain, add=legs)

    def remove_legs(
        self,
        position: Position,
        legs: Sequence[LegRemoval],
        chain: ChainSnapshot,
    ) -> bool:
        """Close or reduce existing legs on an open position."""

        return self.adjust_legs(position, chain, remove=legs)

    def close_position(
        self,
        position: Position,
        chain: ChainSnapshot,
        reason: str,
    ) -> TradeRecord:
        """Close ``position`` at current marks and record a ``TradeRecord``."""

        exit_costs, exit_slippage = self._exit_charges(
            position.legs, reason, as_of=chain.date
        )
        total_costs = position.costs + exit_costs
        total_slippage = position.slippage + exit_slippage
        gross_pnl = position.gross_pnl
        net_pnl = gross_pnl - total_costs - total_slippage
        pnl_pct = position.pnl_pct

        self.cash += net_pnl - position.settled_pnl
        self.open_positions.remove(position)
        self.refresh_margin(chain)

        record = TradeRecord(
            pos_id=position.pos_id,
            strategy_name=position.strategy_name,
            entry_time=position.entry_time,
            exit_time=chain.timestamp,
            expiry=position.expiry,
            entry_spot=position.entry_spot,
            exit_spot=chain.spot,
            legs_summary=position.legs_summary(),
            net_credit=position.net_credit,
            gross_pnl=gross_pnl,
            net_pnl=net_pnl,
            pnl_pct=pnl_pct,
            exit_reason=reason,
            costs=total_costs,
            slippage=total_slippage,
            margin=position.margin,
            mae_pct=position.trough_pnl_pct,
            mfe_pct=position.peak_pnl_pct,
        )
        self.trades.append(record)
        return record

    def close_all(
        self,
        chain: ChainSnapshot,
        reason: str = ExitReason.END_OF_BACKTEST,
    ) -> list[TradeRecord]:
        """Close and record all currently open positions at their current marks."""

        return [
            self.close_position(position=pos, chain=chain, reason=reason)
            for pos in list(self.open_positions)
        ]

    def record_snapshot(self, chain: ChainSnapshot) -> None:
        """Append or update the equity curve snapshot for ``chain``."""

        greeks = self.total_greeks
        unrealized = self.unrealized_pnl
        row = {
            "timestamp": chain.timestamp,
            "spot": chain.spot,
            "delta": greeks.delta,
            "gamma": greeks.gamma,
            "theta": greeks.theta,
            "vega": greeks.vega,
            "equity": self.cash + unrealized,
            "cash": self.cash,
            "unrealized_pnl": unrealized,
            "open_positions": len(self.open_positions),
            "used_margin": self.used_margin,
            "margin_utilization": self.margin_utilization,
        }
        timestamps = self.equity_curve["timestamp"]
        if timestamps and timestamps[-1] == chain.timestamp:
            for col, val in row.items():
                self.equity_curve[col][-1] = val
            return
        for col, val in row.items():
            self.equity_curve[col].append(val)


def _ro_prop(attr: str) -> property:
    return property(lambda self: getattr(self._portfolio, attr))


class ReadOnlyAccountView:
    """Read-only wrapper exposing portfolio state to strategy hooks without mutators."""

    __slots__ = ("_pending_legs", "_portfolio", "_strategy_name")

    initial_capital = _ro_prop("initial_capital")
    cash = _ro_prop("cash")
    equity = _ro_prop("equity")
    unrealized_pnl = _ro_prop("unrealized_pnl")
    used_margin = _ro_prop("used_margin")
    available_margin = _ro_prop("available_margin")
    margin_utilization = _ro_prop("margin_utilization")
    total_greeks = _ro_prop("total_greeks")

    def __init__(
        self,
        portfolio: Portfolio,
        strategy_name: str | None = None,
        pending_legs: Sequence[LegRequest] = (),
    ) -> None:
        self._portfolio = portfolio
        self._strategy_name = strategy_name
        self._pending_legs = tuple(pending_legs)

    def __repr__(self) -> str:
        scope = (
            f", strategy_name={self._strategy_name!r}" if self._strategy_name else ""
        )
        return f"ReadOnlyAccountView(equity={self.equity:.2f}{scope})"

    @property
    def open_positions(self) -> tuple[Position, ...]:
        if self._strategy_name is None:
            return tuple(self._portfolio.open_positions)
        return tuple(
            p
            for p in self._portfolio.open_positions
            if p.strategy_name == self._strategy_name
        )

    @property
    def trades(self) -> tuple[TradeRecord, ...]:
        if self._strategy_name is None:
            return tuple(self._portfolio.trades)
        return tuple(
            t for t in self._portfolio.trades if t.strategy_name == self._strategy_name
        )

    def last_entry_date(self, strategy_name: str | None = None) -> date | None:
        target = self._strategy_name if strategy_name is None else strategy_name
        return self._portfolio.last_entry_date(target)

    def max_lots_for_order(
        self,
        legs: Sequence[LegRequest],
        chain: ChainSnapshot,
        *,
        max_lots: int = 10_000,
    ) -> int:
        return self._portfolio.max_lots_for_order(
            legs, chain, max_lots=max_lots, pending_legs=self._pending_legs
        )

    def scoped(
        self,
        strategy_name: str,
        *,
        pending_legs: Sequence[LegRequest] = (),
    ) -> ReadOnlyAccountView:
        return ReadOnlyAccountView(
            self._portfolio, strategy_name=strategy_name, pending_legs=pending_legs
        )
