"""Portfolio margin state, capital utilization limits, and lot sizing."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import field
from datetime import date

from pydantic.dataclasses import dataclass

from ..models import Leg, LegRequest
from ..utils.formatting import compact_repr
from ..utils.validation import MODEL_CONFIG, ExecutionOrderType, UnitIntervalFloat
from .model import (
    EWMAVolatilityTracker,
    ExecutionOrder,
    MarginBreakdown,
    MarginLeg,
    NSEMarginModel,
)

_DEFAULT_MARGIN_MODEL = NSEMarginModel()


@dataclass(config=MODEL_CONFIG)
class MarginManager:
    """Tracks portfolio margin, EWMA volatility, and capital utilization limits."""

    model: NSEMarginModel | None = _DEFAULT_MARGIN_MODEL
    max_capital_util: UnitIntervalFloat = field(default=0.80, kw_only=True)
    max_capital_per_trade: UnitIntervalFloat | None = field(default=None, kw_only=True)
    execution_order: ExecutionOrderType = field(default="buy_first", kw_only=True)
    track_ewma_vol: bool = field(default=True, kw_only=True)
    vol_tracker: EWMAVolatilityTracker | None = field(init=False, repr=False, default=None)
    breakdown: MarginBreakdown = field(init=False, repr=False, default_factory=MarginBreakdown)

    def __post_init__(self) -> None:
        if self.model is None:
            self.model = NSEMarginModel()
        if self.track_ewma_vol:
            self.vol_tracker = EWMAVolatilityTracker()

    def __repr__(self) -> str:
        return compact_repr(self)

    @property
    def used_margin(self) -> float:
        """Current maintenance margin in INR."""

        return self.breakdown.total

    def update_volatility(self, as_of: date, spot: float) -> None:
        """Feed ``spot`` on ``as_of`` to the EWMA volatility tracker when enabled."""

        if self.vol_tracker is not None:
            self.vol_tracker.update(as_of, spot)

    def available(self, equity: float) -> float:
        """Margin headroom remaining under ``max_capital_util``."""

        return max(0.0, equity * self.max_capital_util - self.used_margin)

    def utilization(self, equity: float) -> float:
        """Fraction of ``equity`` currently committed to maintenance margin."""

        if self.used_margin <= 0.0:
            return 0.0
        if equity <= 0.0:
            return math.inf
        return self.used_margin / equity

    def is_margin_call(self, equity: float, has_open_positions: bool) -> bool:
        """Return True if live maintenance margin exceeds ``equity`` on open positions."""

        return has_open_positions and (equity <= 0.0 or self.used_margin > equity)

    def _portfolio_margin(
        self, legs: Sequence[Leg], spot: float, as_of: date
    ) -> MarginBreakdown:
        return self.model.portfolio_margin(
            [MarginLeg.from_leg(leg) for leg in legs],
            spot,
            as_of,
            vol_tracker=self.vol_tracker,
        )

    def _order_margin(
        self,
        existing_legs: Sequence[Leg],
        new_legs: Sequence[Leg],
        spot: float,
        as_of: date,
    ) -> MarginBreakdown:
        return self.model.order_margin(
            [MarginLeg.from_leg(leg) for leg in existing_legs],
            [MarginLeg.from_leg(leg) for leg in new_legs],
            spot,
            as_of,
            execution_order=self.execution_order,
            vol_tracker=self.vol_tracker,
        )

    def commit(self, breakdown: MarginBreakdown) -> None:
        """Store maintenance margin state after an accepted order or adjustment."""

        self.breakdown = MarginBreakdown(
            span=breakdown.span,
            exposure=breakdown.exposure,
            total=breakdown.total,
            buy_premium=0.0,
            upfront=breakdown.total,
            benefit=breakdown.benefit,
        )

    def refresh(
        self, open_legs: Sequence[Leg], spot: float, as_of: date
    ) -> MarginBreakdown:
        """Recompute maintenance margin for ``open_legs`` and update stored state."""

        if not open_legs:
            self.breakdown = MarginBreakdown()
            return self.breakdown

        self.breakdown = self._portfolio_margin(open_legs, spot, as_of)
        return self.breakdown

    def position_margin(self, legs: Sequence[Leg], spot: float, as_of: date) -> float:
        """Compute standalone maintenance margin for one position's ``legs``."""

        return self._portfolio_margin(legs, spot, as_of).total

    def check_order(
        self,
        existing_legs: Sequence[Leg],
        new_legs: Sequence[Leg],
        spot: float,
        as_of: date,
        equity: float,
        *,
        entry_friction: float = 0.0,
    ) -> tuple[MarginBreakdown, float] | None:
        """Check an order against capital limits; return ``(new_breakdown, trade_margin)`` or None."""

        if equity <= 0.0 or not new_legs:
            return None

        order_margin = self._order_margin(existing_legs, new_legs, spot, as_of)
        if (order_margin.upfront + entry_friction) > equity * self.max_capital_util:
            return None

        trade_margin = (
            order_margin
            if not existing_legs
            else self._order_margin((), new_legs, spot, as_of)
        )
        if (
            self.max_capital_per_trade is not None
            and (trade_margin.upfront + entry_friction)
            > equity * self.max_capital_per_trade
        ):
            return None

        return order_margin, trade_margin.total

    def check_adjustment(
        self,
        existing_legs: Sequence[Leg],
        new_legs: Sequence[Leg],
        spot: float,
        as_of: date,
        equity: float,
        *,
        entry_friction: float = 0.0,
    ) -> MarginBreakdown | None:
        """Check an adjustment order; risk-reducing changes stay allowed within total equity."""

        if equity <= 0.0 or (not existing_legs and not new_legs):
            return None

        adjustment_margin = (
            self._order_margin(existing_legs, new_legs, spot, as_of)
            if new_legs
            else self._portfolio_margin(existing_legs, spot, as_of)
        )
        reduces_risk = (
            adjustment_margin.total < self.used_margin
            and (
                adjustment_margin.total
                + adjustment_margin.buy_premium
                + entry_friction
            )
            <= equity
        )
        if (
            not reduces_risk
            and (adjustment_margin.upfront + entry_friction)
            > equity * self.max_capital_util
        ):
            return None

        return adjustment_margin

    def max_lots(
        self,
        existing_legs: Sequence[Leg],
        base_requests: Sequence[LegRequest],
        spot: float,
        as_of: date,
        equity: float,
        *,
        build_legs: Callable[[Sequence[LegRequest]], list[Leg]],
        friction_for: Callable[[Sequence[Leg]], float],
        max_lots: int = 10_000,
    ) -> int:
        """Compute the largest integer lot multiplier for ``base_requests`` allowed by caps."""

        if not base_requests or max_lots < 1 or equity <= 0.0:
            return 0

        def _fits(k: int) -> bool:
            scaled = [req.with_lots_multiplied(k) for req in base_requests]
            legs = build_legs(scaled)
            friction = friction_for(legs)
            return (
                self.check_order(
                    existing_legs,
                    legs,
                    spot,
                    as_of,
                    equity,
                    entry_friction=friction,
                )
                is not None
            )

        legs_1 = build_legs(base_requests)
        friction_1 = friction_for(legs_1)
        checked_1 = self.check_order(
            existing_legs,
            legs_1,
            spot,
            as_of,
            equity,
            entry_friction=friction_1,
        )
        if checked_1 is None:
            return 0
        if max_lots == 1:
            return 1

        if not existing_legs:
            unit_upfront = checked_1[0].upfront + friction_1
            cap = equity * self.max_capital_util
            if self.max_capital_per_trade is not None:
                cap = min(cap, equity * self.max_capital_per_trade)
            if unit_upfront > 0.0:
                k_est = max(1, min(max_lots, int(cap // unit_upfront)))
                if _fits(k_est):
                    while k_est < max_lots and _fits(k_est + 1):
                        k_est += 1
                    return k_est
                lo, hi = 1, k_est - 1
            else:
                lo, hi = 1, max_lots
        else:
            lo = 1
            hi = 2
            while hi <= max_lots and _fits(hi):
                lo = hi
                hi *= 2
            hi = min(hi - 1, max_lots)

        while lo < hi:
            mid = (lo + hi + 1) // 2
            if _fits(mid):
                lo = mid
            else:
                hi = mid - 1
        return lo
