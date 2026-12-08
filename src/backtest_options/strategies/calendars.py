"""Multi-expiry calendar, diagonal, and double-calendar strategies."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import field
from datetime import date
from typing import ClassVar, Literal

from pydantic.dataclasses import dataclass

from ..models import ChainSnapshot, LegRequest, OrderRequest
from ..protocols import AccountView
from ..utils.validation import (
    MODEL_CONFIG,
    AbsFloat,
    Direction,
    ExpiryCycleType,
    OptionType,
)
from .base import BaseStrategy


def _calendar_sides(direction: Literal["long", "short"]) -> tuple[int, int]:
    """Return ``(near_side, far_side)`` for a calendar or diagonal spread."""

    return (-1, +1) if direction == "long" else (+1, -1)


@dataclass(repr=False, config=MODEL_CONFIG)
class _MultiExpiryBase(BaseStrategy):
    """Expiry pair selection and scheduling for calendar and diagonal strategies."""

    _EXCLUDED_BASE_PARAMS: ClassVar[frozenset[str]] = frozenset({"target_dte"})
    direction: Direction = "long"
    near_target_dte: int = 7
    far_target_dte: int = 30
    near_cycle: ExpiryCycleType = "ANY"
    far_cycle: ExpiryCycleType = "ANY"
    delta_tol: AbsFloat = 0.10
    max_dte: int = field(default=60, kw_only=True)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.target_dte = self.near_target_dte

    @abstractmethod
    def select_expiry_pair_legs(
        self, chain: ChainSnapshot, near_expiry: date, far_expiry: date
    ) -> Sequence[LegRequest]:
        """Select legs given resolved ``near_expiry`` and ``far_expiry``."""

    def _far_expiry(self, chain: ChainSnapshot, near_expiry: date) -> date | None:
        return chain.nearest_expiry(
            target_dte=self.far_target_dte,
            min_dte=(near_expiry - chain.date).days + 1,
            max_dte=self.max_dte,
            cycle=self.far_cycle,
        )

    def select_legs(self, chain: ChainSnapshot, expiry: date) -> Sequence[LegRequest]:
        far_expiry = self._far_expiry(chain, expiry)
        return self.select_expiry_pair_legs(chain, expiry, far_expiry) if far_expiry else ()

    def on_tick(
        self, chain: ChainSnapshot, portfolio: AccountView
    ) -> Sequence[OrderRequest]:
        if not self._can_enter(chain, portfolio):
            return ()

        near_expiry = chain.nearest_expiry(
            target_dte=self.near_target_dte,
            min_dte=self.min_dte,
            max_dte=self.max_dte,
            cycle=self.near_cycle,
        )
        if near_expiry is None:
            return ()

        far_expiry = self._far_expiry(chain, near_expiry)
        if far_expiry is None:
            return ()

        legs = self.select_expiry_pair_legs(chain, near_expiry, far_expiry)
        return self._finalize_order(legs, chain, portfolio) if legs else ()


@dataclass(repr=False, config=MODEL_CONFIG)
class CalendarSpread(_MultiExpiryBase):
    """Time spread trading the same strike across a near expiry and a far expiry."""

    option_type: OptionType = "CE"
    strike_offset: int = 0
    delta: float | None = None

    def select_calendar_legs(
        self, chain: ChainSnapshot, near_expiry: date, far_expiry: date
    ) -> Sequence[LegRequest]:
        """Select matched-strike legs across ``near_expiry`` and ``far_expiry``."""

        near_side, far_side = _calendar_sides(self.direction)
        near_leg = self._pick_leg(
            chain,
            near_expiry,
            self.option_type,
            near_side,
            delta=self.delta,
            strike_offset=self.strike_offset if self.delta is None else None,
            delta_tol=self.delta_tol,
        )
        if near_leg is None:
            return ()
        far_leg = self._pick_leg(
            chain,
            far_expiry,
            self.option_type,
            far_side,
            strike_offset=0,
            anchor_strike=near_leg.quote.strike,
        )
        return [near_leg, far_leg] if far_leg is not None else ()

    select_expiry_pair_legs = select_calendar_legs


@dataclass(repr=False, config=MODEL_CONFIG)
class DiagonalSpread(_MultiExpiryBase):
    """Diagonal spread trading distinct strikes or deltas across two expiries."""

    option_type: OptionType = "CE"
    near_delta: float | None = 0.25
    far_delta: float | None = 0.50
    near_offset: int | None = None
    far_offset: int | None = None

    def select_diagonal_legs(
        self, chain: ChainSnapshot, near_expiry: date, far_expiry: date
    ) -> Sequence[LegRequest]:
        """Select near and far legs across ``near_expiry`` and ``far_expiry``."""

        near_side, far_side = _calendar_sides(self.direction)
        near_leg = self._pick_leg(
            chain,
            near_expiry,
            self.option_type,
            near_side,
            strike_offset=self.near_offset,
            delta=None if self.near_offset is not None else self.near_delta,
            delta_tol=self.delta_tol,
        )
        far_leg = self._pick_leg(
            chain,
            far_expiry,
            self.option_type,
            far_side,
            strike_offset=self.far_offset,
            delta=None if self.far_offset is not None else self.far_delta,
            delta_tol=self.delta_tol,
        )
        return [near_leg, far_leg] if near_leg is not None and far_leg is not None else ()

    select_expiry_pair_legs = select_diagonal_legs


@dataclass(repr=False, config=MODEL_CONFIG)
class DoubleCalendar(_MultiExpiryBase):
    """Neutral calendar trade pairing a put calendar spread and a call calendar spread."""

    put_offset: int = -200
    call_offset: int = 200
    put_delta: float | None = None
    call_delta: float | None = None

    def select_double_legs(
        self, chain: ChainSnapshot, near_expiry: date, far_expiry: date
    ) -> Sequence[LegRequest]:
        """Select put and call calendar legs across ``near_expiry`` and ``far_expiry``."""

        near_side, far_side = _calendar_sides(self.direction)
        put_near = self._pick_leg(
            chain,
            near_expiry,
            "PE",
            near_side,
            delta=self.put_delta,
            strike_offset=self.put_offset if self.put_delta is None else None,
            delta_tol=self.delta_tol,
        )
        call_near = self._pick_leg(
            chain,
            near_expiry,
            "CE",
            near_side,
            delta=self.call_delta,
            strike_offset=self.call_offset if self.call_delta is None else None,
            delta_tol=self.delta_tol,
        )
        if put_near is None or call_near is None or put_near.quote.strike > call_near.quote.strike:
            return ()

        put_far = self._pick_leg(
            chain, far_expiry, "PE", far_side, strike_offset=0, anchor_strike=put_near.quote.strike
        )
        call_far = self._pick_leg(
            chain, far_expiry, "CE", far_side, strike_offset=0, anchor_strike=call_near.quote.strike
        )
        if put_far is None or call_far is None:
            return ()
        return [put_near, put_far, call_near, call_far]

    select_expiry_pair_legs = select_double_legs
