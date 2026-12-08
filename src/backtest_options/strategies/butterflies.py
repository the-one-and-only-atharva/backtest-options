"""Butterflies, condors, ratio spreads, and backspreads."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import ClassVar, Literal

from pydantic.dataclasses import dataclass

from ..models import ChainSnapshot, LegRequest
from ..utils.validation import (
    MODEL_CONFIG,
    AbsFloat,
    Direction,
    NegAbsFloat,
    OptionType,
    PositiveInt,
)
from .base import BaseStrategy
from .verticals import TwoLegSpreadBase


def _butterfly_sides(direction: Literal["long", "short"]) -> tuple[int, int]:
    """Return ``(outer_wing_side, inner_body_side)`` for ``direction``."""

    return (+1, -1) if direction == "long" else (-1, +1)


@dataclass(repr=False, config=MODEL_CONFIG)
class _ButterflyBase(BaseStrategy):
    """Symmetric 1:2:1 butterfly base across option types and directions."""

    _option_type: ClassVar[Literal["CE", "PE"]]
    _direction: ClassVar[Literal["long", "short"]]

    wing_width: PositiveInt = 200
    lower_width: PositiveInt | None = None
    upper_width: PositiveInt | None = None
    center_delta: float | None = None
    center_offset: int = 0
    delta_tol: AbsFloat = 0.10

    def _select_butterfly(
        self,
        chain: ChainSnapshot,
        expiry: date,
        *,
        option_type: Literal["CE", "PE"],
        direction: Literal["long", "short"],
        lower_width: int,
        upper_width: int,
        center_delta: float | None,
        center_offset: int,
        delta_tol: float,
    ) -> list[LegRequest]:
        wing_side, body_side = _butterfly_sides(direction)
        center = self._pick_leg(
            chain,
            expiry,
            option_type,
            body_side,
            delta=center_delta,
            strike_offset=center_offset if center_delta is None else None,
            delta_tol=delta_tol,
            lots=2,
        )
        if center is None:
            return []

        anchor = center.quote.strike
        lower = self._pick_leg(
            chain, expiry, option_type, wing_side, strike_offset=-lower_width, anchor_strike=anchor
        )
        upper = self._pick_leg(
            chain, expiry, option_type, wing_side, strike_offset=upper_width, anchor_strike=anchor
        )
        return [lower, center, upper] if lower is not None and upper is not None else []

    def select_legs(self, chain: ChainSnapshot, expiry: date) -> Sequence[LegRequest]:
        return self._select_butterfly(
            chain,
            expiry,
            option_type=self._option_type,
            direction=self._direction,
            lower_width=self.lower_width or self.wing_width,
            upper_width=self.upper_width or self.wing_width,
            center_delta=self.center_delta,
            center_offset=self.center_offset,
            delta_tol=self.delta_tol,
        )


@dataclass(repr=False, config=MODEL_CONFIG)
class LongCallButterfly(_ButterflyBase):
    """Buys 1 lower call, sells 2 center calls, and buys 1 upper call."""

    _option_type = "CE"
    _direction = "long"


@dataclass(repr=False, config=MODEL_CONFIG)
class ShortCallButterfly(_ButterflyBase):
    """Sells 1 lower call, buys 2 center calls, and sells 1 upper call."""

    _option_type = "CE"
    _direction = "short"


@dataclass(repr=False, config=MODEL_CONFIG)
class LongPutButterfly(_ButterflyBase):
    """Buys 1 lower put, sells 2 center puts, and buys 1 upper put."""

    _option_type = "PE"
    _direction = "long"


@dataclass(repr=False, config=MODEL_CONFIG)
class ShortPutButterfly(_ButterflyBase):
    """Sells 1 lower put, buys 2 center puts, and sells 1 upper put."""

    _option_type = "PE"
    _direction = "short"


@dataclass(repr=False, config=MODEL_CONFIG)
class BrokenWingButterfly(BaseStrategy):
    """Asymmetric butterfly with one narrow wing and one wide broken wing."""

    option_type: OptionType = "PE"
    direction: Direction = "long"
    narrow_width: PositiveInt = 100
    wide_width: PositiveInt = 200
    center_delta: float | None = None
    center_offset: int = 0
    delta_tol: AbsFloat = 0.10

    def select_legs(self, chain: ChainSnapshot, expiry: date) -> Sequence[LegRequest]:
        lower_width, upper_width = (
            (self.wide_width, self.narrow_width)
            if self.option_type == "PE"
            else (self.narrow_width, self.wide_width)
        )
        return _ButterflyBase._select_butterfly(
            self,  # type: ignore[arg-type]
            chain,
            expiry,
            option_type=self.option_type,
            direction=self.direction,
            lower_width=lower_width,
            upper_width=upper_width,
            center_delta=self.center_delta,
            center_offset=self.center_offset,
            delta_tol=self.delta_tol,
        )


@dataclass(repr=False, config=MODEL_CONFIG)
class _CondorBase(BaseStrategy):
    """Four-strike all-call or all-put condor base."""

    _option_type: ClassVar[Literal["CE", "PE"]]
    direction: Direction = "long"
    inner_offset: PositiveInt = 100
    wing_width: PositiveInt = 200

    def select_legs(self, chain: ChainSnapshot, expiry: date) -> Sequence[LegRequest]:
        wing_side, body_side = _butterfly_sides(self.direction)
        inner_low = self._pick_leg(
            chain, expiry, self._option_type, body_side, strike_offset=-self.inner_offset
        )
        if inner_low is None:
            return []

        low_strike = inner_low.quote.strike
        outer_low = self._pick_leg(
            chain, expiry, self._option_type, wing_side, strike_offset=-self.wing_width, anchor_strike=low_strike
        )
        inner_high = self._pick_leg(
            chain, expiry, self._option_type, body_side, strike_offset=2 * self.inner_offset, anchor_strike=low_strike
        )
        if outer_low is None or inner_high is None:
            return []

        outer_high = self._pick_leg(
            chain, expiry, self._option_type, wing_side, strike_offset=self.wing_width, anchor_strike=inner_high.quote.strike
        )
        return [outer_low, inner_low, inner_high, outer_high] if outer_high is not None else []


@dataclass(repr=False, config=MODEL_CONFIG)
class CallCondor(_CondorBase):
    """Four-strike all-call condor with a wider flat profit plateau than a butterfly."""

    _option_type = "CE"


@dataclass(repr=False, config=MODEL_CONFIG)
class PutCondor(_CondorBase):
    """Four-strike all-put condor with a wider flat profit plateau than a butterfly."""

    _option_type = "PE"


@dataclass(repr=False, config=MODEL_CONFIG)
class CallRatioSpread(TwoLegSpreadBase):
    """Buys ``long_lots`` lower calls and sells ``short_lots`` higher calls."""

    _option_type = "CE"
    _anchor_side = +1

    long_delta: AbsFloat | None = 0.50
    short_delta: AbsFloat | None = 0.25
    long_lots: PositiveInt = 1
    short_lots: PositiveInt = 2


@dataclass(repr=False, config=MODEL_CONFIG)
class PutRatioSpread(TwoLegSpreadBase):
    """Buys ``long_lots`` higher puts and sells ``short_lots`` lower puts."""

    _option_type = "PE"
    _anchor_side = +1

    long_delta: NegAbsFloat | None = -0.50
    short_delta: NegAbsFloat | None = -0.25
    long_lots: PositiveInt = 1
    short_lots: PositiveInt = 2


@dataclass(repr=False, config=MODEL_CONFIG)
class CallBackspread(TwoLegSpreadBase):
    """Sells ``short_lots`` lower calls and buys ``long_lots`` higher calls."""

    _option_type = "CE"
    _anchor_side = -1

    short_delta: AbsFloat | None = 0.50
    long_delta: AbsFloat | None = 0.25
    short_lots: PositiveInt = 1
    long_lots: PositiveInt = 2


@dataclass(repr=False, config=MODEL_CONFIG)
class PutBackspread(TwoLegSpreadBase):
    """Sells ``short_lots`` higher puts and buys ``long_lots`` lower puts."""

    _option_type = "PE"
    _anchor_side = -1

    short_delta: NegAbsFloat | None = -0.50
    long_delta: NegAbsFloat | None = -0.25
    short_lots: PositiveInt = 1
    long_lots: PositiveInt = 2
