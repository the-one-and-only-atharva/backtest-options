"""Vertical spreads, synthetics, and risk reversals built from base leg selectors."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import field
from datetime import date
from typing import Annotated, ClassVar, Literal

from pydantic import BeforeValidator
from pydantic.dataclasses import dataclass

from ..models import ChainSnapshot, LegRequest
from ..utils.validation import MODEL_CONFIG, AbsFloat, AbsInt, NegAbsFloat
from .base import BaseStrategy


@dataclass(repr=False, config=MODEL_CONFIG)
class TwoLegSpreadBase(BaseStrategy):
    """Shared base for 2-leg vertical and ratio spreads."""

    _option_type: ClassVar[Literal["CE", "PE"]]
    _anchor_side: ClassVar[int]

    wing_width: AbsInt | None = field(default=None, kw_only=True)
    delta_tol: AbsFloat = field(default=0.10, kw_only=True)

    def select_legs(self, chain: ChainSnapshot, expiry: date) -> Sequence[LegRequest]:
        """Select an anchor leg and wing leg ordered by strike."""

        anchor_attr, wing_attr = (
            ("long_delta", "short_delta") if self._anchor_side > 0 else ("short_delta", "long_delta")
        )
        if hasattr(self, "long_lots"):
            anchor_lots, wing_lots = (
                (self.long_lots, self.short_lots)
                if self._anchor_side > 0
                else (self.short_lots, self.long_lots)
            )
        else:
            anchor_lots = wing_lots = 1
        return self._pick_spread(
            chain,
            expiry,
            self._option_type,
            self._anchor_side,
            -self._anchor_side,
            anchor_delta=getattr(self, anchor_attr),
            wing_delta=getattr(self, wing_attr),
            wing_width=self.wing_width,
            expect_wing_above=self._option_type == "CE",
            delta_tol=self.delta_tol,
            anchor_lots=anchor_lots,
            wing_lots=wing_lots,
        )


@dataclass(repr=False, config=MODEL_CONFIG)
class BullCallSpread(TwoLegSpreadBase):
    """Bullish call debit spread: buys a lower call and sells a higher call."""

    _option_type = "CE"
    _anchor_side = +1

    long_delta: AbsFloat | None = 0.50
    short_delta: AbsFloat | None = 0.25
    max_debit: float | None = field(default=None, kw_only=True)


@dataclass(repr=False, config=MODEL_CONFIG)
class BearCallSpread(TwoLegSpreadBase):
    """Bearish or neutral call credit spread: sells a lower call and buys a higher call."""

    _option_type = "CE"
    _anchor_side = -1

    short_delta: AbsFloat = 0.25
    long_delta: AbsFloat | None = 0.10
    min_credit: float | None = field(default=0.0, kw_only=True)


@dataclass(repr=False, config=MODEL_CONFIG)
class BullPutSpread(TwoLegSpreadBase):
    """Bullish or neutral put credit spread: sells a higher put and buys a lower put."""

    _option_type = "PE"
    _anchor_side = -1

    short_delta: NegAbsFloat = -0.25
    long_delta: NegAbsFloat | None = -0.10
    min_credit: float | None = field(default=0.0, kw_only=True)


@dataclass(repr=False, config=MODEL_CONFIG)
class BearPutSpread(TwoLegSpreadBase):
    """Bearish put debit spread: buys a higher put and sells a lower put."""

    _option_type = "PE"
    _anchor_side = +1

    long_delta: NegAbsFloat | None = -0.50
    short_delta: NegAbsFloat | None = -0.25
    max_debit: float | None = field(default=None, kw_only=True)


CallDebitSpread = BullCallSpread
CallCreditSpread = BearCallSpread
PutVertical = BullPutSpread
PutCreditSpread = BullPutSpread
PutDebitSpread = BearPutSpread


@dataclass(repr=False, config=MODEL_CONFIG)
class _SyntheticBase(BaseStrategy):
    """Same-strike call and put pair for synthetic futures exposure."""

    _call_side: ClassVar[int]
    _put_side: ClassVar[int]
    strike_offset: int = 0

    def select_legs(self, chain: ChainSnapshot, expiry: date) -> Sequence[LegRequest]:
        call_leg = self._pick_leg(
            chain, expiry, "CE", self._call_side, strike_offset=self.strike_offset
        )
        if call_leg is None:
            return ()
        put_leg = self._pick_leg(
            chain, expiry, "PE", self._put_side, strike_offset=0, anchor_strike=call_leg.quote.strike
        )
        return [call_leg, put_leg] if put_leg is not None else ()


@dataclass(repr=False, config=MODEL_CONFIG)
class SyntheticLong(_SyntheticBase):
    """Bullish synthetic futures position: buys a call and sells a put at the same strike."""

    _call_side = +1
    _put_side = -1


@dataclass(repr=False, config=MODEL_CONFIG)
class SyntheticShort(_SyntheticBase):
    """Bearish synthetic futures position: sells a call and buys a put at the same strike."""

    _call_side = -1
    _put_side = +1


@dataclass(repr=False, config=MODEL_CONFIG)
class RiskReversal(BaseStrategy):
    """Directional skew spread pairing an OTM long option with an OTM short option."""

    direction: Annotated[Literal["bullish", "bearish"], BeforeValidator(lambda v: str(v).lower())] = "bullish"
    call_delta: AbsFloat = 0.25
    put_delta: NegAbsFloat = -0.25
    delta_tol: AbsFloat = 0.10

    def select_legs(self, chain: ChainSnapshot, expiry: date) -> Sequence[LegRequest]:
        call_side, put_side = (+1, -1) if self.direction == "bullish" else (-1, +1)
        call_leg = self._pick_leg(
            chain, expiry, "CE", call_side, delta=self.call_delta, delta_tol=self.delta_tol
        )
        put_leg = self._pick_leg(
            chain, expiry, "PE", put_side, delta=self.put_delta, delta_tol=self.delta_tol
        )
        if call_leg is None or put_leg is None or put_leg.quote.strike > call_leg.quote.strike:
            return ()
        return [call_leg, put_leg]
