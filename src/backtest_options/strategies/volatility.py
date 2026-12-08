"""Volatility and range-bound multi-leg strategies."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import field
from datetime import date
from typing import ClassVar, Literal

from pydantic import model_validator
from pydantic.dataclasses import dataclass

from ..models import ChainSnapshot, LegRequest
from ..utils.validation import MODEL_CONFIG, AbsFloat, AbsInt, NegAbsFloat
from .base import BaseStrategy


@dataclass(repr=False, config=MODEL_CONFIG)
class _StraddleBase(BaseStrategy):
    """Same-strike ATM straddle base (long or short)."""

    _side: ClassVar[int]

    def select_legs(self, chain: ChainSnapshot, expiry: date) -> Sequence[LegRequest]:
        call_leg = self._pick_leg(chain, expiry, "CE", self._side)
        if call_leg is None:
            return ()
        put_leg = self._pick_leg(
            chain, expiry, "PE", self._side, strike_offset=0, anchor_strike=call_leg.quote.strike
        )
        return [call_leg, put_leg] if put_leg is not None else ()


@dataclass(repr=False, config=MODEL_CONFIG)
class LongStraddle(_StraddleBase):
    """Buys an ATM call and ATM put at the same strike."""

    _side = +1


@dataclass(repr=False, config=MODEL_CONFIG)
class ShortStraddle(_StraddleBase):
    """Sells a forward-ATM (default) or spot-ATM call and put at the chosen expiry."""

    _side = -1


@dataclass(repr=False, config=MODEL_CONFIG)
class _StrangleBase(BaseStrategy):
    """Delta-selected OTM strangle base (long or short)."""

    _side: ClassVar[int]
    call_delta: AbsFloat = 0.16
    put_delta: NegAbsFloat = -0.16
    delta_tol: AbsFloat = 0.10

    def select_legs(self, chain: ChainSnapshot, expiry: date) -> Sequence[LegRequest]:
        otm_call = self._pick_leg(
            chain, expiry, "CE", self._side, delta=self.call_delta, delta_tol=self.delta_tol
        )
        otm_put = self._pick_leg(
            chain, expiry, "PE", self._side, delta=self.put_delta, delta_tol=self.delta_tol
        )
        if otm_call is None or otm_put is None or otm_put.quote.strike >= otm_call.quote.strike:
            return ()
        return [otm_call, otm_put]


@dataclass(repr=False, config=MODEL_CONFIG)
class LongStrangle(_StrangleBase):
    """Buys an OTM call and an OTM put selected by delta."""

    _side = +1


@dataclass(repr=False, config=MODEL_CONFIG)
class ShortStrangle(_StrangleBase):
    """Sells an OTM call and OTM put selected by target delta at the chosen expiry."""

    _side = -1


class _DualSpreadCondorBase(BaseStrategy):
    """Combines a put spread and a call spread into a 4-leg condor."""

    _anchor_side: ClassVar[int]
    _wing_side: ClassVar[int]
    put_delta: NegAbsFloat
    call_delta: AbsFloat
    wing_width: AbsInt | None
    put_wing_delta: NegAbsFloat | None
    call_wing_delta: AbsFloat | None
    delta_tol: AbsFloat

    def select_legs(self, chain: ChainSnapshot, expiry: date) -> Sequence[LegRequest]:
        put_legs = self._pick_spread(
            chain,
            expiry,
            "PE",
            self._anchor_side,
            self._wing_side,
            anchor_delta=self.put_delta,
            wing_delta=self.put_wing_delta,
            wing_width=self.wing_width,
            expect_wing_above=False,
            delta_tol=self.delta_tol,
        )
        call_legs = self._pick_spread(
            chain,
            expiry,
            "CE",
            self._anchor_side,
            self._wing_side,
            anchor_delta=self.call_delta,
            wing_delta=self.call_wing_delta,
            wing_width=self.wing_width,
            expect_wing_above=True,
            delta_tol=self.delta_tol,
        )
        if not put_legs or not call_legs or put_legs[0].quote.strike >= call_legs[0].quote.strike:
            return ()
        return [*put_legs, *call_legs]


@dataclass(repr=False, config=MODEL_CONFIG)
class IronCondor(_DualSpreadCondorBase):
    """Defined-risk neutral credit strategy combining a bull put spread and a bear call spread."""

    _anchor_side = -1
    _wing_side = +1

    put_delta: NegAbsFloat = -0.16
    call_delta: AbsFloat = 0.16
    wing_width: AbsInt | None = None
    put_wing_delta: NegAbsFloat | None = -0.05
    call_wing_delta: AbsFloat | None = 0.05
    delta_tol: AbsFloat = 0.10
    min_credit: float | None = field(default=0.0, kw_only=True)


@dataclass(repr=False, config=MODEL_CONFIG)
class ReverseIronCondor(_DualSpreadCondorBase):
    """Defined-risk breakout debit strategy combining a bear put spread and a bull call spread."""

    _anchor_side = +1
    _wing_side = -1

    put_delta: NegAbsFloat = -0.25
    call_delta: AbsFloat = 0.25
    wing_width: AbsInt | None = None
    put_wing_delta: NegAbsFloat | None = -0.10
    call_wing_delta: AbsFloat | None = 0.10
    delta_tol: AbsFloat = 0.10
    max_debit: float | None = field(default=None, kw_only=True)


@dataclass(repr=False, config=MODEL_CONFIG)
class _IronButterflyBase(BaseStrategy):
    """ATM straddle plus protective wings for IronButterfly variants."""

    _body_side: ClassVar[int]
    _wing_side: ClassVar[int]
    wing_width: AbsInt | None = 200
    wing_delta: AbsFloat | None = None
    delta_tol: AbsFloat = 0.10

    @model_validator(mode="after")
    def _require_wing(self) -> _IronButterflyBase:
        if self.wing_width is None and self.wing_delta is None:
            raise ValueError(f"{type(self).__name__} requires either wing_width or wing_delta")
        return self

    def select_legs(self, chain: ChainSnapshot, expiry: date) -> Sequence[LegRequest]:
        call_body = self._pick_leg(chain, expiry, "CE", self._body_side)
        if call_body is None:
            return ()
        center_strike = call_body.quote.strike
        put_body = self._pick_leg(
            chain, expiry, "PE", self._body_side, strike_offset=0, anchor_strike=center_strike
        )
        if put_body is None:
            return ()

        if self.wing_delta is not None:
            call_wing = self._pick_leg(
                chain, expiry, "CE", self._wing_side, delta=self.wing_delta, delta_tol=self.delta_tol
            )
            put_wing = self._pick_leg(
                chain, expiry, "PE", self._wing_side, delta=-self.wing_delta, delta_tol=self.delta_tol
            )
        else:
            assert self.wing_width is not None
            call_wing = self._pick_leg(
                chain,
                expiry,
                "CE",
                self._wing_side,
                strike_offset=self.wing_width,
                anchor_strike=center_strike,
            )
            put_wing = self._pick_leg(
                chain,
                expiry,
                "PE",
                self._wing_side,
                strike_offset=-self.wing_width,
                anchor_strike=center_strike,
            )
        if (
            call_wing is None
            or put_wing is None
            or put_wing.quote.strike >= center_strike
            or call_wing.quote.strike <= center_strike
        ):
            return ()
        return [call_body, put_body, call_wing, put_wing]


@dataclass(repr=False, config=MODEL_CONFIG)
class IronButterfly(_IronButterflyBase):
    """Defined-risk neutral credit trade selling an ATM straddle and buying OTM wings."""

    _body_side = -1
    _wing_side = +1
    min_credit: float | None = field(default=0.0, kw_only=True)


@dataclass(repr=False, config=MODEL_CONFIG)
class ReverseIronButterfly(_IronButterflyBase):
    """Defined-risk breakout trade buying an ATM straddle and selling OTM wings."""

    _body_side = +1
    _wing_side = -1
    max_debit: float | None = field(default=None, kw_only=True)


@dataclass(repr=False, config=MODEL_CONFIG)
class _JadeLizardBase(BaseStrategy):
    """Naked short option paired with an opposite-side credit spread."""

    _naked_type: ClassVar[Literal["CE", "PE"]]
    _wing_delta_attr: ClassVar[str]

    put_delta: NegAbsFloat = -0.25
    call_delta: AbsFloat = 0.25
    wing_width: AbsInt | None = None
    delta_tol: AbsFloat = 0.10
    min_credit: float | None = field(default=0.0, kw_only=True)

    def select_legs(self, chain: ChainSnapshot, expiry: date) -> Sequence[LegRequest]:
        is_pe_naked = self._naked_type == "PE"
        naked_delta, spread_type, spread_delta = (
            (self.put_delta, "CE", self.call_delta)
            if is_pe_naked
            else (self.call_delta, "PE", self.put_delta)
        )
        naked = self._pick_leg(
            chain, expiry, self._naked_type, -1, delta=naked_delta, delta_tol=self.delta_tol
        )
        spread = self._pick_spread(
            chain,
            expiry,
            spread_type,
            -1,
            +1,
            anchor_delta=spread_delta,
            wing_delta=getattr(self, self._wing_delta_attr),
            wing_width=self.wing_width,
            expect_wing_above=is_pe_naked,
            delta_tol=self.delta_tol,
        )
        if naked is None or not spread:
            return ()
        put_strike, call_strike = (
            (naked.quote.strike, spread[0].quote.strike)
            if is_pe_naked
            else (spread[0].quote.strike, naked.quote.strike)
        )
        return [naked, *spread] if put_strike < call_strike else ()


@dataclass(repr=False, config=MODEL_CONFIG)
class JadeLizard(_JadeLizardBase):
    """Bullish-to-neutral credit trade pairing a short OTM put with a bear call spread."""

    _naked_type = "PE"
    _wing_delta_attr = "call_wing_delta"

    call_wing_delta: AbsFloat | None = 0.10


@dataclass(repr=False, config=MODEL_CONFIG)
class ReverseJadeLizard(_JadeLizardBase):
    """Bearish-to-neutral credit trade pairing a short OTM call with a bull put spread."""

    _naked_type = "CE"
    _wing_delta_attr = "put_wing_delta"

    put_wing_delta: NegAbsFloat | None = -0.10
