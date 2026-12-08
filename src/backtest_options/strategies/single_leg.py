"""Single-leg option primitives reused across multi-leg strategies."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import field
from datetime import date
from typing import ClassVar, Literal

from pydantic.dataclasses import dataclass

from ..models import ChainSnapshot, LegRequest
from ..utils.validation import MODEL_CONFIG, AbsFloat, OptionType, PositiveInt
from .base import BaseStrategy


@dataclass(repr=False, config=MODEL_CONFIG)
class SingleLegStrategy(BaseStrategy):
    """Base strategy selecting one call or put leg by ``delta`` or ``strike_offset``."""

    option_type: OptionType = "CE"
    side: Literal[1, -1] = +1
    delta: float | None = None
    strike_offset: int | None = None
    delta_tol: AbsFloat = 0.10
    leg_lots: PositiveInt = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.delta is not None:
            self.delta = abs(self.delta) if self.option_type == "CE" else -abs(self.delta)

    def select_leg(
        self,
        chain: ChainSnapshot,
        expiry: date,
        *,
        anchor_strike: int | None = None,
    ) -> LegRequest | None:
        """Select a single ``LegRequest`` on ``expiry`` using delta or strike offset."""

        return self._pick_leg(
            chain,
            expiry,
            self.option_type,
            self.side,
            delta=self.delta,
            strike_offset=self.strike_offset,
            anchor_strike=anchor_strike,
            delta_tol=self.delta_tol,
            lots=self.leg_lots,
        )

    def select_legs(self, chain: ChainSnapshot, expiry: date) -> Sequence[LegRequest]:
        """Return a 1-element leg list when the target contract is available."""

        leg = self.select_leg(chain, expiry)
        return [leg] if leg is not None else ()


@dataclass(repr=False, config=MODEL_CONFIG)
class _FixedSingleLeg(SingleLegStrategy):
    """Template for single-option strategies with fixed ``option_type`` and ``side``."""

    _option_type: ClassVar[Literal["CE", "PE"]]
    _side: ClassVar[int]
    option_type: OptionType = field(init=False, default="CE")
    side: Literal[1, -1] = field(init=False, default=+1)

    def __post_init__(self) -> None:
        self.option_type = self._option_type
        self.side = self._side  # type: ignore[assignment]
        super().__post_init__()


@dataclass(repr=False, config=MODEL_CONFIG)
class LongCall(_FixedSingleLeg):
    """Buys a call option; max loss is the premium paid and upside is uncapped."""

    _option_type = "CE"
    _side = +1


@dataclass(repr=False, config=MODEL_CONFIG)
class ShortCall(_FixedSingleLeg):
    """Sells a call option; profit is capped at the credit received."""

    _option_type = "CE"
    _side = -1


@dataclass(repr=False, config=MODEL_CONFIG)
class LongPut(_FixedSingleLeg):
    """Buys a put option; max loss is the premium paid."""

    _option_type = "PE"
    _side = +1


@dataclass(repr=False, config=MODEL_CONFIG)
class ShortPut(_FixedSingleLeg):
    """Sells a put option; profit is capped at the credit received."""

    _option_type = "PE"
    _side = -1
