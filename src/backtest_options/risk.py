"""Risk management, liquidity guards, and position exit rules."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from datetime import date, time

from pydantic import model_validator
from pydantic.dataclasses import dataclass

from .calendar import MarketCalendar
from .models import (
    DEFAULT_RISK_FREE_RATE,
    ChainSnapshot,
    ExitReason,
    Leg,
    LegRequest,
    OptionQuote,
    Position,
)
from .utils.formatting import compact_repr
from .utils.validation import MODEL_CONFIG, NonNegativeInt, NormalizedTime

_STALE_BLOCKED_EXITS = frozenset(
    {ExitReason.PROFIT_TARGET, ExitReason.TRAILING_PROFIT_EXIT}
)


def _is_breached(leg: Leg, ref: float) -> bool:
    """Return True if ``ref`` has reached or crossed ``leg.strike``."""

    match leg.option_type:
        case "CE":
            return ref >= leg.strike
        case "PE":
            return ref <= leg.strike
        case _:
            return False


@dataclass(slots=True, config=MODEL_CONFIG)
class RiskRules:
    """Risk, exit, and fill liquidity rules evaluated against positions and orders."""

    profit_target_pct: float | None = None
    trailing_profit_arm_pct: float | None = None
    trailing_profit_drawback_pct: float | None = None
    stop_loss_pct: float | None = None
    max_loss_amount: float | None = None
    exit_dte: int | None = None
    expiry_exit_time: NormalizedTime = time(15, 20)
    intraday_exit_time: NormalizedTime = None
    market_calendar: MarketCalendar | None = None
    event_flatten_time: NormalizedTime = None
    custom_exit: Callable[[Position, ChainSnapshot], str | None] | None = None
    min_volume: NonNegativeInt = 1
    exit_on_wing_breach: bool = False
    exit_on_short_breach: bool = False
    use_forward_triggers: bool = True
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE

    @model_validator(mode="after")
    def _validate_trailing(self) -> RiskRules:
        arm, drawback = self.trailing_profit_arm_pct, self.trailing_profit_drawback_pct
        if (arm is not None) != (drawback is not None):
            raise ValueError(
                "trailing_profit_arm_pct and trailing_profit_drawback_pct must both be set together"
            )
        if arm is not None and (
            not math.isfinite(arm) or not math.isfinite(drawback) or arm <= 0 or drawback <= 0  # type: ignore[arg-type]
        ):
            raise ValueError(
                "trailing_profit_arm_pct and trailing_profit_drawback_pct must both be > 0"
            )
        return self

    def __repr__(self) -> str:
        return compact_repr(self)

    @property
    def marking_min_volume(self) -> int:
        """Minimum bar volume used when marking positions and computing the implied forward.

        Any traded bar (volume >= 1) counts, or 0 disables the volume check;
        new order entries still require the full ``min_volume``.
        """

        return min(self.min_volume, 1)

    def quote_liquid(self, quote: OptionQuote) -> bool:
        """Return True if ``quote`` has a finite positive price and meets ``min_volume``."""

        return (
            math.isfinite(quote.close)
            and quote.close > 0
            and quote.volume >= self.min_volume
        )

    def legs_liquid(self, legs: Sequence[LegRequest]) -> bool:
        """Return True if all legs have finite positive prices and meet ``min_volume``."""

        return bool(legs) and all(self.quote_liquid(leg.quote) for leg in legs)

    def reference_price(self, chain: ChainSnapshot, expiry: date) -> float:
        """Return the trigger reference price (implied forward or spot) for ``expiry``."""

        return chain.reference_price(
            expiry,
            use_forward=self.use_forward_triggers,
            rate=self.risk_free_rate,
            min_volume=self.marking_min_volume,
        )

    def allows_exit(self, position: Position, reason: str) -> bool:
        """Return True if ``position`` may exit for ``reason`` given current leg staleness."""

        return not (reason in _STALE_BLOCKED_EXITS and position.has_stale_legs)

    def _time_exit(self, dte: int, now: time) -> str | None:
        """Return a time or expiry-based exit reason."""

        if dte < 0:
            return ExitReason.EXPIRED
        if dte == 0 and self.expiry_exit_time and now >= self.expiry_exit_time:
            return ExitReason.EXPIRY_EXIT
        if self.exit_dte is not None and dte <= self.exit_dte:
            return ExitReason.DTE_EXIT
        if self.intraday_exit_time and now >= self.intraday_exit_time:
            return ExitReason.INTRADAY_EXIT

        return None

    def _event_exit(self, as_of: date, now: time) -> str | None:
        """Return an event-flatten exit reason when scheduled on ``as_of``."""

        if self.market_calendar is None:
            return None
        ev = self.market_calendar.flatten_event(as_of)
        if ev is not None and (
            self.event_flatten_time is None or now >= self.event_flatten_time
        ):
            return f"{ExitReason.EVENT_EXIT}:{ev.category}"
        return None

    def _trailing_profit_exit(self, position: Position) -> str | None:
        """Return ``ExitReason.TRAILING_PROFIT_EXIT`` when armed peak PnL retraces by the drawback threshold."""

        if self.trailing_profit_arm_pct is None or self.trailing_profit_drawback_pct is None:
            return None
        if (
            position.peak_pnl_pct >= self.trailing_profit_arm_pct
            and (position.peak_pnl_pct - position.pnl_pct) >= self.trailing_profit_drawback_pct
            and self.allows_exit(position, ExitReason.TRAILING_PROFIT_EXIT)
        ):
            return ExitReason.TRAILING_PROFIT_EXIT
        return None

    def _breach_exit(self, position: Position, chain: ChainSnapshot) -> str | None:
        """Check forward/spot strike-breach exit rules for long wings and short legs."""

        if (
            self.exit_on_wing_breach
            and any(leg.side < 0 for leg in position.legs)
            and any(
                _is_breached(leg, self.reference_price(chain, leg.expiry))
                for leg in position.legs
                if leg.side > 0
            )
        ):
            return ExitReason.WING_BREACH_EXIT

        if (
            self.exit_on_short_breach
            and any(
                _is_breached(leg, self.reference_price(chain, leg.expiry))
                for leg in position.legs
                if leg.side < 0
            )
        ):
            return ExitReason.SHORT_BREACH_EXIT

        return None

    def allows_entry(self, chain: ChainSnapshot, expiry: date) -> bool:
        """Return True if entering a trade expiring on ``expiry`` does not immediately trigger a time or event exit."""

        dte = (expiry - chain.date).days
        now = chain.timestamp.time()

        if self._time_exit(dte, now) is not None:
            return False
        if self._event_exit(chain.date, now) is not None:
            return False
        if (  # noqa: SIM103
            self.market_calendar is not None
            and self.market_calendar.is_paused(chain.date, expiry=expiry) is not None
        ):
            return False
        return True

    def allows_order(self, chain: ChainSnapshot, legs: Sequence[LegRequest]) -> bool:
        """Return True if ``legs`` are liquid and pass entry timing rules on ``chain``."""

        return self.legs_liquid(legs) and self.allows_entry(
            chain, min(leg.quote.expiry for leg in legs)
        )

    def check_exit(self, position: Position, chain: ChainSnapshot) -> str | None:
        """Check time, PnL, trailing profit, breach, and custom exit rules for ``position``.

        Percentage targets and stops evaluate gross ``pnl_pct`` (before friction);
        ``max_loss_amount`` evaluates ``net_pnl`` so entry friction counts toward rupee stops.
        """

        dte = position.dte(chain.date)
        now = chain.timestamp.time()

        if (reason := self._time_exit(dte, now)) is not None:
            return reason
        if (reason := self._event_exit(chain.date, now)) is not None:
            return reason

        pnl_pct = position.pnl_pct
        net_pnl = position.net_pnl

        # Check allows_exit here and in _trailing_profit_exit so stale-blocked
        # profit exits fall through to stop-loss / max-loss instead of masking them.
        if (
            self.profit_target_pct is not None
            and pnl_pct >= self.profit_target_pct
            and self.allows_exit(position, ExitReason.PROFIT_TARGET)
        ):
            return ExitReason.PROFIT_TARGET
        if (reason := self._trailing_profit_exit(position)) is not None:
            return reason
        if self.stop_loss_pct is not None and pnl_pct <= -abs(self.stop_loss_pct):
            return ExitReason.STOP_LOSS
        if self.max_loss_amount is not None and net_pnl <= -abs(self.max_loss_amount):
            return ExitReason.MAX_LOSS
        if (reason := self._breach_exit(position, chain)) is not None:
            return reason
        if self.custom_exit:
            reason = self.custom_exit(position, chain)
            # Check allows_exit here so a stale-blocked custom reason falls through
            # to the strategy's own should_exit hook.
            if reason is not None and self.allows_exit(position, reason):
                return reason

        return None
