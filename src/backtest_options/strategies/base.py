"""Base strategy classes, CompositeStrategy, and StrategyBook."""

from __future__ import annotations

import dataclasses
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import field
from datetime import date
from typing import Annotated, Any, Literal

from pydantic import BeforeValidator
from pydantic.dataclasses import dataclass

from ..models import (
    DEFAULT_RISK_FREE_RATE,
    AdjustmentRequest,
    ChainSnapshot,
    LegRemoval,
    LegRequest,
    OrderRequest,
    Position,
    buy,
    sell,
)
from ..protocols import AccountView
from ..signals import SignalSeries
from ..utils.formatting import compact_repr, values_equal
from ..utils.validation import (
    MODEL_CONFIG,
    ExpiryCycleType,
    NonNegativeInt,
    NormalizedTime,
    PositiveInt,
)

SizeFn = Callable[[ChainSnapshot, AccountView, Sequence[LegRequest]], int]
AdjustmentResult = Sequence[LegRequest] | AdjustmentRequest
AdjustFn = Callable[[Position, ChainSnapshot, AccountView], AdjustmentResult]


def _check_signal(signal: Any) -> SignalSeries | None:
    """Require ``signal`` to be an explicit 1D ``SignalSeries`` instance or ``None``."""

    if signal is not None:
        if not isinstance(signal, SignalSeries):
            raise TypeError(
                f"signal must be a SignalSeries or None, got {type(signal).__name__}"
            )
        if signal._is_frame:
            raise TypeError(
                "entry_signal and exit_signal require a 1D SignalSeries, not a multi-column DataFrame"
            )
    return signal


SignalField = Annotated[SignalSeries | None, BeforeValidator(_check_signal)]


class Strategy(ABC):
    """Abstract base class for options trading strategies."""

    name: str = "Strategy"

    @abstractmethod
    def on_tick(
        self, chain: ChainSnapshot, portfolio: AccountView
    ) -> Sequence[OrderRequest]:
        """Inspect ``chain`` and ``portfolio`` and return any new orders to open."""

    def should_exit(self, position: Position, chain: ChainSnapshot) -> str | None:
        """Optional hook returning an exit reason for ``position``, or None."""

        return None

    def adjust_position(
        self,
        position: Position,
        chain: ChainSnapshot,
        portfolio: AccountView,
    ) -> AdjustmentResult:
        """Optional hook returning hedging or adjustment legs for an open position."""

        return ()


@dataclass(kw_only=True, config=MODEL_CONFIG)
class BaseStrategy(Strategy):
    """Base class for options strategies with entry filters, sizing, and ``SignalSeries`` hooks."""

    target_dte: int = 7
    min_dte: int = 0
    max_dte: int = 30
    entry_time: NormalizedTime = None
    entry_end_time: NormalizedTime = None
    max_open_positions: PositiveInt = 1
    one_trade_per_day: bool = True
    min_days_between_entries: NonNegativeInt | None = None
    lots: PositiveInt | Literal["auto"] = 1
    max_lots: PositiveInt = 10_000
    size_fn: SizeFn | None = None
    min_credit: float | None = None
    max_debit: float | None = None
    expiry_cycle: ExpiryCycleType = "ANY"
    use_forward: bool = True
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE
    min_volume: NonNegativeInt = 1
    entry_signal: SignalField = None
    exit_signal: SignalField = None
    adjust_fn: AdjustFn | None = None
    name: str | None = None
    _custom_name: str | None = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        self._custom_name = self.name
        if self.name is None:
            for cls in type(self).__mro__:
                if cls in (BaseStrategy, Strategy):
                    break
                if isinstance(cls.__dict__.get("name"), str):
                    self.name = cls.__dict__["name"]
                    break
            if self.name is None:
                self.name = type(self).__name__

    def __repr__(self) -> str:
        prefix = (
            [f"name={self._custom_name!r}"] if self._custom_name is not None else None
        )
        return compact_repr(
            self,
            base_cls=BaseStrategy,
            exclude=frozenset({"name"}),
            prefix_parts=prefix,
        )

    def _pick_leg(
        self,
        chain: ChainSnapshot,
        expiry: date,
        option_type: Literal["CE", "PE"],
        side: int,
        *,
        delta: float | None = None,
        strike_offset: int | None = None,
        anchor_strike: int | None = None,
        delta_tol: float = 0.10,
        lots: int = 1,
    ) -> LegRequest | None:
        """Select a single leg on ``expiry`` using current strategy attributes."""

        if delta is not None:
            target_delta = abs(delta) if option_type == "CE" else -abs(delta)
            quote = chain.quote_by_delta(
                expiry=expiry,
                option_type=option_type,
                target_delta=target_delta,
                delta_tol=abs(delta_tol),
                min_volume=self.min_volume,
            )
        else:
            quote = chain.quote_by_offset(
                expiry=expiry,
                option_type=option_type,
                strike_offset=strike_offset or 0,
                anchor_strike=anchor_strike,
                use_forward=self.use_forward,
                rate=self.risk_free_rate,
                min_volume=self.min_volume,
            )
        if quote is None:
            return None
        return buy(quote, lots=lots) if side > 0 else sell(quote, lots=lots)

    def _pick_spread(
        self,
        chain: ChainSnapshot,
        expiry: date,
        option_type: Literal["CE", "PE"],
        anchor_side: int,
        wing_side: int,
        *,
        anchor_delta: float | None,
        wing_delta: float | None,
        wing_width: int | None,
        expect_wing_above: bool,
        delta_tol: float = 0.10,
        anchor_lots: int = 1,
        wing_lots: int = 1,
    ) -> list[LegRequest]:
        """Select a two-leg vertical or ratio spread ordered by strike."""

        first = self._pick_leg(
            chain,
            expiry,
            option_type,
            anchor_side,
            delta=anchor_delta,
            delta_tol=delta_tol,
            lots=anchor_lots,
        )
        if first is None:
            return []

        if wing_width is not None:
            step = abs(wing_width) if expect_wing_above else -abs(wing_width)
            second = self._pick_leg(
                chain,
                expiry,
                option_type,
                wing_side,
                strike_offset=step,
                anchor_strike=first.quote.strike,
                lots=wing_lots,
            )
        elif wing_delta is not None:
            second = self._pick_leg(
                chain,
                expiry,
                option_type,
                wing_side,
                delta=wing_delta,
                delta_tol=delta_tol,
                lots=wing_lots,
            )
        else:
            return []

        if second is None:
            return []
        if expect_wing_above and second.quote.strike <= first.quote.strike:
            return []
        if not expect_wing_above and second.quote.strike >= first.quote.strike:
            return []
        return [first, second]

    def _can_enter(self, chain: ChainSnapshot, portfolio: AccountView) -> bool:
        """Check open-position caps, date spacing, entry time window, and ``entry_signal``."""

        if len(portfolio.open_positions) >= self.max_open_positions:
            return False

        today = chain.date
        latest_entry = portfolio.last_entry_date()
        if self.one_trade_per_day and latest_entry == today:
            return False
        if (
            self.min_days_between_entries is not None
            and latest_entry is not None
            and (today - latest_entry).days < self.min_days_between_entries
        ):
            return False

        now = chain.timestamp.time()
        if self.entry_time is not None and now < self.entry_time:
            return False
        if self.entry_end_time is not None and now > self.entry_end_time:
            return False

        if self.entry_signal is not None and not self.entry_signal.is_active(  # noqa: SIM103
            chain.timestamp
        ):
            return False

        return True

    @abstractmethod
    def select_legs(self, chain: ChainSnapshot, expiry: date) -> Sequence[LegRequest]:
        """Select the 1-lot ``LegRequest`` objects for ``expiry`` on ``chain``."""

    def _resolve_lots(
        self,
        legs: Sequence[LegRequest],
        chain: ChainSnapshot,
        portfolio: AccountView,
    ) -> int:
        """Resolve the lot multiplier from ``size_fn``, ``lots='auto'``, or fixed ``lots``."""

        if self.size_fn is not None:
            resolved = int(self.size_fn(chain, portfolio, legs))
            return min(resolved, self.max_lots) if resolved >= 1 else 0

        if self.lots == "auto":
            resolved = portfolio.max_lots_for_order(legs, chain, max_lots=self.max_lots)
            return resolved if resolved >= 1 else 0

        return int(self.lots)

    def _finalize_order(
        self, legs: Sequence[LegRequest], chain: ChainSnapshot, portfolio: AccountView
    ) -> Sequence[OrderRequest]:
        """Check prices, volume, and credit/debit bounds, then scale legs by resolved lots."""

        if not legs or any(
            not math.isfinite(leg.quote.close)
            or leg.quote.close <= 0
            or leg.quote.volume < self.min_volume
            for leg in legs
        ):
            return ()

        unit_credit = sum(-leg.side * leg.quote.close * leg.lots for leg in legs)
        if self.min_credit is not None and unit_credit < self.min_credit:
            return ()
        if self.max_debit is not None and -unit_credit > self.max_debit:
            return ()

        resolved_lots = self._resolve_lots(legs, chain, portfolio)
        if resolved_lots < 1:
            return ()

        return [
            OrderRequest(
                strategy_name=self.name,
                legs=[leg.with_lots_multiplied(resolved_lots) for leg in legs],
            )
        ]

    def on_tick(
        self, chain: ChainSnapshot, portfolio: AccountView
    ) -> Sequence[OrderRequest]:
        """Check entry filters, pick an expiry, and emit a sized ``OrderRequest``."""

        if not self._can_enter(chain, portfolio):
            return ()

        expiry = chain.nearest_expiry(
            target_dte=self.target_dte,
            min_dte=self.min_dte,
            max_dte=self.max_dte,
            cycle=self.expiry_cycle,
        )
        if expiry is None:
            return ()

        legs = self.select_legs(chain, expiry)
        return self._finalize_order(legs, chain, portfolio) if legs else ()

    def adjust_position(
        self,
        position: Position,
        chain: ChainSnapshot,
        portfolio: AccountView,
    ) -> AdjustmentResult:
        """Return adjustment legs from ``adjust_fn`` when configured."""

        return (
            self.adjust_fn(position, chain, portfolio)
            if self.adjust_fn is not None
            else ()
        )

    def should_exit(self, position: Position, chain: ChainSnapshot) -> str | None:
        """Return an exit reason from ``exit_signal`` at ``chain.timestamp``."""

        return (
            self.exit_signal.exit_reason(chain.timestamp)
            if self.exit_signal is not None
            else None
        )

    def __add__(self, other: BaseStrategy) -> CompositeStrategy:
        """Combine two strategies into one synchronized ``CompositeStrategy``."""

        if not isinstance(other, BaseStrategy):
            return NotImplemented

        left = self.components if isinstance(self, CompositeStrategy) else (self,)
        right = other.components if isinstance(other, CompositeStrategy) else (other,)
        combined = (*left, *right)

        shared_kwargs: dict[str, Any] = {}
        for f in dataclasses.fields(BaseStrategy):
            if not f.init or f.name == "name":
                continue
            non_defaults = [
                getattr(c, f.name)
                for c in combined
                if hasattr(c, f.name) and not values_equal(getattr(c, f.name), f.default)
            ]
            distinct: list[Any] = []
            for val in non_defaults:
                if not any(values_equal(val, seen) for seen in distinct):
                    distinct.append(val)
            if len(distinct) > 1:
                raise ValueError(
                    f"Cannot combine strategies with conflicting {f.name} values ({distinct!r}); "
                    "use matching values or StrategyBook([...])."
                )
            if len(distinct) == 1:
                shared_kwargs[f.name] = distinct[0]

        return CompositeStrategy(components=combined, **shared_kwargs)


class CompositeStrategy(BaseStrategy):
    """Combines ``BaseStrategy`` components into one synchronized multi-leg order."""

    def __init__(
        self,
        components: Sequence[BaseStrategy],
        name: str | None = None,
        **kwargs: Any,
    ) -> None:
        flattened: list[BaseStrategy] = []
        for comp in components:
            if isinstance(comp, CompositeStrategy):
                flattened.extend(comp.components)
            else:
                flattened.append(comp)
        if not flattened:
            raise ValueError("CompositeStrategy requires at least one component")
        for comp in flattened:
            if type(comp).on_tick is not BaseStrategy.on_tick:
                raise ValueError(
                    f"{type(comp).__name__} uses custom multi-expiry entry logic; "
                    "use StrategyBook([...]) instead of `+`."
                )
        entry_signals = [
            c.entry_signal for c in flattened if c.entry_signal is not None
        ]
        if len(entry_signals) > 1 and any(
            s is not entry_signals[0] for s in entry_signals[1:]
        ):
            raise ValueError(
                "CompositeStrategy components define conflicting entry_signal filters; "
                "use StrategyBook([...]) for independent strategies."
            )

        self.components: tuple[BaseStrategy, ...] = tuple(flattened)
        super().__init__(name=name, **kwargs)
        self._custom_name = name
        if name is None:
            self.name = "+".join(c.name for c in self.components)

    def __repr__(self) -> str:
        prefix = [f"components={self.components!r}"]
        if self._custom_name is not None:
            prefix.append(f"name={self._custom_name!r}")
        return compact_repr(
            self,
            base_cls=BaseStrategy,
            exclude=frozenset({"components", "name"}),
            prefix_parts=prefix,
        )

    def select_legs(self, chain: ChainSnapshot, expiry: date) -> Sequence[LegRequest]:
        merged: list[LegRequest] = []
        for comp in self.components:
            comp_legs = comp.select_legs(chain, expiry)
            if not comp_legs:
                return ()
            merged.extend(comp_legs)
        return merged

    def should_exit(self, position: Position, chain: ChainSnapshot) -> str | None:
        reason = super().should_exit(position, chain)
        if reason is not None:
            return reason
        for comp in self.components:
            reason = comp.should_exit(position, chain)
            if reason is not None:
                return reason
        return None

    def adjust_position(
        self,
        position: Position,
        chain: ChainSnapshot,
        portfolio: AccountView,
    ) -> AdjustmentResult:
        add: list[LegRequest] = []
        remove: list[LegRemoval] = []
        for result in (
            super().adjust_position(position, chain, portfolio),
            *(comp.adjust_position(position, chain, portfolio) for comp in self.components),
        ):
            if isinstance(result, AdjustmentRequest):
                add.extend(result.add)
                remove.extend(result.remove)
            else:
                add.extend(result)
        return AdjustmentRequest(add=add, remove=remove) if remove else add


class StrategyBook(Strategy):
    """Runs independent strategies together in one shared-margin portfolio."""

    def __init__(
        self,
        strategies: Sequence[Strategy],
        name: str | None = None,
    ) -> None:
        if not strategies:
            raise ValueError("StrategyBook requires at least one strategy")

        by_name: dict[str, Strategy] = {}
        for strat in strategies:
            if not isinstance(strat, Strategy):
                raise TypeError(
                    f"StrategyBook entries must implement Strategy, got {type(strat).__name__}"
                )
            if strat.name in by_name:
                raise ValueError(
                    f"Duplicate strategy name {strat.name!r} in StrategyBook; assign unique names."
                )
            by_name[strat.name] = strat

        self.strategies: tuple[Strategy, ...] = tuple(strategies)
        self._by_name = by_name
        self.name = (
            name if name is not None else "StrategyBook(" + ", ".join(by_name) + ")"
        )

    def __repr__(self) -> str:
        return f"StrategyBook(strategies={list(self.strategies)!r})"

    def on_tick(
        self, chain: ChainSnapshot, portfolio: AccountView
    ) -> Sequence[OrderRequest]:
        orders: list[OrderRequest] = []
        queued_legs: list[LegRequest] = []
        for strat in self.strategies:
            strat_orders = strat.on_tick(
                chain, portfolio.scoped(strat.name, pending_legs=queued_legs)
            )
            for order in strat_orders:
                orders.append(order)
                queued_legs.extend(order.legs)
        return orders

    def should_exit(self, position: Position, chain: ChainSnapshot) -> str | None:
        strat = self._by_name.get(position.strategy_name)
        return strat.should_exit(position, chain) if strat is not None else None

    def adjust_position(
        self,
        position: Position,
        chain: ChainSnapshot,
        portfolio: AccountView,
    ) -> AdjustmentResult:
        strat = self._by_name.get(position.strategy_name)
        if strat is None:
            return ()
        return strat.adjust_position(position, chain, portfolio.scoped(strat.name))
