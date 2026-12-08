"""Offline NSE / Fyers SPAN + Extreme Loss Margin (ELM) and Nifty 50 lot size engine.

Glossary of margin terms used in this module:
  - SPAN (Standard Portfolio Analysis of Risk): Scenario-based portfolio risk
    charge equal to the worst modeled loss across 16 price/volatility shocks
    (plus extreme move scenarios), adjusted for Net Option Value.
  - PSR (Price Scan Range): Maximum percentage spot move scanned by SPAN
    (EWMA 6-sigma floored at 9.3%, or 17.7% for >= 270 DTE).
  - VSR (Volatility Scan Range): Additive implied-volatility shock scanned by
    SPAN (25% of annualized EWMA vol, floored at 4%).
  - NOV (Net Option Value): Mark-to-market value of option positions (long minus
    short). Subtracting NOV offsets option value already reflected in equity.
  - ELM (Extreme Loss Margin): Additional flat percentage exposure charge on
    short options on top of SPAN.
  - Calendar spread: Offsetting positions across different expiry dates; receives
    SPAN risk offset plus a far-month calendar charge (isolated on expiry day).
  - Upfront vs. maintenance margin: Upfront margin is required at order entry
    (maintenance margin plus long-option buy premium, peaking across sequential
    leg execution). Maintenance margin is the ongoing holding requirement.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass as std_dataclass
from datetime import date
from typing import Literal

import numpy as np
from pydantic.dataclasses import dataclass as pdataclass
from py_vollib_vectorized import vectorized_black_scholes, vectorized_delta

from ..models import DEFAULT_RISK_FREE_RATE, Leg
from ..utils.formatting import compact_repr
from ..utils.validation import (
    NonNegativeFloat,
    PositiveFloat,
    check_execution_order,
)

ExecutionOrder = Literal["buy_first", "as_given", "simultaneous"]

_MIN_SIGMA = 0.01
_MAX_SIGMA = 3.0
# Keep shocked underlying > 0 for Black-Scholes log(spot / strike).
_MIN_SHOCKED_SPOT = 1e-6

_SCAN_PRICE_MULTS: tuple[float, ...] = (
    0.0,
    1.0 / 3.0,
    -1.0 / 3.0,
    2.0 / 3.0,
    -2.0 / 3.0,
    1.0,
    -1.0,
)
_NSE_SCENARIOS_BASE: tuple[tuple[float, int, float], ...] = tuple(
    (price_move_fraction, vol_shift_direction, 1.0)
    for price_move_fraction in _SCAN_PRICE_MULTS
    for vol_shift_direction in (+1, -1)
)


def nifty_lot_size(expiry: date, fixed_lot_size: int | None = None) -> int:
    """Return the historical NSE Nifty 50 option lot size for ``expiry``.

    Transition dates verified against historical NSE contracts (2018-2026):
      - Before 2021-07-29: 75
      - 2021-07-29 to 2024-05-01 (plus monthly 2024-05-30): 50
      - 2024-05-02 to 2024-12-30 (plus monthly 2025-01-30): 25
      - 2024-12-31 to 2025-12-31: 75
      - From 2026-01-01 onward: 65
    """

    if fixed_lot_size is not None:
        if fixed_lot_size < 1:
            raise ValueError("fixed_lot_size must be >= 1")
        return fixed_lot_size

    if expiry < date(2021, 7, 29):
        return 75
    if expiry < date(2024, 5, 2) or expiry == date(2024, 5, 30):
        return 50
    if expiry < date(2024, 12, 31) or expiry == date(2025, 1, 30):
        return 25
    if expiry < date(2026, 1, 1):
        return 75
    return 65


def _is_positive(value: float) -> bool:
    """Return True if ``value`` is finite and > 0."""

    return math.isfinite(value) and value > 0.0


def _bs_price_delta(
    spot: float,
    strike: float,
    t_years: float,
    sigma: float,
    is_call: bool,
    rate: float,
) -> tuple[float, float]:
    """Return Black-Scholes ``(price, delta)``."""

    if t_years <= 0.0 or sigma <= 0.0 or spot <= 0.0 or strike <= 0.0:
        if is_call:
            px = max(0.0, spot - strike)
            delta = 1.0 if spot > strike else 0.0
        else:
            px = max(0.0, strike - spot)
            delta = -1.0 if strike > spot else 0.0
        return px, delta

    flag = "c" if is_call else "p"
    px = float(vectorized_black_scholes(flag, spot, strike, t_years, rate, sigma, return_as="numpy").item())
    delta = float(vectorized_delta(flag, spot, strike, t_years, rate, sigma, return_as="numpy").item())
    return max(0.0, px), delta


def _long_and_short_totals(values: Iterable[float]) -> tuple[float, float]:
    """Return ``(sum_of_positives, sum_of_absolute_negatives)`` for ``values``."""

    values_list = list(values)
    long_total = sum(v for v in values_list if v > 0)
    short_total = sum(-v for v in values_list if v < 0)
    return long_total, short_total


@std_dataclass(slots=True, frozen=True)
class MarginLeg:
    """Normalized derivative leg accepted by ``NSEMarginModel``."""

    expiry: date
    strike: int
    option_type: Literal["CE", "PE"]
    side: int
    quantity: int
    price: float = 0.0
    iv: float = 0.0

    def __post_init__(self) -> None:
        if self.quantity > 0 and self.side == 0:
            raise ValueError("leg side must be non-zero (+1 or -1)")

    @classmethod
    def from_leg(cls, leg: Leg) -> MarginLeg:
        """Build a ``MarginLeg`` from a marked portfolio ``Leg``."""

        return cls(
            expiry=leg.expiry,
            strike=leg.strike,
            option_type=leg.option_type,
            side=leg.side,
            quantity=leg.quantity,
            price=leg.current_price,
            iv=leg.iv,
        )


@std_dataclass(slots=True, frozen=True)
class _PricedLeg:
    """Pre-priced leg entering the SPAN scenario scan."""

    leg: MarginLeg
    years_to_expiry: float
    sigma: float
    price_now: float
    delta_now: float


@std_dataclass(slots=True, frozen=True)
class MarginBreakdown:
    """Decomposed SPAN + exposure + upfront margin requirements in INR."""

    span: float = 0.0
    exposure: float = 0.0
    total: float = 0.0
    buy_premium: float = 0.0
    upfront: float = 0.0
    benefit: float = 0.0


class EWMAVolatilityTracker:
    """Causal NSE Clearing daily EWMA volatility tracker (lambda = 0.94).

    Intraday ticks update the current day's running close without mutating the
    EWMA variance; variance is rolled only when ``as_of`` advances to a new date.
    """

    def __init__(self, decay: float = 0.94, initial_daily_sigma: float = 0.01):
        if not (0.0 < decay < 1.0):
            raise ValueError("decay must be strictly between 0 and 1")
        if not _is_positive(initial_daily_sigma):
            raise ValueError("initial_daily_sigma must be > 0 and finite")

        self.decay = decay
        self._variance: float = initial_daily_sigma * initial_daily_sigma
        self._current_date: date | None = None
        self._current_last_spot: float | None = None
        self._prev_close: float | None = None

    def __repr__(self) -> str:
        return (
            f"EWMAVolatilityTracker(decay={self.decay!r}, "
            f"annualized_vol={self.annualized_vol:.4f})"
        )

    def update(self, as_of: date, spot: float) -> None:
        """Observe ``spot`` on ``as_of``; roll EWMA variance only across day boundaries."""

        if not _is_positive(spot):
            return

        if self._current_date is None:
            self._current_date = as_of
            self._current_last_spot = spot
            return

        if as_of == self._current_date:
            self._current_last_spot = spot
            return

        if as_of > self._current_date:
            closed_spot = self._current_last_spot
            if (
                self._prev_close is not None
                and self._prev_close > 0.0
                and closed_spot is not None
                and closed_spot > 0.0
            ):
                ret = math.log(closed_spot / self._prev_close)
                self._variance = self.decay * self._variance + (1.0 - self.decay) * (
                    ret * ret
                )
            self._prev_close = closed_spot
            self._current_date = as_of
            self._current_last_spot = spot

    @property
    def daily_sigma(self) -> float:
        """Current daily return standard deviation."""

        return math.sqrt(self._variance)

    @property
    def annualized_vol(self) -> float:
        """Annualized EWMA volatility (``daily_sigma * sqrt(252)``)."""

        return self.daily_sigma * math.sqrt(252.0)

    @property
    def prev_close(self) -> float | None:
        """Most recent completed session close, or None on the first session."""

        return self._prev_close

    def psr(
        self,
        dte: int = 30,
        *,
        min_psr: float = 0.093,
        long_dated_psr: float = 0.177,
        sigma_mult: float = 6.0,
        long_dated_dte: int = 270,
    ) -> float:
        """Return Price Scan Range (PSR) fraction for contracts with ``dte`` days left."""

        if dte >= long_dated_dte:
            return max(sigma_mult * self.daily_sigma * math.sqrt(2.0), long_dated_psr)
        return max(sigma_mult * self.daily_sigma, min_psr)

    def vsr(self, *, min_vsr: float = 0.04, vol_mult: float = 0.25) -> float:
        """Return additive Volatility Scan Range (VSR)."""

        return max(vol_mult * self.annualized_vol, min_vsr)


@pdataclass(slots=True, frozen=True)
class NSEMarginModel:
    """Offline NSE / Fyers SPAN + ELM margin model in INR.

    Applies post-2025 NSE Clearing and SEBI index derivative rules:
      - 16-scenario SPAN risk array with Net Option Value (NOV) adjustment
      - EWMA PSR (max(6*sigma, 9.3%)) and VSR (max(25% * ann_vol, 4%))
      - Inter-month calendar spread charge (1.75% of far-month delta notional)
      - Expiry-day calendar isolation (expiring contracts get zero cross-expiry offset)
      - Short index option ELM: 2% regular, 3% deep OTM (>10% away), 5% (>=270 DTE),
        plus +2% expiry-day ELM add-on
    """

    min_psr_pct: PositiveFloat = 0.093
    long_dated_psr_pct: NonNegativeFloat = 0.177
    psr_sigma_mult: NonNegativeFloat = 6.0
    min_vsr: NonNegativeFloat = 0.04
    vsr_vol_mult: NonNegativeFloat = 0.25
    extreme_mult: PositiveFloat = 2.0
    extreme_weight: NonNegativeFloat = 0.35
    exposure_pct: NonNegativeFloat = 0.02
    deep_otm_exposure_pct: NonNegativeFloat = 0.03
    deep_otm_threshold: NonNegativeFloat = 0.10
    long_dated_exposure_pct: NonNegativeFloat = 0.05
    long_dated_dte: int = 270
    expiry_day_elm_pct: NonNegativeFloat = 0.02
    calendar_spread_rate: NonNegativeFloat = 0.0175
    calendar_expiry_isolation: bool = True
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE
    default_iv: NonNegativeFloat = 15.0
    min_t_days: PositiveFloat = 0.25

    def __repr__(self) -> str:
        return compact_repr(self)

    def _leg_sigma(self, iv: float) -> float:
        raw = iv if _is_positive(iv) else self.default_iv
        return min(_MAX_SIGMA, max(_MIN_SIGMA, raw / 100.0))

    def _years_to_expiry(self, expiry: date, as_of: date) -> float:
        return max(float((expiry - as_of).days), self.min_t_days) / 365.0

    def _option_price_and_delta(
        self,
        leg: MarginLeg,
        underlying_price: float,
        years_to_expiry: float,
        sigma: float,
    ) -> tuple[float, float]:
        return _bs_price_delta(
            underlying_price,
            leg.strike,
            years_to_expiry,
            sigma,
            leg.option_type == "CE",
            self.risk_free_rate,
        )

    def _psr_for(
        self,
        dte: int,
        vol_tracker: EWMAVolatilityTracker | None,
        psr_override: float | None,
    ) -> float:
        if psr_override is not None:
            return psr_override
        if vol_tracker is not None:
            return vol_tracker.psr(
                dte,
                min_psr=self.min_psr_pct,
                long_dated_psr=self.long_dated_psr_pct,
                sigma_mult=self.psr_sigma_mult,
                long_dated_dte=self.long_dated_dte,
            )
        if dte >= self.long_dated_dte:
            return self.long_dated_psr_pct
        return self.min_psr_pct

    def _price_legs(
        self,
        bucket_legs: list[MarginLeg],
        span_spot_price: float,
        as_of: date,
    ) -> list[_PricedLeg]:
        """Compute baseline prices and deltas for every leg in a SPAN bucket."""

        priced_legs: list[_PricedLeg] = []
        for leg in bucket_legs:
            years_to_expiry = self._years_to_expiry(leg.expiry, as_of)
            sigma = self._leg_sigma(leg.iv)
            price_now, delta_now = self._option_price_and_delta(
                leg, span_spot_price, years_to_expiry, sigma
            )
            priced_legs.append(
                _PricedLeg(
                    leg=leg,
                    years_to_expiry=years_to_expiry,
                    sigma=sigma,
                    price_now=price_now,
                    delta_now=delta_now,
                )
            )
        return priced_legs

    def _worst_scenario_loss(
        self,
        priced_legs: list[_PricedLeg],
        span_spot_price: float,
        bucket_psr: float,
        vsr: float,
    ) -> float:
        """Evaluate the 16-scenario SPAN risk array and return the largest loss."""

        scenarios = (
            *_NSE_SCENARIOS_BASE,
            (self.extreme_mult, 0, self.extreme_weight),
            (-self.extreme_mult, 0, self.extreme_weight),
        )
        price_moves = np.array([s[0] for s in scenarios], dtype=np.float64)
        vol_dirs = np.array([s[1] for s in scenarios], dtype=np.float64)[:, None]
        weights = np.array([s[2] for s in scenarios], dtype=np.float64)

        shocked_spots = np.maximum(
            _MIN_SHOCKED_SPOT, span_spot_price * (1.0 + price_moves * bucket_psr)
        )
        if not priced_legs:
            return 0.0

        strikes = np.array([p.leg.strike for p in priced_legs], dtype=np.float64)[None, :]
        t_years = np.array([p.years_to_expiry for p in priced_legs], dtype=np.float64)[None, :]
        sigmas = np.array([p.sigma for p in priced_legs], dtype=np.float64)[None, :]
        is_call = np.array([p.leg.option_type == "CE" for p in priced_legs], dtype=bool)[None, :]
        price_now = np.array([p.price_now for p in priced_legs], dtype=np.float64)[None, :]
        signed_qty = np.array(
            [p.leg.side * p.leg.quantity for p in priced_legs], dtype=np.float64
        )[None, :]

        spot_grid = shocked_spots[:, None]
        shocked_sigma = np.maximum(_MIN_SIGMA, sigmas + vol_dirs * vsr)
        safe_strikes = np.where(strikes > 0.0, strikes, 1.0)
        f_b, s_b, k_b, t_b, sig_b = (
            a.ravel()
            for a in np.broadcast_arrays(
                np.where(is_call, "c", "p"), spot_grid, safe_strikes, t_years, shocked_sigma
            )
        )
        bs_px = vectorized_black_scholes(
            f_b, s_b, k_b, t_b, self.risk_free_rate, sig_b, return_as="numpy"
        ).reshape(spot_grid.shape[0], len(priced_legs))

        if not np.all(strikes > 0.0):
            intrinsic = np.where(
                is_call,
                np.maximum(0.0, spot_grid - strikes),
                np.maximum(0.0, strikes - spot_grid),
            )
            bs_px = np.where(
                (strikes > 0.0) & (t_years > 0.0) & (shocked_sigma > 0.0),
                bs_px,
                intrinsic,
            )

        scenario_losses = weights * np.sum(signed_qty * (price_now - bs_px), axis=1)
        return float(np.max(scenario_losses))

    def _calendar_spread_charge(
        self,
        delta_by_expiry: dict[date, float],
        span_spot_price: float,
    ) -> float:
        """Compute inter-expiry SPAN calendar spread charge from net expiry deltas."""

        if len(delta_by_expiry) <= 1 or self.calendar_spread_rate <= 0.0:
            return 0.0

        pos_delta, neg_delta = _long_and_short_totals(delta_by_expiry.values())
        matched_delta = min(pos_delta, neg_delta)
        return (
            self.calendar_spread_rate * span_spot_price * matched_delta
            if matched_delta > 0.0
            else 0.0
        )

    def _bucket_span(
        self,
        bucket_legs: list[MarginLeg],
        span_spot_price: float,
        as_of: date,
        vol_tracker: EWMAVolatilityTracker | None,
        psr_override: float | None,
        vsr: float,
    ) -> float:
        if not bucket_legs:
            return 0.0

        priced_legs = self._price_legs(bucket_legs, span_spot_price, as_of)

        net_option_value = 0.0
        delta_by_expiry: defaultdict[date, float] = defaultdict(float)
        max_dte = 0

        for priced in priced_legs:
            leg = priced.leg
            dte = max((leg.expiry - as_of).days, 0)
            if dte > max_dte:
                max_dte = dte
            net_option_value += leg.side * leg.quantity * priced.price_now
            delta_by_expiry[leg.expiry] += leg.side * leg.quantity * priced.delta_now

        bucket_psr = self._psr_for(max_dte, vol_tracker, psr_override)
        worst_scan = self._worst_scenario_loss(
            priced_legs, span_spot_price, bucket_psr, vsr
        )
        cal_charge = self._calendar_spread_charge(delta_by_expiry, span_spot_price)

        return max(0.0, worst_scan + cal_charge - net_option_value)

    def _exposure_margin(
        self,
        legs: list[MarginLeg],
        span_spot_price: float,
        spot: float,
        as_of: date,
    ) -> float:
        expo = 0.0
        for leg in legs:
            if leg.side < 0:
                dte = (leg.expiry - as_of).days
                is_deep_otm = (
                    leg.strike > (1.0 + self.deep_otm_threshold) * span_spot_price
                    if leg.option_type == "CE"
                    else leg.strike < (1.0 - self.deep_otm_threshold) * span_spot_price
                )
                if dte >= self.long_dated_dte:
                    rate = self.long_dated_exposure_pct
                elif is_deep_otm:
                    rate = self.deep_otm_exposure_pct
                else:
                    rate = self.exposure_pct
                if leg.expiry == as_of:
                    rate += self.expiry_day_elm_pct
                expo += rate * spot * leg.quantity
        return expo

    def portfolio_margin(
        self,
        legs: Sequence[MarginLeg],
        spot: float,
        as_of: date,
        *,
        spot_span: float | None = None,
        vol_tracker: EWMAVolatilityTracker | None = None,
        psr_override: float | None = None,
        vsr_override: float | None = None,
        include_benefit: bool = False,
    ) -> MarginBreakdown:
        """Compute maintenance SPAN + exposure margin for a portfolio of ``legs``."""

        norm_legs = [leg for leg in legs if leg.quantity > 0]
        if not norm_legs or not _is_positive(spot):
            return MarginBreakdown()

        span_spot_price = (
            spot_span if (spot_span is not None and _is_positive(spot_span)) else spot
        )
        vsr = (
            vsr_override
            if vsr_override is not None
            else (
                vol_tracker.vsr(min_vsr=self.min_vsr, vol_mult=self.vsr_vol_mult)
                if vol_tracker is not None
                else self.min_vsr
            )
        )

        if self.calendar_expiry_isolation:
            expiring_today_legs: list[MarginLeg] = []
            other_legs: list[MarginLeg] = []
            for leg in norm_legs:
                if leg.expiry == as_of:
                    expiring_today_legs.append(leg)
                else:
                    other_legs.append(leg)
            span = self._bucket_span(
                other_legs, span_spot_price, as_of, vol_tracker, psr_override, vsr
            ) + self._bucket_span(
                expiring_today_legs,
                span_spot_price,
                as_of,
                vol_tracker,
                psr_override,
                vsr,
            )
        else:
            span = self._bucket_span(
                norm_legs, span_spot_price, as_of, vol_tracker, psr_override, vsr
            )

        exposure = self._exposure_margin(norm_legs, span_spot_price, spot, as_of)
        total = span + exposure

        benefit = 0.0
        if include_benefit and len(norm_legs) > 1:
            standalone_sum = sum(
                self.portfolio_margin(
                    [leg],
                    spot,
                    as_of,
                    spot_span=spot_span,
                    vol_tracker=vol_tracker,
                    psr_override=psr_override,
                    vsr_override=vsr_override,
                    include_benefit=False,
                ).total
                for leg in norm_legs
            )
            benefit = max(0.0, standalone_sum - total)

        return MarginBreakdown(
            span=span,
            exposure=exposure,
            total=total,
            buy_premium=0.0,
            upfront=total,
            benefit=benefit,
        )

    def _buy_option_premium(
        self, leg: MarginLeg, span_spot_price: float, as_of: date
    ) -> float:
        if leg.side <= 0:
            return 0.0
        if _is_positive(leg.price):
            return leg.price * leg.quantity
        years_to_expiry = self._years_to_expiry(leg.expiry, as_of)
        px, _ = self._option_price_and_delta(
            leg, span_spot_price, years_to_expiry, self._leg_sigma(leg.iv)
        )
        return px * leg.quantity

    def order_margin(
        self,
        existing_legs: Sequence[MarginLeg],
        new_legs: Sequence[MarginLeg],
        spot: float,
        as_of: date,
        *,
        execution_order: ExecutionOrder = "buy_first",
        spot_span: float | None = None,
        vol_tracker: EWMAVolatilityTracker | None = None,
        psr_override: float | None = None,
        vsr_override: float | None = None,
        include_benefit: bool = False,
    ) -> MarginBreakdown:
        """Compute sequential upfront execution margin and final maintenance margin."""

        check_execution_order(execution_order)

        existing_norm = [leg for leg in existing_legs if leg.quantity > 0]
        new_norm = [leg for leg in new_legs if leg.quantity > 0]
        span_spot_price = (
            spot_span if (spot_span is not None and _is_positive(spot_span)) else spot
        )

        final_margin = self.portfolio_margin(
            [*existing_norm, *new_norm],
            spot,
            as_of,
            spot_span=spot_span,
            vol_tracker=vol_tracker,
            psr_override=psr_override,
            vsr_override=vsr_override,
            include_benefit=include_benefit,
        )
        total_buy_prem = sum(
            self._buy_option_premium(leg, span_spot_price, as_of) for leg in new_norm
        )

        if execution_order == "simultaneous" or len(new_norm) <= 1:
            upfront = final_margin.total + total_buy_prem
        else:
            if execution_order == "buy_first":
                ordered = [leg for leg in new_norm if leg.side > 0] + [
                    leg for leg in new_norm if leg.side < 0
                ]
            else:
                ordered = new_norm

            peak = 0.0
            cum_buy = 0.0
            for idx, leg in enumerate(ordered, start=1):
                cum_buy += self._buy_option_premium(leg, span_spot_price, as_of)
                step_margin = self.portfolio_margin(
                    [*existing_norm, *ordered[:idx]],
                    spot,
                    as_of,
                    spot_span=spot_span,
                    vol_tracker=vol_tracker,
                    psr_override=psr_override,
                    vsr_override=vsr_override,
                    include_benefit=False,
                )
                peak = max(peak, step_margin.total + cum_buy)
            upfront = max(peak, final_margin.total + total_buy_prem)

        return MarginBreakdown(
            span=final_margin.span,
            exposure=final_margin.exposure,
            total=final_margin.total,
            buy_premium=total_buy_prem,
            upfront=upfront,
            benefit=final_margin.benefit,
        )
