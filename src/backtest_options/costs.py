"""NSE and broker transaction cost and adverse slippage model."""

from __future__ import annotations

import math
from pydantic.dataclasses import dataclass

from .utils.formatting import compact_repr
from .utils.validation import NonNegativeFloat, NonNegativeInt, PositiveFloat


def _round_tick(price: float, tick: float, *, up: bool) -> float:
    """Round ``price`` up or down to a ``tick`` multiple."""

    steps = price / tick
    rounded = math.ceil(steps - 1e-9) if up else math.floor(steps + 1e-9)
    return round(rounded * tick, 8)


@dataclass(slots=True, frozen=True)
class NSECostModel:
    """NSE index options statutory cost, brokerage, and slippage model in INR.

    Defaults reflect flat-fee brokerage plus post-April 2026 NSE/SEBI/GoI levies:
      - Brokerage: Rs 20 flat per executed leg order
      - STT: 0.15% on sell-side premium turnover; 0.15% on intrinsic value of exercised ITM longs
      - NSE transaction charge: 0.03503% on turnover
      - Clearing fee: 0.009% on turnover (buffer; set 0.0 if self-clearing)
      - NSE IPFT: 0.0005% (Rs 50/crore) on turnover
      - SEBI turnover fee: 0.0001% (Rs 10/crore) on turnover
      - Stamp duty: 0.003% on buy-side turnover
      - GST: 18% on (brokerage + exchange + clearing + IPFT + SEBI)
      - Slippage: 20 bps adverse fill with a 1-tick (Rs 0.05) floor
    """

    brokerage_per_order: NonNegativeFloat = 20.0
    stt_sell_rate: NonNegativeFloat = 0.0015
    stt_exercise_rate: NonNegativeFloat = 0.0015
    exchange_txn_rate: NonNegativeFloat = 0.0003503
    clearing_rate: NonNegativeFloat = 0.00009
    ipft_rate: NonNegativeFloat = 0.000005
    sebi_rate: NonNegativeFloat = 0.000001
    stamp_duty_buy_rate: NonNegativeFloat = 0.00003
    gst_rate: NonNegativeFloat = 0.18
    slippage_bps: NonNegativeFloat = 20.0
    min_slippage_ticks: NonNegativeInt = 1
    tick_size: PositiveFloat = 0.05

    def __repr__(self) -> str:
        return compact_repr(self)

    @classmethod
    def zero(cls) -> NSECostModel:
        """Return a zero-cost, zero-slippage model for gross PnL backtests."""

        return cls(
            brokerage_per_order=0.0,
            stt_sell_rate=0.0,
            stt_exercise_rate=0.0,
            exchange_txn_rate=0.0,
            clearing_rate=0.0,
            ipft_rate=0.0,
            sebi_rate=0.0,
            stamp_duty_buy_rate=0.0,
            gst_rate=0.0,
            slippage_bps=0.0,
            min_slippage_ticks=0,
        )

    def fill_price(self, market_price: float, side: int) -> float:
        """Apply adverse tick-rounded slippage to ``market_price`` (+1 = BUY, -1 = SELL)."""

        if side == 0:
            raise ValueError("side must be non-zero (+1 or -1)")
        if market_price <= 0.0:
            return 0.0

        raw_slip = max(
            market_price * (self.slippage_bps / 10_000.0),
            self.min_slippage_ticks * self.tick_size,
        )
        if raw_slip == 0.0:
            return market_price

        if side > 0:
            return _round_tick(market_price + raw_slip, self.tick_size, up=True)

        floor = min(market_price, self.tick_size)
        return max(floor, _round_tick(market_price - raw_slip, self.tick_size, up=False))

    def leg_cost(self, price: float, quantity: int, side: int) -> float:
        """Compute brokerage and statutory taxes in INR for one executed leg."""

        if side == 0:
            raise ValueError("side must be non-zero (+1 or -1)")

        turnover = abs(price * quantity)
        taxable = self.brokerage_per_order + turnover * (
            self.exchange_txn_rate + self.clearing_rate + self.ipft_rate + self.sebi_rate
        )
        gst = taxable * self.gst_rate
        stt = turnover * self.stt_sell_rate if side < 0 else 0.0
        stamp = turnover * self.stamp_duty_buy_rate if side > 0 else 0.0
        return taxable + gst + stt + stamp

    def leg_execution(self, market_price: float, quantity: int, side: int) -> tuple[float, float]:
        """Return ``(cost, slippage)`` in INR for one market leg fill."""

        fill_px = self.fill_price(market_price, side)
        slippage = abs(fill_px - market_price) * quantity
        cost = self.leg_cost(fill_px, quantity, side)
        return cost, slippage

    def expiry_cost(self, intrinsic_price: float, quantity: int, side: int) -> float:
        """Return exercised-option STT for long ITM options settled at expiry, else 0.0."""

        if side > 0 and intrinsic_price > 0.0 and quantity > 0:
            return intrinsic_price * quantity * self.stt_exercise_rate
        return 0.0
