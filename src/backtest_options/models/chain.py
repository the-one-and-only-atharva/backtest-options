"""Option chain data structures and market snapshot queries."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal, NamedTuple

import numpy as np

from ..utils.validation import check_expiry_cycle

DEFAULT_RISK_FREE_RATE = 0.065

ExpiryCycle = Literal["ANY", "MONTHLY", "WEEKLY"]
_MONTHLY_SYMBOL_RE = re.compile(r"NIFTY\d{2}[A-Z]{3}\d+(?:CE|PE)$")

# Bounds used by quote_by_delta when clamping target_delta +/- delta_tol.
MIN_ABS_DELTA = 0.005
MAX_ABS_DELTA = 0.995

# Implied forward estimation uses up to FORWARD_STRIKES_USED near-ATM strikes
# within +/- FORWARD_STRIKE_WINDOW of spot.
FORWARD_STRIKE_WINDOW = 0.10
FORWARD_STRIKES_USED = 3

# Note: CHAIN_DTYPE field order must match _row_to_quote and ChainSnapshot.from_quotes.
CHAIN_DTYPE = np.dtype(
    [
        ("symbol", object),
        ("strike", np.int32),
        ("option_type", "U2"),
        ("close", np.float64),
        ("volume", np.int64),
        ("iv", np.float64),
        ("delta", np.float64),
        ("gamma", np.float64),
        ("theta", np.float64),
        ("vega", np.float64),
    ]
)


def is_monthly_symbol(symbol: str) -> bool:
    """Return True if an NSE option ``symbol`` uses the monthly ``YYMMM`` format."""

    return bool(_MONTHLY_SYMBOL_RE.fullmatch(symbol.split(":")[-1]))


def _row_to_quote(row, expiry: date, ts: datetime) -> OptionQuote:
    """Convert a structured ``CHAIN_DTYPE`` row into an ``OptionQuote``."""

    symbol, strike, option_type, close, volume, iv, delta, gamma, theta, vega = row.item()
    return OptionQuote(
        symbol=symbol,
        expiry=expiry,
        strike=strike,
        option_type=option_type,
        timestamp=ts,
        close=close,
        volume=volume,
        iv=iv,
        delta=delta,
        gamma=gamma,
        theta=theta,
        vega=vega,
    )


class Greeks(NamedTuple):
    """Option Greeks (delta, gamma, theta, vega)."""

    delta: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0
    vega: float = 0.0

    @classmethod
    def total(cls, greeks: Iterable[Greeks]) -> Greeks:
        """Sum an iterable of ``Greeks`` instances component-wise."""

        d = g = t = v = 0.0
        for greek in greeks:
            d += greek.delta
            g += greek.gamma
            t += greek.theta
            v += greek.vega

        return cls(d, g, t, v)


@dataclass(slots=True, frozen=True)
class OptionQuote:
    """Market quote and Greeks for an option contract at one timestamp."""

    symbol: str
    expiry: date
    strike: int
    option_type: Literal["CE", "PE"]
    timestamp: datetime
    close: float
    volume: int = 0
    iv: float = 0.0
    delta: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0
    vega: float = 0.0

    @property
    def dte(self) -> int:
        """Days to expiry."""

        return (self.expiry - self.timestamp.date()).days

    @property
    def is_monthly(self) -> bool:
        """Return True if this contract symbol uses monthly formatting."""

        return is_monthly_symbol(self.symbol)


class ChainSnapshot:
    """Option chain quotes and spot price at a single timestamp."""

    __slots__ = ("_forward_cache", "_monthly_expiries", "_sorted_chains", "chains", "spot", "timestamp")

    def __init__(
        self,
        timestamp: datetime,
        spot: float,
        chains: dict[date, np.ndarray],
        *,
        monthly_expiries: frozenset[date] | None = None,
        _sorted_chains: bool = False,
    ):
        self.timestamp = timestamp
        self.spot = spot
        self.chains = chains
        self._forward_cache: dict[tuple[date, float, int], float | None] = {}
        self._monthly_expiries = monthly_expiries
        self._sorted_chains = _sorted_chains

    def __repr__(self) -> str:
        return (
            f"ChainSnapshot({self.timestamp.strftime('%Y-%m-%d %H:%M')}, "
            f"spot={self.spot:.2f}, {len(self.chains)} expiries)"
        )

    @classmethod
    def from_quotes(
        cls, timestamp: datetime, spot: float, quotes: list[OptionQuote]
    ) -> ChainSnapshot:
        """Build a snapshot from a list of ``OptionQuote`` objects."""

        quotes_by_exp: defaultdict[date, list[tuple]] = defaultdict(list)
        for q in quotes:
            quotes_by_exp[q.expiry].append(
                (
                    q.symbol,
                    q.strike,
                    q.option_type,
                    q.close,
                    q.volume,
                    q.iv,
                    q.delta,
                    q.gamma,
                    q.theta,
                    q.vega,
                )
            )

        return cls(
            timestamp,
            spot,
            {
                exp: np.array(sorted(rows, key=lambda r: (r[2], r[1])), dtype=CHAIN_DTYPE)
                for exp, rows in quotes_by_exp.items()
            },
            _sorted_chains=True,
        )

    @property
    def date(self) -> date:
        """Trading date of this snapshot."""

        return self.timestamp.date()

    def quote_by_symbol(
        self, symbol: str, expiry: date | None = None
    ) -> OptionQuote | None:
        """Find a quote by symbol (optionally narrowed to ``expiry``), or return None."""

        if expiry is not None:
            quotes = self.chains.get(expiry)
            items = () if quotes is None else ((expiry, quotes),)
        else:
            items = self.chains.items()

        for exp, quotes in items:
            hits = quotes[quotes["symbol"] == symbol]
            if len(hits):
                return _row_to_quote(hits[0], exp, self.timestamp)

        return None

    def quote_by_strike(
        self, expiry: date, strike: int, option_type: str
    ) -> OptionQuote | None:
        """Find a quote by expiry, strike, and option type, or return None."""

        quotes = self.chains.get(expiry)
        if quotes is None or not len(quotes):
            return None

        if self._sorted_chains:
            ce_end = int(np.searchsorted(quotes["option_type"], "PE", side="left"))
            sub = quotes[:ce_end] if option_type == "CE" else quotes[ce_end:]
            idx = int(np.searchsorted(sub["strike"], strike))
            if idx < len(sub) and sub["strike"][idx] == strike and sub["option_type"][idx] == option_type:
                return _row_to_quote(sub[idx], expiry, self.timestamp)
            return None

        hits = quotes[
            (quotes["strike"] == strike) & (quotes["option_type"] == option_type)
        ]

        return _row_to_quote(hits[0], expiry, self.timestamp) if len(hits) else None

    def quote_by_delta(
        self,
        expiry: date,
        option_type: str,
        target_delta: float,
        min_delta: float | None = None,
        max_delta: float | None = None,
        delta_tol: float | None = None,
        min_price: float = 0.05,
        min_volume: int = 0,
    ) -> OptionQuote | None:
        """Return an ``OptionQuote`` for ``expiry`` and ``option_type`` closest to ``target_delta``.

        Filters out non-finite deltas and quotes below ``min_price`` or ``min_volume``,
        and optionally restricts delta via ``[min_delta, max_delta]`` and/or ``delta_tol``.
        """

        quotes = self.chains.get(expiry)
        if quotes is None:
            return None

        target = abs(target_delta) if option_type == "CE" else -abs(target_delta)
        if delta_tol is not None:
            tol = abs(delta_tol)
            lo = target - tol
            hi = target + tol
            if option_type == "CE":
                lo = max(MIN_ABS_DELTA, lo)
                hi = min(MAX_ABS_DELTA, hi)
            else:
                lo = max(-MAX_ABS_DELTA, lo)
                hi = min(-MIN_ABS_DELTA, hi)
            min_delta = lo if min_delta is None else max(min_delta, lo)
            max_delta = hi if max_delta is None else min(max_delta, hi)

        d = quotes["delta"]
        mask = (
            (quotes["option_type"] == option_type)
            & np.isfinite(d)
            & (quotes["close"] >= min_price)
            & (quotes["volume"] >= min_volume)
        )

        if min_delta is not None:
            mask &= d >= min_delta
        if max_delta is not None:
            mask &= d <= max_delta

        quotes = quotes[mask]

        if not len(quotes):
            return None

        best = int(np.argmin(np.abs(quotes["delta"] - target)))
        return _row_to_quote(quotes[best], expiry, self.timestamp)

    def quote_by_offset(
        self,
        expiry: date,
        option_type: str,
        strike_offset: int = 0,
        *,
        anchor_strike: int | None = None,
        use_forward: bool = True,
        rate: float = DEFAULT_RISK_FREE_RATE,
        min_volume: int = 0,
    ) -> OptionQuote | None:
        """Return a quote at ``anchor_strike + strike_offset`` (defaulting anchor to ATM)."""

        base_strike = anchor_strike
        if base_strike is None:
            base_strike = self.atm_strike(
                expiry=expiry,
                use_forward=use_forward,
                rate=rate,
                min_volume=max(1, min_volume),
            )
        if base_strike is None:
            return None

        quote = self.quote_by_strike(
            expiry=expiry,
            strike=base_strike + strike_offset,
            option_type=option_type,
        )
        if quote is None or quote.volume < min_volume:
            return None
        return quote

    def is_monthly_expiry(self, expiry: date) -> bool:
        """Return True if ``expiry`` in this snapshot uses monthly NSE contract symbols."""

        if self._monthly_expiries is not None:
            return expiry in self._monthly_expiries
        quotes = self.chains.get(expiry)
        if quotes is None or not len(quotes):
            return False
        return is_monthly_symbol(str(quotes["symbol"][0]))

    def expiries(self, cycle: ExpiryCycle = "ANY") -> list[date]:
        """List available expiry dates from earliest to latest matching ``cycle``."""

        resolved = check_expiry_cycle(cycle)
        available = sorted(self.chains)
        if resolved == "ANY":
            return available
        want_monthly = resolved == "MONTHLY"
        return [e for e in available if self.is_monthly_expiry(e) == want_monthly]

    def nearest_expiry(
        self,
        target_dte: int,
        min_dte: int = 0,
        max_dte: int = 365,
        cycle: ExpiryCycle = "ANY",
    ) -> date | None:
        """Pick the expiry date closest to ``target_dte`` between ``min_dte`` and ``max_dte``."""

        return min(
            (
                e
                for e in self.expiries(cycle=cycle)
                if min_dte <= (e - self.date).days <= max_dte
            ),
            key=lambda e: (abs((e - self.date).days - target_dte), e),
            default=None,
        )

    def implied_forward(
        self,
        expiry: date,
        rate: float = DEFAULT_RISK_FREE_RATE,
        *,
        min_volume: int = 1,
    ) -> float | None:
        """Estimate the expiry's synthetic forward via put-call parity: F = K + exp(rT) * (C - P)."""

        if min_volume < 0:
            raise ValueError("min_volume must be >= 0")

        key = (expiry, rate, min_volume)
        if key in self._forward_cache:
            return self._forward_cache[key]

        quotes = self.chains.get(expiry)
        result: float | None = None
        if quotes is not None:
            valid = quotes[
                np.isfinite(quotes["close"])
                & (quotes["close"] > 0.0)
                & (quotes["volume"] >= min_volume)
            ]
            calls = valid[valid["option_type"] == "CE"]
            puts = valid[valid["option_type"] == "PE"]
            common, c_idx, p_idx = np.intersect1d(
                calls["strike"], puts["strike"], return_indices=True
            )
            if c_idx.size:
                if self.spot > 0.0:
                    near = np.abs(common - self.spot) <= FORWARD_STRIKE_WINDOW * self.spot
                    if near.any():
                        common, c_idx, p_idx = common[near], c_idx[near], p_idx[near]

                diff = calls["close"][c_idx] - puts["close"][p_idx]
                k = min(FORWARD_STRIKES_USED, diff.size)
                top_k = np.argpartition(np.abs(diff), k - 1)[:k]
                inv_disc_factor = math.exp(rate * max((expiry - self.date).days, 0) / 365.0)
                result = float(
                    np.median(common[top_k] + diff[top_k] * inv_disc_factor)
                )

        self._forward_cache[key] = result
        return result

    def reference_price(
        self,
        expiry: date,
        *,
        use_forward: bool = True,
        rate: float = DEFAULT_RISK_FREE_RATE,
        min_volume: int = 1,
    ) -> float:
        """Return the expiry's implied forward when ``use_forward`` is True, falling back to ``spot``."""

        if use_forward:
            fwd = self.implied_forward(expiry, rate=rate, min_volume=min_volume)
            if fwd is not None:
                return fwd
        return self.spot

    def atm_strike(
        self,
        expiry: date,
        *,
        use_forward: bool = True,
        rate: float = DEFAULT_RISK_FREE_RATE,
        min_volume: int = 1,
    ) -> int | None:
        """Pick the strike closest to the expiry's implied forward (default) or spot."""

        quotes = self.chains.get(expiry)
        if quotes is None or not len(quotes):
            return None

        ref_price = self.reference_price(
            expiry, use_forward=use_forward, rate=rate, min_volume=min_volume
        )
        strikes = quotes["strike"]
        dist = np.abs(strikes - ref_price)

        return int(strikes[dist == dist.min()].min())
