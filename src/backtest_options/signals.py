"""Time-indexed signal series with lookahead-free lookups."""

from __future__ import annotations

import math
import warnings
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from .utils.time import IST, to_ist_index_seconds


def _normalize_query_timestamp(timestamp: datetime | date | str) -> datetime:
    """Convert a timestamp, date, or ISO string into an IST ``datetime``."""

    if isinstance(timestamp, datetime):
        return timestamp.replace(tzinfo=IST) if timestamp.tzinfo is None else timestamp.astimezone(IST)
    if isinstance(timestamp, (date, str)):
        ts = pd.Timestamp(timestamp)
        return (ts.tz_localize(IST) if ts.tzinfo is None else ts.tz_convert(IST)).to_pydatetime()
    raise TypeError(f"Expected datetime, date, or ISO string, got {type(timestamp).__name__}")


class SignalSeries:
    """Timestamped signal lookup returning the latest value known at a timestamp.

    Accepts a ``pd.Series``, ``pd.DataFrame``, or ``dict`` keyed by timestamps,
    dates, or ISO strings. Plain dates are localized to ``00:00:00`` IST so daily
    signals stay active throughout the trading day. Pass ``bar_size`` (e.g.
    ``'15min'`` or ``'1D'``) to right-label bar-open timestamps by adding the bar
    duration. Set ``same_day_only=True`` to ignore signals from earlier trading days.
    """

    def __init__(
        self,
        series: pd.Series | pd.DataFrame | dict[Any, Any],
        same_day_only: bool = False,
        *,
        bar_size: timedelta | str | None = None,
        warn_midnight: bool = True,
    ) -> None:
        delta: pd.Timedelta | None = None
        if bar_size is not None:
            delta = pd.Timedelta(bar_size)
            if pd.isna(delta) or delta < pd.Timedelta(0):
                raise ValueError("bar_size must be a non-negative duration")

        self.same_day_only = same_day_only
        self._is_frame: bool = isinstance(series, pd.DataFrame)

        if self._is_frame:
            data = series.dropna(how="all")
        else:
            data = (pd.Series(series) if isinstance(series, dict) else series).dropna()

        if data.empty:
            self._epoch = np.empty(0, dtype="int64")
            self._dates = np.empty(0, dtype=object)
            self._values = np.empty(0, dtype=object)
            return

        data = data.set_axis(to_ist_index_seconds(data.index)).sort_index(
            kind="mergesort"
        )
        if delta is not None and delta > pd.Timedelta(0):
            if delta >= pd.Timedelta(days=1):
                data = data.set_axis(data.index.normalize())
                data = data[~data.index.duplicated(keep="last")]
            data = data.set_axis((data.index + delta).as_unit("s"))

        idx = data.index
        if (
            warn_midnight
            and (delta is None or delta == pd.Timedelta(0))
            and ((idx.hour == 0) & (idx.minute == 0) & (idx.second == 0)).any()
        ):
            warnings.warn(
                "SignalSeries received midnight (00:00:00) timestamps; if derived from daily closes, "
                "use SignalSeries.from_daily(series, lag=1) to prevent same-day lookahead "
                "(or pass warn_midnight=False).",
                UserWarning,
                stacklevel=2,
            )

        self._epoch = idx.astype("int64").to_numpy()
        self._dates = idx.date
        self._values = (
            np.array(data.to_dict(orient="records"), dtype=object)
            if self._is_frame
            else data.to_numpy()
        )

    @classmethod
    def from_daily(
        cls,
        series: pd.Series | dict[Any, Any],
        lag: int = 1,
        *,
        same_day_only: bool = False,
    ) -> SignalSeries:
        """Build a causal ``SignalSeries`` from daily close values shifted by ``lag`` sessions."""

        if lag < 0:
            raise ValueError("lag must be >= 0")

        daily = pd.Series(series) if isinstance(series, dict) else series.copy()
        if daily.empty:
            return cls(daily, same_day_only=same_day_only, warn_midnight=False)

        daily.index = to_ist_index_seconds(daily.index)
        daily = daily.sort_index(kind="mergesort")
        daily.index = daily.index.normalize()
        daily = daily[~daily.index.duplicated(keep="last")]
        if lag > 0:
            if len(daily) >= 2:
                max_gap = daily.index.to_series().diff().dt.days.max()
                if pd.notna(max_gap) and max_gap > 7:
                    warnings.warn(
                        f"SignalSeries.from_daily found a {int(max_gap)}-day gap; "
                        "lag shifts by index rows rather than calendar days and expects "
                        "a dense trading-day index such as data.spot_series(freq='1D').",
                        UserWarning,
                        stacklevel=2,
                    )
            daily = daily.shift(lag)
        return cls(daily, same_day_only=same_day_only, warn_midnight=False)

    def __repr__(self) -> str:
        n = len(self._epoch)
        if n == 0:
            return "SignalSeries(0 points)"
        same_day = ", same_day_only=True" if self.same_day_only else ""
        return (
            f"SignalSeries({n} points, {self._dates[0].isoformat()}.."
            f"{self._dates[-1].isoformat()}{same_day})"
        )

    def at(self, timestamp: datetime | date | str, default: Any = None) -> Any:
        """Return the latest signal value at or before ``timestamp``, or ``default``."""

        if len(self._epoch) == 0:
            return default

        ts = _normalize_query_timestamp(timestamp)
        pos = int(np.searchsorted(self._epoch, int(ts.timestamp()), side="right")) - 1

        if pos < 0:
            return default

        if self.same_day_only and self._dates[pos] != ts.date():
            return default

        return self._values[pos]

    def _require_1d(self) -> None:
        if self._is_frame:
            raise TypeError(
                "Multi-column DataFrame SignalSeries cannot be used as a boolean or exit signal; "
                "derive a single-column Series first."
            )

    def is_active(self, timestamp: datetime | date | str) -> bool:
        """Return True if the latest signal at or before ``timestamp`` is truthy and finite."""

        self._require_1d()
        val = self.at(timestamp, default=False)
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return False
        return bool(val)

    def exit_reason(self, timestamp: datetime | date | str) -> str | None:
        """Convert the active signal at ``timestamp`` into an exit reason string, or ``None``."""

        self._require_1d()
        val = self.at(timestamp, default=None)
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return None
        if isinstance(val, str):
            return val or None
        return "SIGNAL_EXIT" if bool(val) else None

    def __call__(self, chain_or_ts: Any, default: Any = None) -> Any:
        """Look up the active signal for a ``ChainSnapshot`` (via ``.timestamp``) or a timestamp."""

        if isinstance(chain_or_ts, (datetime, date, str)):
            ts = chain_or_ts
        else:
            ts_attr = getattr(chain_or_ts, "timestamp", None)
            ts = (
                ts_attr
                if ts_attr is not None and not callable(ts_attr)
                else chain_or_ts
            )
        return self.at(ts, default=default)
