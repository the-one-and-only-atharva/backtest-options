"""Timezone, date, and time parsing utilities."""

from __future__ import annotations

from datetime import date, time
from zoneinfo import ZoneInfo

import pandas as pd

TZ_NAME = "Asia/Kolkata"
IST = ZoneInfo(TZ_NAME)


def parse_time(value: str | time | None) -> time | None:
    """Parse an ``'HH:MM'`` or ``'HH:MM:SS'`` string into ``time``."""

    if value is None or isinstance(value, time):
        return value
    if not isinstance(value, str):
        raise TypeError(f"Expected str, time, or None, got {type(value).__name__}")
    s = value.strip()
    if len(s) >= 2 and s[1] == ":":
        s = "0" + s
    return time.fromisoformat(s)


def parse_date(value: str | date | None) -> date | None:
    """Parse an ISO date string into a ``date``."""

    return date.fromisoformat(value) if isinstance(value, str) else value


def to_ist_seconds(series: pd.Series) -> pd.Series:
    """Normalize a timestamp series to ``Asia/Kolkata`` at 1-second resolution."""

    if isinstance(series.dtype, pd.DatetimeTZDtype):
        ts = series if str(series.dt.tz) == TZ_NAME else series.dt.tz_convert(TZ_NAME)
    else:
        ts = pd.to_datetime(series)
        ts = ts.dt.tz_localize(TZ_NAME) if ts.dt.tz is None else ts.dt.tz_convert(TZ_NAME)

    return ts.dt.as_unit("s")


def to_ist_index_seconds(index: pd.Index) -> pd.DatetimeIndex:
    """Convert an index (timestamps, ``date`` objects, or date strings) to IST seconds."""

    try:
        idx = pd.to_datetime(index)
    except ValueError:
        idx = pd.to_datetime(index, format="mixed")
    idx = idx.tz_localize(TZ_NAME) if idx.tz is None else idx.tz_convert(TZ_NAME)
    return idx.as_unit("s")
