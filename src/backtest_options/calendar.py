"""Scheduled macro event calendar for pausing entries and flattening positions.

Only pre-scheduled, publicly announced macro events (Union Budget, elections,
RBI MPC, US FOMC, and Nifty rebalances) are included in the built-in preset
so backtests avoid hindsight bias.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from datetime import date, timedelta
from importlib import resources
from pathlib import Path

import pandas as pd
from pydantic.dataclasses import dataclass

from .utils.time import parse_date
from .utils.validation import NonNegativeInt

_RAW_EVENTS: dict[str, list] = json.loads(
    resources.files(__package__).joinpath("events.json").read_text(encoding="utf-8")
)

_EVENT_CATALOG: dict[str, tuple[tuple[str, str], ...]] = {
    "BUDGET": tuple((d, label) for d, label in _RAW_EVENTS["BUDGET"]),
    "ELECTION": tuple((d, label) for d, label in _RAW_EVENTS["ELECTION"]),
    "STATE_ELECTION": tuple((d, label) for d, label in _RAW_EVENTS["STATE_ELECTION"]),
    "RBI_MPC": tuple(
        (d, f"RBI MPC Repo Rate Decision {date.fromisoformat(d).strftime('%b %Y')}")
        for d in _RAW_EVENTS["RBI_MPC"]
    ),
    "US_FOMC": tuple(
        (d, "US FOMC Decision (IST Reaction)") for d in _RAW_EVENTS["US_FOMC"]
    ),
    "NIFTY_REBALANCE": tuple(
        (d, "Nifty 50 Semi-Annual Rebalance") for d in _RAW_EVENTS["NIFTY_REBALANCE"]
    ),
}

_DEFAULT_WINDOWS: dict[str, tuple[int, int, int | None]] = {
    "BUDGET": (3, 1, None),
    "ELECTION": (5, 2, None),
    "STATE_ELECTION": (2, 2, None),
    "RBI_MPC": (1, 1, None),
    "US_FOMC": (1, 0, None),
    "NIFTY_REBALANCE": (1, 0, None),
}


@dataclass(slots=True, frozen=True)
class MarketEvent:
    """Scheduled macro event with entry-pause and optional flatten windows."""

    event_date: date
    name: str
    category: str = "CUSTOM"
    pause_before_days: NonNegativeInt = 2
    pause_after_days: NonNegativeInt = 1
    flatten_before_days: NonNegativeInt | None = None

    def is_entry_paused(self, day: date) -> bool:
        """Return True if ``day`` falls inside ``[event_date - before, event_date + after]``."""

        start = self.event_date - timedelta(days=self.pause_before_days)
        end = self.event_date + timedelta(days=self.pause_after_days)
        return start <= day <= end

    def should_flatten(self, day: date) -> bool:
        """Return True if open positions should be exited on ``day`` ahead of this event."""

        if self.flatten_before_days is None:
            return False
        start = self.event_date - timedelta(days=self.flatten_before_days)
        return start <= day <= self.event_date

    def spans_holding_window(self, entry_day: date, expiry: date) -> bool:
        """Return True if this event falls after ``entry_day`` and on or before ``expiry``."""

        return entry_day < self.event_date <= expiry


class MarketCalendar:
    """Collection of ``MarketEvent`` entries checked by ``RiskRules``."""

    def __init__(
        self,
        events: Iterable[MarketEvent] = (),
        *,
        block_if_event_before_expiry: bool = False,
    ) -> None:
        self.events: list[MarketEvent] = sorted(
            events, key=lambda e: (e.event_date, e.category, e.name)
        )
        self.block_if_event_before_expiry = bool(block_if_event_before_expiry)

    def __repr__(self) -> str:
        suffix = (
            ", block_if_event_before_expiry=True"
            if self.block_if_event_before_expiry
            else ""
        )
        return f"MarketCalendar({len(self.events)} events{suffix})"

    def add(
        self,
        event_date: str | date,
        name: str,
        category: str = "CUSTOM",
        pause_before_days: int = 2,
        pause_after_days: int = 1,
        flatten_before_days: int | None = None,
    ) -> MarketCalendar:
        """Append a scheduled event and keep the calendar sorted chronologically."""

        parsed = parse_date(event_date)
        if parsed is None:
            raise ValueError("event_date must not be None")

        self.events.append(
            MarketEvent(
                event_date=parsed,
                name=name,
                category=category.upper(),
                pause_before_days=int(pause_before_days),
                pause_after_days=int(pause_after_days),
                flatten_before_days=(
                    None if flatten_before_days is None else int(flatten_before_days)
                ),
            )
        )
        self.events.sort(key=lambda e: (e.event_date, e.category, e.name))
        return self

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        block_if_event_before_expiry: bool = False,
    ) -> MarketCalendar:
        """Load events from CSV (``date,name[,category,pause_before_days,pause_after_days,flatten_before_days]``)."""

        df = pd.read_csv(path)
        events: list[MarketEvent] = []
        for row in df.to_dict(orient="records"):
            flatten_raw = row.get("flatten_before_days")
            flatten_days = None if pd.isna(flatten_raw) else int(flatten_raw)
            parsed = parse_date(str(row["date"]).strip())
            if parsed is None:
                raise ValueError(f"Invalid event date in CSV row: {row!r}")
            events.append(
                MarketEvent(
                    event_date=parsed,
                    name=str(row["name"]).strip(),
                    category=str(row.get("category", "CUSTOM")).strip().upper(),
                    pause_before_days=int(row.get("pause_before_days", 2)),
                    pause_after_days=int(row.get("pause_after_days", 1)),
                    flatten_before_days=flatten_days,
                )
            )
        return cls(
            events=events,
            block_if_event_before_expiry=block_if_event_before_expiry,
        )

    def is_paused(self, day: date, expiry: date | None = None) -> MarketEvent | None:
        """Return the blocking ``MarketEvent`` if new entries should be paused on ``day``, else None."""

        for event in self.events:
            if event.is_entry_paused(day):
                return event
            if (
                self.block_if_event_before_expiry
                and expiry is not None
                and event.spans_holding_window(day, expiry)
            ):
                return event
        return None

    def flatten_event(self, day: date) -> MarketEvent | None:
        """Return the triggering ``MarketEvent`` if open positions should flatten on ``day``, else None."""

        for event in self.events:
            if event.should_flatten(day):
                return event
        return None

    def upcoming(self, day: date, within_days: int = 7) -> list[MarketEvent]:
        """Return scheduled events occurring in ``[day, day + within_days]``."""

        if within_days < 0:
            raise ValueError("within_days must be >= 0")

        cutoff = day + timedelta(days=within_days)
        return [ev for ev in self.events if day <= ev.event_date <= cutoff]

    def to_dataframe(self) -> pd.DataFrame:
        """Return scheduled events as a DataFrame."""

        df = pd.DataFrame([asdict(ev) for ev in self.events])
        if not df.empty:
            df["event_date"] = df["event_date"].map(date.isoformat)
        return df


def india_nifty_calendar(
    categories: Sequence[str] = (
        "BUDGET",
        "ELECTION",
        "STATE_ELECTION",
        "RBI_MPC",
        "US_FOMC",
    ),
    windows: dict[str, tuple[int, int, int | None]] | None = None,
    *,
    block_if_event_before_expiry: bool = False,
) -> MarketCalendar:
    """Build a preset ``MarketCalendar`` for scheduled Nifty 50 macro events (2019-2026).

    Available categories: ``BUDGET``, ``ELECTION``, ``STATE_ELECTION``, ``RBI_MPC``,
    ``US_FOMC`` (IST reaction day), and ``NIFTY_REBALANCE``.
    Each window tuple in ``windows`` is ``(pause_before_days, pause_after_days, flatten_before_days)``.
    """

    resolved = dict(_DEFAULT_WINDOWS)
    if windows:
        for cat_key, win in windows.items():
            upper_cat = cat_key.upper()
            if upper_cat not in _EVENT_CATALOG:
                raise ValueError(
                    f"Unknown calendar category in windows: {cat_key!r}. Choose from {sorted(_EVENT_CATALOG)}"
                )
            if len(win) != 3:
                raise ValueError(
                    f"Window for {cat_key!r} must be (pause_before_days, pause_after_days, flatten_before_days)"
                )
            resolved[upper_cat] = win

    cal = MarketCalendar(block_if_event_before_expiry=block_if_event_before_expiry)
    for raw_cat in categories:
        cat = raw_cat.upper()
        if cat not in _EVENT_CATALOG:
            raise ValueError(
                f"Unknown calendar category: {raw_cat!r}. Choose from {sorted(_EVENT_CATALOG)}"
            )
        before, after, flatten = resolved[cat]
        for dt_str, label in _EVENT_CATALOG[cat]:
            cal.add(dt_str, label, cat, before, after, flatten)
    return cal
