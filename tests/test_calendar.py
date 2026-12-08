"""Tests for MarketCalendar, macro event presets, and engine integration."""

from datetime import date, datetime
from pathlib import Path

import pytest

from backtest_options.calendar import MarketCalendar, MarketEvent, india_nifty_calendar
from backtest_options.models import ChainSnapshot, ExitReason, OptionQuote
from backtest_options.portfolio import Portfolio
from backtest_options.risk import RiskRules
from backtest_options.strategies import ShortStraddle

from .helpers import INITIAL_CAPITAL, LOT_SIZE, run


def test_market_event_windows_and_validation() -> None:
    ev = MarketEvent(
        event_date=date(2024, 2, 1),
        name="Union Budget",
        category="BUDGET",
        pause_before_days=2,
        pause_after_days=1,
        flatten_before_days=1,
    )
    assert not ev.is_entry_paused(date(2024, 1, 29))
    assert ev.is_entry_paused(date(2024, 1, 30))
    assert ev.is_entry_paused(date(2024, 2, 1))
    assert ev.is_entry_paused(date(2024, 2, 2))
    assert not ev.is_entry_paused(date(2024, 2, 3))

    assert not ev.should_flatten(date(2024, 1, 30))
    assert ev.should_flatten(date(2024, 1, 31))
    assert ev.should_flatten(date(2024, 2, 1))
    assert not ev.should_flatten(date(2024, 2, 2))

    assert ev.spans_holding_window(date(2024, 1, 25), date(2024, 2, 1))
    assert not ev.spans_holding_window(date(2024, 2, 1), date(2024, 2, 8))
    assert not ev.spans_holding_window(date(2024, 1, 25), date(2024, 1, 31))

    with pytest.raises(ValueError):
        MarketEvent(date(2024, 2, 1), "Bad", pause_before_days=-1)
    with pytest.raises(ValueError):
        MarketEvent(date(2024, 2, 1), "Bad", pause_after_days=-1)
    with pytest.raises(ValueError):
        MarketEvent(date(2024, 2, 1), "Bad", flatten_before_days=-1)


def test_market_calendar_operations_and_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "events.csv"
    csv_path.write_text(
        "date,name,category,pause_before_days,pause_after_days,flatten_before_days\n"
        "2024-02-08,RBI MPC,rbi_mpc,1,1,\n"
        "2024-02-01,Budget,budget,2,1,1\n",
        encoding="utf-8",
    )

    cal = MarketCalendar.from_csv(csv_path, block_if_event_before_expiry=True)
    assert [ev.event_date for ev in cal.events] == [date(2024, 2, 1), date(2024, 2, 8)]
    assert cal.events[0].category == "BUDGET"
    assert cal.events[1].flatten_before_days is None

    # Paused inside window, and paused before holding window when expiry crosses event
    assert cal.is_paused(date(2024, 1, 31)) is cal.events[0]
    assert cal.is_paused(date(2024, 1, 25), expiry=date(2024, 2, 1)) is cal.events[0]
    assert cal.is_paused(date(2024, 1, 25), expiry=date(2024, 1, 30)) is None

    assert cal.flatten_event(date(2024, 1, 31)) is cal.events[0]
    assert cal.flatten_event(date(2024, 2, 7)) is None

    upcoming = cal.upcoming(date(2024, 1, 30), within_days=9)
    assert len(upcoming) == 2
    df = cal.to_dataframe()
    assert list(df["category"]) == ["BUDGET", "RBI_MPC"]

    with pytest.raises(ValueError):
        cal.upcoming(date(2024, 1, 30), within_days=-1)


def test_india_nifty_calendar_presets_and_causality() -> None:
    cal = india_nifty_calendar(
        categories=("BUDGET", "RBI_MPC"),
        windows={"BUDGET": (3, 1, 1)},
    )
    budget_2024 = date(2024, 7, 23)
    assert cal.flatten_event(date(2024, 7, 22)) is not None
    assert cal.is_paused(budget_2024) is not None

    # Unscheduled emergency policy actions must not be included
    all_cal = india_nifty_calendar(
        categories=("BUDGET", "ELECTION", "STATE_ELECTION", "RBI_MPC", "US_FOMC", "NIFTY_REBALANCE")
    )
    event_dates = {ev.event_date for ev in all_cal.events}
    assert date(2022, 5, 4) not in event_dates   # Unscheduled RBI off-cycle hike
    assert date(2020, 3, 3) not in event_dates   # Unscheduled Fed emergency cut
    assert date(2020, 3, 15) not in event_dates  # Unscheduled Fed emergency cut

    with pytest.raises(ValueError):
        india_nifty_calendar(categories=("UNKNOWN",))
    with pytest.raises(ValueError):
        india_nifty_calendar(windows={"UNKNOWN": (1, 1, None)})
    with pytest.raises(ValueError):
        india_nifty_calendar(windows={"BUDGET": (1, 1)})  # type: ignore[dict-item]


def test_engine_calendar_pause_and_flatten() -> None:
    exp = date(2024, 1, 11)

    def snap(ts: datetime, ce: float, pe: float) -> ChainSnapshot:
        return ChainSnapshot.from_quotes(
            ts,
            22000.0,
            [
                OptionQuote("NIFTY2411122000CE", exp, 22000, "CE", ts, ce, volume=100),
                OptionQuote("NIFTY2411122000PE", exp, 22000, "PE", ts, pe, volume=100),
            ],
        )

    cal = MarketCalendar().add(
        "2024-01-03",
        "Test Macro Event",
        category="BUDGET",
        pause_before_days=1,
        pause_after_days=1,
        flatten_before_days=1,
    )
    rules = RiskRules(
        market_calendar=cal,
        event_flatten_time="14:00",
        expiry_exit_time=None,
    )
    strategy = ShortStraddle(target_dte=10, min_dte=0, max_dte=20, lots=1)

    data = [
        # Day 1 (not paused): signal at 09:25, filled at 09:30
        snap(datetime(2024, 1, 1, 9, 25), 100.0, 100.0),
        snap(datetime(2024, 1, 1, 9, 30), 100.0, 100.0),
        # Day 2 (flatten day, 1 day before event): 13:55 holds, 14:00 queues EVENT_EXIT, 14:05 fills
        snap(datetime(2024, 1, 2, 13, 55), 95.0, 95.0),
        snap(datetime(2024, 1, 2, 14, 0), 90.0, 90.0),
        snap(datetime(2024, 1, 2, 14, 5), 88.0, 88.0),
        # Day 3 & Day 4 (paused window): no new entries allowed
        snap(datetime(2024, 1, 3, 10, 0), 85.0, 85.0),
        snap(datetime(2024, 1, 4, 10, 0), 82.0, 82.0),
        # Day 5 (window cleared): signal at 09:25, filled at 09:30, closed at end
        snap(datetime(2024, 1, 5, 9, 25), 70.0, 70.0),
        snap(datetime(2024, 1, 5, 9, 30), 70.0, 70.0),
        snap(datetime(2024, 1, 5, 10, 0), 65.0, 65.0),
    ]

    portfolio = run(data, rules, strategy=strategy)
    assert len(portfolio.trades) == 2

    t1, t2 = portfolio.trades
    assert t1.entry_time == datetime(2024, 1, 1, 9, 30)
    assert t1.exit_time == datetime(2024, 1, 2, 14, 5)
    assert t1.exit_reason == f"{ExitReason.EVENT_EXIT}:BUDGET"
    assert t1.gross_pnl == pytest.approx(((100 - 88) + (100 - 88)) * LOT_SIZE)

    assert t2.entry_time == datetime(2024, 1, 5, 9, 30)
    assert t2.exit_reason == ExitReason.END_OF_BACKTEST

    # Also verify block_if_event_before_expiry prevents entry before event window
    spanning_cal = MarketCalendar(block_if_event_before_expiry=True).add(
        "2024-01-10", "Future Event", category="RBI_MPC", pause_before_days=0, pause_after_days=0
    )
    blocked_portfolio = Portfolio(initial_capital=INITIAL_CAPITAL, lot_size=LOT_SIZE)
    assert (
        RiskRules(market_calendar=spanning_cal).allows_entry(
            snap(datetime(2024, 1, 1, 9, 30), 100.0, 100.0), exp
        )
        is False
    )
    assert blocked_portfolio.open_positions == []
