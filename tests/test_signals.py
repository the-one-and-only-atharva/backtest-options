"""Tests for SignalSeries lookups and package exports."""

from datetime import date, datetime, timedelta, timezone
import warnings

import pandas as pd
import pytest

from backtest_options.models import ChainSnapshot, OptionQuote
from backtest_options.signals import SignalSeries


def test_signal_series() -> None:
    raw = {
        "2024-01-02 09:30:00": 0.8,
        "2024-01-02 09:45:00": float("nan"),
        "2024-01-02 10:00:00": -0.4,
        "2024-01-01 15:15:00": 0.2,
    }
    sig = SignalSeries(raw, same_day_only=False)
    assert sig.at(datetime(2024, 1, 1, 10, 0), default=0.0) == 0.0
    assert sig.at(datetime(2024, 1, 1, 15, 15)) == 0.2
    assert sig.at(datetime(2024, 1, 2, 9, 16)) == 0.2
    assert sig.at(datetime(2024, 1, 2, 9, 47)) == 0.8
    assert sig.at(datetime(2024, 1, 2, 10, 5)) == -0.4
    # 04:00 UTC == 09:30 IST
    assert sig.at(datetime(2024, 1, 2, 4, 0, tzinfo=timezone.utc)) == 0.8

    sig_intraday = SignalSeries(raw, same_day_only=True)
    assert sig_intraday.at(datetime(2024, 1, 2, 9, 16), default=0.0) == 0.0
    assert sig_intraday.at(datetime(2024, 1, 2, 9, 30), default=0.0) == 0.8

    assert SignalSeries({}).at(datetime(2024, 1, 2, 9, 30), default=-1) == -1


def test_module_exports() -> None:
    import backtest_options
    from backtest_options import models, signals, utils

    assert hasattr(backtest_options, "Greeks")
    assert hasattr(backtest_options, "BaseStrategy")
    assert hasattr(backtest_options, "StrategyBook")
    assert hasattr(backtest_options, "AccountView")
    assert hasattr(backtest_options, "MarketData")
    assert hasattr(backtest_options, "CostModel")
    assert hasattr(backtest_options, "walk_forward_splits")
    assert hasattr(backtest_options, "format_table")
    assert hasattr(backtest_options, "probabilistic_sharpe_ratio")
    assert hasattr(backtest_options, "deflated_sharpe_ratio")
    assert hasattr(backtest_options, "ExpiryCycle")
    assert hasattr(backtest_options, "LegRequest")
    assert hasattr(backtest_options, "MarketCalendar")
    assert hasattr(backtest_options, "MarketEvent")
    assert hasattr(backtest_options, "NSECostModel")
    assert hasattr(backtest_options, "SignalSeries")
    assert hasattr(backtest_options, "ShortStrangle")
    assert hasattr(backtest_options, "PutVertical")
    assert hasattr(backtest_options, "RiskRules")
    assert hasattr(backtest_options, "bootstrap_sharpe_ci")
    assert hasattr(backtest_options, "build_dataframes")
    assert hasattr(backtest_options, "compute_metrics")
    assert hasattr(backtest_options, "format_summary")
    assert hasattr(backtest_options, "india_nifty_calendar")
    assert hasattr(backtest_options, "is_monthly_symbol")
    assert hasattr(backtest_options, "period_breakdown")
    assert hasattr(backtest_options, "plot_results")
    assert hasattr(models, "ChainSnapshot")
    assert hasattr(models, "DEFAULT_RISK_FREE_RATE")
    assert hasattr(models, "ExpiryCycle")
    assert hasattr(models, "LegRequest")
    assert hasattr(models, "Position")
    assert hasattr(models, "is_monthly_symbol")
    assert not hasattr(models, "SignalSeries")
    assert not hasattr(models, "parse_time")
    assert hasattr(signals, "SignalSeries")
    assert hasattr(utils, "parse_time")
    assert hasattr(utils, "to_ist_seconds")


def test_signal_series_date_keys_and_callable() -> None:
    sig_dates = SignalSeries(
        {
            date(2024, 1, 2): "risk_on",
            date(2024, 1, 4): "risk_off",
        },
        same_day_only=False,
    )
    assert sig_dates.at(datetime(2024, 1, 2, 9, 15)) == "risk_on"
    assert sig_dates.at(datetime(2024, 1, 2, 15, 29)) == "risk_on"
    assert sig_dates.at(date(2024, 1, 3)) == "risk_on"
    assert sig_dates.at(datetime(2024, 1, 4, 9, 15)) == "risk_off"

    # pd.Series indexed by date objects and ISO date strings
    series_dates = pd.Series(
        [1.0, -1.0],
        index=[date(2024, 1, 2), date(2024, 1, 3)],
    )
    sig_series = SignalSeries(series_dates, same_day_only=True)
    assert sig_series.at(datetime(2024, 1, 2, 14, 0)) == 1.0
    assert sig_series.at(datetime(2024, 1, 3, 9, 15)) == -1.0
    assert sig_series.at(datetime(2024, 1, 4, 9, 15), default=0.0) == 0.0

    # Mixed ISO date strings and timestamp strings
    sig_mixed = SignalSeries(
        {
            "2024-01-02": 10,
            "2024-01-02 12:00:00": 20,
        }
    )
    assert sig_mixed(datetime(2024, 1, 2, 9, 30)) == 10
    assert sig_mixed(datetime(2024, 1, 2, 12, 30)) == 20

    # Callable with ChainSnapshot or raw timestamp
    ts = datetime(2024, 1, 2, 13, 0)
    snap = ChainSnapshot.from_quotes(
        ts,
        22000.0,
        [OptionQuote("NIFTY2410422000CE", date(2024, 1, 4), 22000, "CE", ts, 100.0)],
    )
    assert sig_mixed(snap) == 20
    assert sig_mixed(datetime(2024, 1, 1, 9, 30), default=-99) == -99


def test_signal_series_from_daily_and_midnight_warning() -> None:
    daily = pd.Series(
        [True, False, True],
        index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
    )

    with pytest.warns(UserWarning, match="from_daily"):
        SignalSeries(daily)

    sig_lag1 = SignalSeries.from_daily(daily, lag=1)
    assert sig_lag1.at(datetime(2024, 1, 2, 10, 0), default="none") == "none"
    assert sig_lag1.at(datetime(2024, 1, 3, 9, 15)) == True
    assert sig_lag1.at(datetime(2024, 1, 4, 9, 15)) == False

    sig_lag0 = SignalSeries.from_daily(daily, lag=0)
    assert sig_lag0.at(datetime(2024, 1, 2, 9, 15)) == True

    with pytest.raises(ValueError, match="lag"):
        SignalSeries.from_daily(daily, lag=-1)

    sparse = pd.Series(
        [True, False],
        index=pd.to_datetime(["2024-01-02", "2024-02-01"]),
    )
    with pytest.warns(UserWarning, match="dense trading-day index"):
        sparse_sig = SignalSeries.from_daily(sparse, lag=1)

    assert repr(SignalSeries({})) == "SignalSeries(0 points)"
    assert repr(sparse_sig) == "SignalSeries(1 points, 2024-02-01..2024-02-01)"
    assert repr(sig_lag1) == "SignalSeries(2 points, 2024-01-03..2024-01-04)"


def test_signal_series_bar_size_and_dataframe() -> None:
    from backtest_options.strategies import ShortStraddle

    # Intraday left-labeled 15min and 5min bar_size right-labeling
    ext_15m = pd.Series(
        [1.0, 2.0],
        index=pd.to_datetime(["2024-01-02 09:15:00", "2024-01-02 15:15:00"]),
    )
    sig_15m = SignalSeries(ext_15m, same_day_only=True, bar_size="15min")
    assert sig_15m.at(datetime(2024, 1, 2, 9, 20), default=0.0) == 0.0
    assert sig_15m.at(datetime(2024, 1, 2, 9, 30), default=0.0) == 1.0
    assert sig_15m.at(datetime(2024, 1, 2, 15, 29), default=0.0) == 1.0
    assert sig_15m.at(datetime(2024, 1, 2, 15, 30), default=0.0) == 2.0
    assert sig_15m.at(datetime(2024, 1, 3, 9, 15), default=0.0) == 0.0

    sig_5m = SignalSeries(
        {datetime(2024, 1, 2, 9, 15): "open"},
        bar_size=timedelta(minutes=5),
    )
    assert sig_5m.at(datetime(2024, 1, 2, 9, 19)) is None
    assert sig_5m.at(datetime(2024, 1, 2, 9, 20)) == "open"

    # Daily bar_size="1D" handles midnight and 15:29 closes across weekends with no warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sig_daily_mid = SignalSeries(
            pd.Series([10.0], index=pd.to_datetime(["2024-01-05"])),
            bar_size="1D",
        )
        sig_daily_close = SignalSeries(
            pd.Series([20.0], index=pd.to_datetime(["2024-01-05 15:29:00"])),
            bar_size="1D",
        )
    assert caught == []
    assert sig_daily_mid.at(datetime(2024, 1, 5, 15, 29)) is None
    assert sig_daily_mid.at(datetime(2024, 1, 8, 9, 15)) == 10.0
    assert sig_daily_close.at(datetime(2024, 1, 5, 15, 29)) is None
    assert sig_daily_close.at(datetime(2024, 1, 8, 9, 15)) == 20.0

    with pytest.raises(ValueError, match="bar_size"):
        SignalSeries({}, bar_size="-5min")
    with pytest.raises(ValueError, match="bar_size"):
        SignalSeries(ext_15m, bar_size=timedelta(minutes=-1))

    # Multi-column DataFrame with bar_size, partial NaNs kept, all-NaN dropped
    df = pd.DataFrame(
        {
            "rv": [float("nan"), 12.5, 16.0],
            "trend": [float("nan"), 1.0, float("nan")],
        },
        index=pd.to_datetime(
            ["2024-01-02 09:00:00", "2024-01-02 09:15:00", "2024-01-02 09:30:00"]
        ),
    )
    sig_df = SignalSeries(df, bar_size="15min")
    assert sig_df.at(datetime(2024, 1, 2, 9, 20)) is None
    assert sig_df.at(datetime(2024, 1, 2, 9, 30)) == {"rv": 12.5, "trend": 1.0}
    row_945 = sig_df.at(datetime(2024, 1, 2, 9, 45))
    assert row_945["rv"] == 16.0 and pd.isna(row_945["trend"])

    empty_df = SignalSeries(pd.DataFrame({"a": pd.Series(dtype=float)}), bar_size="5min")
    assert empty_df.at(datetime(2024, 1, 2, 9, 30)) is None

    with pytest.raises(TypeError, match="DataFrame"):
        sig_df.is_active(datetime(2024, 1, 2, 9, 30))
    with pytest.raises(TypeError, match="DataFrame"):
        sig_df.exit_reason(datetime(2024, 1, 2, 9, 30))
    with pytest.raises(TypeError, match="DataFrame"):
        ShortStraddle(entry_signal=sig_df)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="DataFrame"):
        ShortStraddle(exit_signal=sig_df)  # type: ignore[arg-type]
