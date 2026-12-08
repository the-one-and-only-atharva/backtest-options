"""Tests for NiftyParquetData resampling, daily alignment, and expiry caching."""

import shutil
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pytest

from backtest_options.data import NiftyParquetData
from backtest_options.utils.time import TZ_NAME


def _write_synthetic_dataset(
    root: Path,
    spot_rows: list[tuple[str, float]],
    option_rows_by_expiry: dict[str, list[dict]],
) -> None:
    spot_dir = root / "spot"
    spot_dir.mkdir(parents=True, exist_ok=True)
    spot_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime([ts for ts, _ in spot_rows]).tz_localize(TZ_NAME),
            "close": [px for _, px in spot_rows],
        }
    )
    spot_df.to_parquet(spot_dir / "nifty_1m_spot.parquet", index=False)

    for exp_str, rows in option_rows_by_expiry.items():
        exp_dir = root / "options" / exp_str
        exp_dir.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(TZ_NAME)
        df.to_parquet(exp_dir / "chain.parquet", index=False)


def _opt_row(
    ts: str,
    symbol: str,
    strike: int,
    option_type: str,
    close: float,
    volume: int,
    iv: float = 15.0,
    delta: float = 0.5,
) -> dict:
    return {
        "timestamp": ts,
        "symbol": symbol,
        "close": close,
        "volume": volume,
        "option_type": option_type,
        "strike": strike,
        "implied_volatility": iv,
        "delta": delta,
        "gamma": 0.002,
        "theta": -10.0,
        "vega": 8.0,
    }


def test_missing_paths_raise_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        NiftyParquetData(data_dir=tmp_path)

    (tmp_path / "options").mkdir()
    with pytest.raises(FileNotFoundError):
        NiftyParquetData(data_dir=tmp_path)


def test_causal_5min_resampling_and_passthrough_1min(tmp_path: Path) -> None:
    spot_rows = [
        ("2024-01-02 09:15:00", 22000.0),
        ("2024-01-02 09:16:00", 22010.0),
        ("2024-01-02 09:19:00", 22020.0),
        ("2024-01-02 09:20:00", 22030.0),
        ("2024-01-02 09:24:00", 22040.0),
        ("2024-01-03 09:15:00", 22100.0),
    ]
    expiry = "2024-01-04"
    sym = "NSE:NIFTY2410422000CE"
    opt_rows = [
        _opt_row("2024-01-02 09:15:00", sym, 22000, "CE", 100.0, 10, iv=14.0, delta=0.50),
        _opt_row("2024-01-02 09:16:00", sym, 22000, "CE", 105.0, 20, iv=14.5, delta=0.51),
        _opt_row("2024-01-02 09:19:00", sym, 22000, "CE", 110.0, 30, iv=15.0, delta=0.52),
        _opt_row("2024-01-02 09:20:00", sym, 22000, "CE", 115.0, 40, iv=15.5, delta=0.53),
        _opt_row("2024-01-02 09:24:00", sym, 22000, "CE", 120.0, 50, iv=16.0, delta=0.54),
        _opt_row("2024-01-03 09:15:00", sym, 22000, "CE", 130.0, 60, iv=17.0, delta=0.55),
    ]
    _write_synthetic_dataset(tmp_path, spot_rows, {expiry: opt_rows})

    snaps_1m = list(
        NiftyParquetData(
            data_dir=tmp_path,
            start_date="2024-01-02",
            end_date="2024-01-02",
            freq="1min",
            max_dte=10,
        )
    )
    assert len(snaps_1m) == 5
    assert snaps_1m[0].timestamp.replace(tzinfo=None) == datetime(2024, 1, 2, 9, 15)
    assert snaps_1m[-1].spot == 22040.0

    # 5min buckets assign [09:15..09:19] -> 09:20 and [09:20..09:24] -> 09:25 (causal right edge)
    snaps_5m = list(
        NiftyParquetData(
            data_dir=tmp_path,
            start_date="2024-01-02",
            end_date="2024-01-02",
            freq="5min",
            max_dte=10,
        )
    )
    assert [s.timestamp.replace(tzinfo=None) for s in snaps_5m] == [
        datetime(2024, 1, 2, 9, 20),
        datetime(2024, 1, 2, 9, 25),
    ]
    assert [s.spot for s in snaps_5m] == [22020.0, 22040.0]

    exp_date = date(2024, 1, 4)
    q1 = snaps_5m[0].quote_by_strike(exp_date, 22000, "CE")
    q2 = snaps_5m[1].quote_by_strike(exp_date, 22000, "CE")
    assert q1 is not None and q1.close == 110.0 and q1.volume == 60 and q1.iv == 15.0
    assert q2 is not None and q2.close == 120.0 and q2.volume == 90 and q2.delta == 0.54


def test_daily_resampling_and_sliding_max_dte_cache(tmp_path: Path) -> None:
    spot_rows = [
        ("2024-01-02 09:15:00", 22000.0),
        ("2024-01-02 15:29:00", 22050.0),
        ("2024-01-03 09:15:00", 22100.0),
        ("2024-01-03 15:29:00", 22150.0),
    ]
    exp_near = "2024-01-02"  # 0 DTE on Jan 2, expired on Jan 3
    exp_far = "2024-01-11"   # 9 DTE on Jan 2 (> max_dte=8), 8 DTE on Jan 3 (<= max_dte=8)
    _write_synthetic_dataset(
        tmp_path,
        spot_rows,
        {
            exp_near: [
                _opt_row("2024-01-02 09:15:00", "NSE:NIFTY2410222000CE", 22000, "CE", 40.0, 100),
                _opt_row("2024-01-02 15:29:00", "NSE:NIFTY2410222000CE", 22000, "CE", 50.0, 250),
            ],
            exp_far: [
                _opt_row("2024-01-02 15:29:00", "NSE:NIFTY2411122000CE", 22000, "CE", 200.0, 80),
                _opt_row("2024-01-03 09:15:00", "NSE:NIFTY2411122000CE", 22000, "CE", 180.0, 120),
                _opt_row("2024-01-03 15:29:00", "NSE:NIFTY2411122000CE", 22000, "CE", 170.0, 180),
            ],
        },
    )

    snaps_daily = list(
        NiftyParquetData(data_dir=tmp_path, freq="1D", max_dte=8)
    )
    assert len(snaps_daily) == 2

    day1, day2 = snaps_daily
    assert day1.timestamp.replace(tzinfo=None) == datetime(2024, 1, 2, 15, 29)
    assert day1.spot == 22050.0
    assert day1.expiries() == [date(2024, 1, 2)]
    q_near = day1.quote_by_strike(date(2024, 1, 2), 22000, "CE")
    assert q_near is not None and q_near.close == 50.0 and q_near.volume == 350

    assert day2.timestamp.replace(tzinfo=None) == datetime(2024, 1, 3, 15, 29)
    assert day2.spot == 22150.0
    assert day2.expiries() == [date(2024, 1, 11)]
    q_far = day2.quote_by_strike(date(2024, 1, 11), 22000, "CE")
    assert q_far is not None and q_far.close == 170.0 and q_far.volume == 300


def test_preload_caches_snapshots_and_clean_repr(tmp_path: Path) -> None:
    spot_rows = [
        ("2024-01-02 09:15:00", 22000.0),
        ("2024-01-02 09:19:00", 22020.0),
        ("2024-01-02 09:20:00", 22030.0),
        ("2024-01-02 09:24:00", 22040.0),
    ]
    expiry = "2024-01-04"
    sym = "NSE:NIFTY2410422000CE"
    opt_rows = [
        _opt_row("2024-01-02 09:15:00", sym, 22000, "CE", 100.0, 10),
        _opt_row("2024-01-02 09:19:00", sym, 22000, "CE", 110.0, 30),
        _opt_row("2024-01-02 09:20:00", sym, 22000, "CE", 115.0, 40),
        _opt_row("2024-01-02 09:24:00", sym, 22000, "CE", 120.0, 50),
    ]
    _write_synthetic_dataset(tmp_path, spot_rows, {expiry: opt_rows})

    data = NiftyParquetData(
        data_dir=tmp_path,
        start_date="2024-01-02",
        end_date="2024-01-02",
        freq="5min",
        max_dte=10,
    )
    rep = repr(data)
    assert rep.startswith("NiftyParquetData(")
    assert "freq='5min'" in rep
    assert "max_dte=10" in rep

    snaps = list(data)
    assert len(snaps) == 2
    assert snaps[0].date == date(2024, 1, 2)


def test_spot_series_tz_naive_parquet_and_sorted_lookups(tmp_path: Path) -> None:
    # Write tz-naive timestamps to verify _load_expiry handles Parquet pushdown
    spot_dir = tmp_path / "spot"
    spot_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2024-01-01 09:15:00",
                    "2024-01-01 15:29:00",
                    "2024-01-02 09:15:00",
                    "2024-01-02 15:29:00",
                ]
            ),
            "close": [21900.0, 21950.0, 22000.0, 22050.0],
        }
    ).to_parquet(spot_dir / "nifty_1m_spot.parquet", index=False)

    exp_dir = tmp_path / "options" / "2024-01-25"
    exp_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            _opt_row("2024-01-02 09:15:00", "NSE:NIFTY24JAN22100CE", 22100, "CE", 90.0, 20),
            _opt_row("2024-01-02 09:15:00", "NSE:NIFTY24JAN21900PE", 21900, "PE", 85.0, 30),
            _opt_row("2024-01-02 09:15:00", "NSE:NIFTY24JAN22000CE", 22000, "CE", 140.0, 40),
        ]
    ).assign(
        timestamp=lambda frame: pd.to_datetime(frame["timestamp"])
    ).to_parquet(exp_dir / "chain.parquet", index=False)

    data = NiftyParquetData(
        data_dir=tmp_path, start_date="2024-01-02", end_date="2024-01-02", freq="1min", max_dte=30
    )
    spot_1d = data.spot_series(freq="1D", lookback_days=2)
    assert len(spot_1d) == 2
    assert list(spot_1d.to_numpy()) == [21950.0, 22050.0]

    with pytest.raises(ValueError, match="lookback_days"):
        data.spot_series(lookback_days=-1)

    snaps = list(data)
    assert len(snaps) == 1
    snap = snaps[0]
    exp = date(2024, 1, 25)
    assert snap.is_monthly_expiry(exp) is True
    assert snap.quote_by_strike(exp, 22000, "CE").close == 140.0  # type: ignore[union-attr]
    assert snap.quote_by_strike(exp, 21900, "PE").close == 85.0  # type: ignore[union-attr]
    assert snap.quote_by_strike(exp, 22500, "CE") is None


def test_1min_case_insensitive_and_deduplicated(tmp_path: Path) -> None:
    spot_rows = [
        ("2024-01-02 09:15:00", 22000.0),
        ("2024-01-02 09:16:00", 22010.0),
    ]
    expiry = "2024-01-04"
    sym = "NSE:NIFTY2410422000CE"
    opt_rows = [
        _opt_row("2024-01-02 09:15:00", sym, 22000, "CE", 100.0, 10),
        _opt_row("2024-01-02 09:15:00", sym, 22000, "CE", 105.0, 20),
        _opt_row("2024-01-02 09:16:00", sym, 22000, "CE", 110.0, 30),
    ]
    _write_synthetic_dataset(tmp_path, spot_rows, {expiry: opt_rows})

    snaps = list(
        NiftyParquetData(
            data_dir=tmp_path,
            start_date="2024-01-02",
            end_date="2024-01-02",
            freq="1MIN",
            max_dte=10,
        )
    )
    assert [s.timestamp.replace(tzinfo=None) for s in snaps] == [
        datetime(2024, 1, 2, 9, 15),
        datetime(2024, 1, 2, 9, 16),
    ]
    q0 = snaps[0].quote_by_strike(date(2024, 1, 4), 22000, "CE")
    assert q0 is not None and q0.close == 105.0


def test_mixed_numeric_schemas_across_expiry_files(tmp_path: Path) -> None:
    """Verify multi-file expiry scans cast Int64 and Float64 Greek columns uniformly."""

    spot_dir = tmp_path / "spot"
    spot_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-01-02 09:15:00"]).tz_localize(TZ_NAME),
            "close": [22000.0],
        }
    ).to_parquet(spot_dir / "nifty_1m_spot.parquet", index=False)

    exp_dir = tmp_path / "options" / "2024-01-04"
    exp_dir.mkdir(parents=True, exist_ok=True)

    int_row = _opt_row("2024-01-02 09:15:00", "NSE:NIFTY2410421000CE", 21000, "CE", 1000.0, 10)
    int_row["delta"] = 0
    int_row["gamma"] = 0
    df_int = pd.DataFrame([int_row])
    df_int["timestamp"] = pd.to_datetime(df_int["timestamp"]).dt.tz_localize(TZ_NAME)
    df_int["delta"] = df_int["delta"].astype("int64")
    df_int["gamma"] = df_int["gamma"].astype("int64")
    df_int.to_parquet(exp_dir / "a_int.parquet", index=False)

    float_row = _opt_row("2024-01-02 09:15:00", "NSE:NIFTY2410422000CE", 22000, "CE", 140.0, 20, delta=0.5)
    df_float = pd.DataFrame([float_row])
    df_float["timestamp"] = pd.to_datetime(df_float["timestamp"]).dt.tz_localize(TZ_NAME)
    df_float.to_parquet(exp_dir / "b_float.parquet", index=False)

    snaps = list(
        NiftyParquetData(
            data_dir=tmp_path,
            start_date="2024-01-02",
            end_date="2024-01-02",
            freq="1min",
            max_dte=10,
        )
    )
    assert len(snaps) == 1
    exp = date(2024, 1, 4)
    q_int = snaps[0].quote_by_strike(exp, 21000, "CE")
    q_float = snaps[0].quote_by_strike(exp, 22000, "CE")
    assert q_int is not None and q_int.delta == 0.0 and q_int.gamma == 0.0
    assert q_float is not None and q_float.delta == 0.5 and q_float.gamma == 0.002
