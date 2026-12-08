"""Parquet-backed loader that streams Nifty 50 option chain snapshots."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from .models import CHAIN_DTYPE, ChainSnapshot, is_monthly_symbol
from .utils.time import IST, TZ_NAME, parse_date

_OPTION_AGGS = (
    pl.col("option_type").first(),
    pl.col("strike").first(),
    pl.col("close").last(),
    pl.col("volume").sum(),
    pl.col("implied_volatility").last(),
    pl.col("delta").last(),
    pl.col("gamma").last(),
    pl.col("theta").last(),
    pl.col("vega").last(),
)
_OPTION_COLS = [
    "timestamp",
    "symbol",
    "option_type",
    "strike",
    "close",
    "volume",
    "implied_volatility",
    "delta",
    "gamma",
    "theta",
    "vega",
]
_OPTION_COLUMN_TYPES: dict[str, pl.DataType] = {
    "strike": pl.Float64,
    "close": pl.Float64,
    "volume": pl.Int64,
    "implied_volatility": pl.Float64,
    "delta": pl.Float64,
    "gamma": pl.Float64,
    "theta": pl.Float64,
    "vega": pl.Float64,
}


def _to_polars_freq(freq: str) -> str:
    """Convert Pandas-style frequency strings (e.g. ``'5min'``, ``'1D'``) to Polars durations."""

    f = freq.strip().lower()
    return f[:-2] if f.endswith("min") else f


def _scan_with_ist_bounds(
    source: Path | list[Path],
    columns: list[str],
    start_ts: datetime | None,
    end_ts: datetime | None,
    *,
    end_inclusive: bool = True,
    column_types: dict[str, pl.DataType] | None = None,
) -> pl.LazyFrame:
    """Scan Parquet with timezone-aware pushdown and normalize ``timestamp`` to IST."""

    if column_types:
        first_file = source[0] if isinstance(source, list) else source
        first_schema = pl.scan_parquet(first_file).collect_schema()
        schema = {col: column_types.get(col, first_schema[col]) for col in columns}
        lf = pl.scan_parquet(
            source,
            schema=schema,
            extra_columns="ignore",
            cast_options=pl.ScanCastOptions(
                integer_cast=["upcast", "allow-float"],
                float_cast="upcast",
            ),
        ).select(columns)
        tz = getattr(schema["timestamp"], "time_zone", None)
    else:
        lf = pl.scan_parquet(source).select(columns)
        tz = getattr(lf.collect_schema()["timestamp"], "time_zone", None)
    if start_ts is not None:
        lo = start_ts.replace(tzinfo=None) if tz is None else start_ts
        lf = lf.filter(pl.col("timestamp") >= lo)
    if end_ts is not None:
        hi = end_ts.replace(tzinfo=None) if tz is None else end_ts
        lf = lf.filter(pl.col("timestamp") <= hi if end_inclusive else pl.col("timestamp") < hi)

    ts_expr = pl.col("timestamp").dt.cast_time_unit("us")
    if tz is None:
        ts_expr = ts_expr.dt.replace_time_zone(TZ_NAME)
    elif tz != TZ_NAME:
        ts_expr = ts_expr.dt.convert_time_zone(TZ_NAME)
    return lf.with_columns(ts_expr.alias("timestamp"))


class _ExpiryTable:
    """Compressed sparse row table of all quotes for a single expiry date."""

    __slots__ = ("data", "epoch_to_row_idx", "expiry", "indptr", "is_monthly")

    def __init__(self, expiry: date, df: pl.DataFrame):
        self.expiry = expiry
        df = df.sort(["timestamp", "option_type", "strike"])

        epochs = df["timestamp"].dt.epoch("s").to_numpy()
        unique_ts, row_starts = np.unique(epochs, return_index=True)
        self.epoch_to_row_idx: dict[int, int] = {int(ts): row for row, ts in enumerate(unique_ts)}
        self.indptr: np.ndarray = np.append(row_starts, len(epochs))

        uniques = df["symbol"].unique().to_list()
        self.is_monthly: bool = bool(uniques and is_monthly_symbol(str(uniques[0])))
        interned = {u: sys.intern(str(u)) for u in uniques}

        data = np.empty(len(df), dtype=CHAIN_DTYPE)
        data["symbol"] = [interned[s] for s in df["symbol"].to_list()]
        data["strike"] = df["strike"].to_numpy()
        data["option_type"] = df["option_type"].to_numpy()
        data["close"] = df["close"].cast(pl.Float64).to_numpy()
        data["volume"] = df["volume"].fill_null(0).cast(pl.Int64).to_numpy()
        for dst, src in (
            ("iv", "implied_volatility"),
            ("delta", "delta"),
            ("gamma", "gamma"),
            ("theta", "theta"),
            ("vega", "vega"),
        ):
            data[dst] = df[src].cast(pl.Float64, strict=False).fill_null(float("nan")).to_numpy()
        self.data: np.ndarray = data

    def quotes_at(self, epoch: int) -> np.ndarray | None:
        """Return quotes at ``epoch`` seconds, or None if absent."""

        row = self.epoch_to_row_idx.get(epoch)
        return None if row is None else self.data[self.indptr[row] : self.indptr[row + 1]]


class NiftyParquetData:
    """Market data source that yields ``ChainSnapshot`` objects from local parquet files."""

    def __init__(
        self,
        data_dir: str | Path = "data",
        start_date: str | date | None = None,
        end_date: str | date | None = None,
        freq: str = "1min",
        max_dte: int = 45,
    ):
        self.data_dir = Path(data_dir)
        self.start_date = parse_date(start_date)
        self.end_date = parse_date(end_date)
        self.freq = freq
        self._is_1min = self.freq.lower() == "1min"
        self._is_daily = self.freq.upper() == "1D"
        self.max_dte = max_dte

        self.options_dir = self.data_dir / "options"
        self.spot_path = self.data_dir / "spot" / "nifty_1m_spot.parquet"

        if not self.options_dir.is_dir():
            raise FileNotFoundError(f"Options directory not found: {self.options_dir}")
        if not self.spot_path.is_file():
            raise FileNotFoundError(f"Spot parquet file not found: {self.spot_path}")

        self._spot_df = self._load_spot_frame(self.start_date, self.end_date, self.freq)
        self._spot_dates = self._spot_df["date"].to_list()
        self._spot_epochs = self._spot_df["epoch"].to_list()
        self._day_to_spot_ts = (
            dict(zip(self._spot_dates, self._spot_df["timestamp"].to_list(), strict=True))
            if self._is_daily
            else {}
        )
        self._expiry_dirs = self._discover_expiries()

    def _resample(
        self,
        df: pl.DataFrame,
        agg_exprs: tuple[pl.Expr, ...],
        group_cols: tuple[str, ...] = (),
        *,
        freq: str | None = None,
    ) -> pl.DataFrame:
        """Resample a timestamped DataFrame into ``freq`` buckets (defaults to ``self.freq``)."""

        target_freq = self.freq if freq is None else freq
        if df.is_empty() or target_freq.lower() == "1min":
            return df

        df = df.sort([*group_cols, "timestamp"])
        if target_freq.upper() == "1D":
            return (
                df.with_columns(pl.col("timestamp").dt.date().alias("_date"))
                .group_by([*group_cols, "_date"], maintain_order=True)
                .agg(pl.col("timestamp").last(), *agg_exprs)
                .drop("_date")
            )

        return df.group_by_dynamic(
            "timestamp",
            every=_to_polars_freq(target_freq),
            group_by=list(group_cols) or None,
            closed="left",
            label="right",
        ).agg(*agg_exprs)

    def _load_spot_frame(
        self,
        start_date: date | None,
        end_date: date | None,
        freq: str,
    ) -> pl.DataFrame:
        """Load, date-filter, and resample the Nifty spot price series."""

        start_ts = datetime.combine(start_date, time.min, tzinfo=IST) if start_date else None
        end_ts = (
            datetime.combine(end_date + timedelta(days=1), time.min, tzinfo=IST)
            if end_date
            else None
        )
        spot = (
            _scan_with_ist_bounds(self.spot_path, ["timestamp", "close"], start_ts, end_ts, end_inclusive=False)
            .sort("timestamp")
            .unique(subset=["timestamp"], keep="last", maintain_order=True)
            .collect()
        )
        spot = self._resample(spot, (pl.col("close").last(),), freq=freq).sort("timestamp")
        return spot.with_columns(
            pl.col("timestamp").dt.date().alias("date"),
            pl.col("timestamp").dt.epoch("s").alias("epoch"),
        )

    def spot_series(
        self,
        freq: str | None = None,
        lookback_days: int = 0,
    ) -> pd.Series:
        """Return a causal IST-indexed spot close series for signal calculation."""

        if lookback_days < 0:
            raise ValueError("lookback_days must be >= 0")

        effective_start = (
            self.start_date - timedelta(days=lookback_days)
            if self.start_date is not None and lookback_days > 0
            else self.start_date
        )
        df = self._load_spot_frame(
            effective_start,
            self.end_date,
            self.freq if freq is None else freq,
        )
        return pd.Series(
            df["close"].to_numpy().astype(np.float64),
            index=pd.DatetimeIndex(df["timestamp"].to_pandas(), name="timestamp"),
            name="close",
        )

    def _discover_expiries(self) -> dict[date, Path]:
        """Find expiry directories under ``options_dir`` overlapping the backtest date range."""

        if self._spot_df.is_empty():
            return {}

        first_day = self._spot_df["date"][0]
        last_day = self._spot_df["date"][-1] + timedelta(days=self.max_dte)

        expiry_dirs: dict[date, Path] = {}
        for child in sorted(self.options_dir.iterdir()):
            if not child.is_dir():
                continue
            try:
                expiry = date.fromisoformat(child.name)
            except ValueError:
                continue

            if first_day <= expiry <= last_day and any(child.glob("*.parquet")):
                expiry_dirs[expiry] = child

        return expiry_dirs

    def _load_expiry(self, expiry: date) -> _ExpiryTable | None:
        """Read, resample, align to spot timestamps, and index parquet files for ``expiry``."""

        active_start = datetime.combine(expiry - timedelta(days=self.max_dte + 1), time.min, tzinfo=IST)
        start_ts = max(self._spot_df["timestamp"][0] - timedelta(days=1), active_start)
        end_ts = min(
            self._spot_df["timestamp"][-1] + timedelta(days=1),
            datetime.combine(expiry, time(15, 35), tzinfo=IST),
        )

        files = sorted(self._expiry_dirs[expiry].glob("*.parquet"))
        df = _scan_with_ist_bounds(
            files,
            _OPTION_COLS,
            start_ts,
            end_ts,
            column_types=_OPTION_COLUMN_TYPES,
        ).collect()
        if df.is_empty():
            return None

        if self._is_1min:
            df = df.sort("timestamp").unique(subset=["timestamp", "symbol"], keep="last", maintain_order=True)
        else:
            df = self._resample(df, _OPTION_AGGS, group_cols=("symbol",))

        if self._is_daily:
            df = df.filter(pl.col("timestamp").dt.date().is_in(self._spot_dates))
            if not df.is_empty():
                df = df.with_columns(
                    pl.col("timestamp").dt.date().replace_strict(self._day_to_spot_ts).alias("timestamp")
                )
        else:
            df = df.filter(pl.col("timestamp").dt.epoch("s").is_in(self._spot_epochs))

        return None if df.is_empty() else _ExpiryTable(expiry, df)

    def _iter_snapshots(self) -> Iterator[ChainSnapshot]:
        """Stream ``ChainSnapshot`` objects chronologically using a sliding expiry cache."""

        sorted_expiries = sorted(self._expiry_dirs)
        cache: dict[date, _ExpiryTable | None] = {}

        for (current_day,), day_df in self._spot_df.group_by("date", maintain_order=True):
            max_exp = current_day + timedelta(days=self.max_dte)
            cache = {
                e: cache[e] if e in cache else self._load_expiry(e)
                for e in sorted_expiries
                if current_day <= e <= max_exp
            }
            tables = [t for t in cache.values() if t is not None]
            monthly_expiries = frozenset(t.expiry for t in tables if t.is_monthly)

            ts_list = day_df["timestamp"].to_list()
            epochs = day_df["epoch"].to_list()
            spots = day_df["close"].cast(pl.Float64).to_list()

            for ts, epoch, spot in zip(ts_list, epochs, spots):
                chains = {
                    t.expiry: chain
                    for t in tables
                    if (chain := t.quotes_at(epoch)) is not None
                }
                if chains:
                    yield ChainSnapshot(
                        timestamp=ts,
                        spot=spot,
                        chains=chains,
                        monthly_expiries=monthly_expiries,
                        _sorted_chains=True,
                    )

    def __iter__(self) -> Iterator[ChainSnapshot]:
        """Yield ``ChainSnapshot`` objects chronologically from parquet."""

        return self._iter_snapshots()

    def __repr__(self) -> str:
        parts = [f"data_dir={str(self.data_dir)!r}"]
        if self.start_date is not None:
            parts.append(f"start_date={self.start_date.isoformat()!r}")
        if self.end_date is not None:
            parts.append(f"end_date={self.end_date.isoformat()!r}")
        if self.freq != "1min":
            parts.append(f"freq={self.freq!r}")
        if self.max_dte != 45:
            parts.append(f"max_dte={self.max_dte!r}")
        return f"NiftyParquetData({', '.join(parts)})"
