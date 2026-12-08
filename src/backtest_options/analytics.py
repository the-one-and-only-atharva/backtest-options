"""Performance metrics, period breakdowns, Sharpe confidence intervals, and walk-forward splits."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict
from datetime import date, timedelta
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
from arch.bootstrap import (
    MovingBlockBootstrap,
    StationaryBootstrap,
    optimal_block_length,
)
from ml4t.diagnostic.evaluation import PortfolioAnalysis
from ml4t.diagnostic.evaluation.stats import (
    compute_expected_max_sharpe,
    compute_return_statistics,
)
from ml4t.diagnostic.evaluation.stats import (
    probabilistic_sharpe_ratio as _ml4t_psr,
)
from pydantic import Field, validate_call

from .models import DEFAULT_RISK_FREE_RATE, ExitReason, TradeRecord
from .utils.validation import MODEL_CONFIG, NonNegativeInt, PositiveInt


def sorted_equity(equity_df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``equity_df`` with ``timestamp`` parsed and sorted chronologically."""

    equity = equity_df.copy()
    equity["timestamp"] = pd.to_datetime(equity["timestamp"])
    return equity.sort_values("timestamp", kind="mergesort")


def drawdown_pct(equity_values: pd.Series) -> pd.Series:
    """Compute underwater drawdown percentage relative to running peak equity."""

    peak = equity_values.cummax()
    return ((equity_values - peak) / peak.replace(0.0, np.nan)) * 100.0


def daily_returns(equity: pd.DataFrame) -> np.ndarray:
    """Compute finite daily close-to-close equity returns from a sorted equity DataFrame."""

    daily_equity = equity.groupby(equity["timestamp"].dt.date, sort=True)[
        "equity"
    ].last()
    returns = daily_equity.pct_change().to_numpy(dtype=np.float64)
    return returns[np.isfinite(returns)]


def _max_losing_streak(pnls: Sequence[float] | pd.Series) -> int:
    """Return the longest consecutive sequence of non-positive trade PnLs."""

    best = 0
    current = 0
    for pnl in pnls:
        if pnl <= 0.0:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def _wall_clock_period(timestamps: pd.Series, freq: str) -> pd.Series:
    """Convert IST or naive timestamps to pandas ``Period`` labels without timezone shift."""

    naive = (
        timestamps.dt.tz_localize(None) if timestamps.dt.tz is not None else timestamps
    )
    return naive.dt.to_period(freq)


def probabilistic_sharpe_ratio(
    excess_returns: np.ndarray,
    *,
    benchmark_sharpe: float = 0.0,
) -> float:
    """Compute the Bailey and Lopez de Prado (2012) Probabilistic Sharpe Ratio on per-period returns."""

    r = np.asarray(excess_returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    if r.size < 3 or float(r.std(ddof=1)) <= 0.0:
        return 0.0

    sr, skew, kurt, _, n = compute_return_statistics(r)
    return float(
        _ml4t_psr(
            observed_sharpe=sr,
            benchmark_sharpe=benchmark_sharpe,
            n_samples=n,
            skewness=skew,
            kurtosis=kurt,
        )
    )


def deflated_sharpe_ratio(
    excess_returns: np.ndarray,
    *,
    n_trials: int,
    sr_variance: float,
) -> float:
    """Compute the Deflated Sharpe Ratio (2014), adjusting PSR for ``n_trials`` and ``sr_variance``."""

    if n_trials <= 1 or sr_variance <= 0.0:
        return probabilistic_sharpe_ratio(excess_returns, benchmark_sharpe=0.0)

    sr0 = float(compute_expected_max_sharpe(n_trials, sr_variance))
    return probabilistic_sharpe_ratio(excess_returns, benchmark_sharpe=sr0)


def build_dataframes(
    equity_curve: dict[str, list],
    trades: Sequence[TradeRecord],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert ``Portfolio.equity_curve`` and closed ``TradeRecord`` items into DataFrames."""

    equity_df = pd.DataFrame(equity_curve)
    trades_df = pd.DataFrame([asdict(trade) for trade in trades])
    return equity_df, trades_df


def compute_metrics(
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    initial_capital: float,
    *,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
) -> dict[str, Any]:
    """Compute portfolio and trade performance statistics."""

    if initial_capital <= 0.0:
        raise ValueError("initial_capital must be > 0")
    if equity_df.empty:
        return {"total_return_pct": 0.0, "total_trades": 0}

    equity = sorted_equity(equity_df)

    final_equity = float(equity["equity"].iloc[-1])
    net_pnl = final_equity - initial_capital
    total_return = net_pnl / initial_capital

    daily_ret = daily_returns(equity)

    days_elapsed = max(
        (equity["timestamp"].iloc[-1] - equity["timestamp"].iloc[0]).days, 1
    )
    years = days_elapsed / 365.25
    cagr = (
        (final_equity / initial_capital) ** (1.0 / years) - 1.0
        if final_equity > 0.0
        else -1.0
    )

    drawdown_inr = equity["equity"] - equity["equity"].cummax()
    max_dd_inr = float(drawdown_inr.min())
    raw_max_dd_pct = drawdown_pct(equity["equity"]).min()
    max_dd_pct = 0.0 if pd.isna(raw_max_dd_pct) else float(raw_max_dd_pct)

    if "used_margin" in equity.columns:
        valid_eq = equity[equity["equity"] > 0.0]
        peak_margin_pct = (
            float((valid_eq["used_margin"] / valid_eq["equity"]).max()) * 100.0
            if not valid_eq.empty
            else 0.0
        )
    else:
        peak_margin_pct = 0.0

    n_days = len(daily_ret)
    if n_days > 1:
        stats = PortfolioAnalysis(
            daily_ret, risk_free=risk_free_rate, periods_per_year=252
        ).compute_summary_stats()
        annual_vol = float(stats.annual_volatility) if math.isfinite(stats.annual_volatility) else 0.0
        sharpe = float(stats.sharpe_ratio) if math.isfinite(stats.sharpe_ratio) else 0.0
        sortino = float(stats.sortino_ratio) if math.isfinite(stats.sortino_ratio) else 0.0
    else:
        annual_vol = sharpe = sortino = 0.0

    excess_daily = daily_ret - (risk_free_rate / 252.0)
    sharpe_t_stat = sharpe * math.sqrt(n_days / 252.0) if n_days > 0 else 0.0
    psr = probabilistic_sharpe_ratio(excess_daily)

    if "used_margin" in equity.columns:
        active_mask = (
            equity["open_positions"] > 0
            if "open_positions" in equity.columns
            else equity["used_margin"] > 0.0
        )
        active_margin = equity.loc[active_mask, "used_margin"]
        avg_margin = float(active_margin.mean()) if not active_margin.empty else 0.0
    elif len(trades_df) > 0 and "margin" in trades_df.columns:
        avg_margin = float(trades_df["margin"].mean())
    else:
        avg_margin = 0.0
    return_on_avg_margin = (net_pnl / avg_margin) * 100.0 if avg_margin > 0.0 else 0.0

    cagr_pct = cagr * 100.0
    calmar = (cagr_pct / abs(max_dd_pct)) if max_dd_pct < 0.0 else 0.0

    total_trades = len(trades_df)
    if total_trades > 0:
        wins = trades_df[trades_df["net_pnl"] > 0.0]["net_pnl"]
        losses = trades_df[trades_df["net_pnl"] <= 0.0]["net_pnl"]
        win_rate = len(wins) / total_trades * 100.0
        avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
        avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
        payoff_ratio = (
            avg_win / abs(avg_loss)
            if avg_loss < 0.0
            else (math.inf if avg_win > 0.0 else 0.0)
        )
        gross_profit = float(wins.sum())
        gross_loss = abs(float(losses.sum()))
        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > 0.0
            else (math.inf if gross_profit > 0.0 else 0.0)
        )
        gross_pnl = float(trades_df["gross_pnl"].sum())
        expectancy = float(trades_df["net_pnl"].mean())
        total_costs = (
            float(trades_df["costs"].sum()) if "costs" in trades_df.columns else 0.0
        )
        total_slippage = (
            float(trades_df["slippage"].sum())
            if "slippage" in trades_df.columns
            else 0.0
        )
        # TradeRecord.gross_pnl is already pre-cost and pre-slippage.
        friction_drag_pct = (
            ((total_costs + total_slippage) / gross_pnl) * 100.0
            if gross_pnl > 0.0
            else 0.0
        )
        margin_calls = int((trades_df["exit_reason"] == ExitReason.MARGIN_CALL).sum())
        best_trade = float(trades_df["net_pnl"].max())
        worst_trade = float(trades_df["net_pnl"].min())
        losing_streak = _max_losing_streak(trades_df["net_pnl"])
        hold_seconds = (
            pd.to_datetime(trades_df["exit_time"])
            - pd.to_datetime(trades_df["entry_time"])
        ).dt.total_seconds()
        avg_hold_days = float(hold_seconds.mean() / 86400.0)
        exit_reasons = {
            str(k): int(v) for k, v in trades_df["exit_reason"].value_counts().items()
        }
    else:
        win_rate = avg_win = avg_loss = payoff_ratio = profit_factor = 0.0
        gross_pnl = expectancy = total_costs = best_trade = worst_trade = 0.0
        total_slippage = friction_drag_pct = 0.0
        margin_calls = 0
        losing_streak = 0
        avg_hold_days = 0.0
        exit_reasons = {}

    return {
        "start_date": str(equity["timestamp"].iloc[0].date()),
        "end_date": str(equity["timestamp"].iloc[-1].date()),
        "initial_capital": initial_capital,
        "final_equity": final_equity,
        "gross_pnl": gross_pnl,
        "net_pnl": net_pnl,
        "total_return_pct": total_return * 100.0,
        "return_on_avg_margin_pct": return_on_avg_margin,
        "avg_margin_inr": avg_margin,
        "peak_margin_pct": peak_margin_pct,
        "cagr_pct": cagr_pct,
        "ann_vol_pct": annual_vol * 100.0,
        "sharpe": sharpe,
        "sharpe_t_stat": sharpe_t_stat,
        "psr": psr,
        "sortino": sortino,
        "calmar": calmar,
        "max_drawdown_pct": max_dd_pct,
        "max_drawdown_inr": max_dd_inr,
        "total_trades": total_trades,
        "win_rate_pct": win_rate,
        "payoff_ratio": payoff_ratio,
        "profit_factor": profit_factor,
        "avg_win_inr": avg_win,
        "avg_loss_inr": avg_loss,
        "best_trade_inr": best_trade,
        "worst_trade_inr": worst_trade,
        "max_losing_streak": losing_streak,
        "avg_hold_days": avg_hold_days,
        "expectancy_inr": expectancy,
        "total_costs_inr": total_costs,
        "total_slippage_inr": total_slippage,
        "friction_drag_pct": friction_drag_pct,
        "margin_calls": margin_calls,
        "exit_reasons": exit_reasons,
    }


def period_breakdown(
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    freq: str = "Y",
    *,
    initial_capital: float | None = None,
) -> pd.DataFrame:
    """Compute per-period equity return, max drawdown, trade count, net PnL, and win rate."""

    if initial_capital is not None and initial_capital <= 0.0:
        raise ValueError("initial_capital must be > 0")
    if equity_df.empty:
        return pd.DataFrame()

    eq = sorted_equity(equity_df)
    eq["period"] = _wall_clock_period(eq["timestamp"], freq)

    has_trades = not trades_df.empty
    if has_trades:
        tr = trades_df.copy()
        tr["period"] = _wall_clock_period(pd.to_datetime(tr["exit_time"]), freq)

    rows = []
    prev_end_eq: float | None = initial_capital
    for period, grp in eq.groupby("period", sort=True):
        start_eq = (
            prev_end_eq if prev_end_eq is not None else float(grp["equity"].iloc[0])
        )
        end_eq = float(grp["equity"].iloc[-1])
        prev_end_eq = end_eq
        ret_pct = ((end_eq / start_eq) - 1.0) * 100.0 if start_eq > 0.0 else 0.0

        raw_dd = drawdown_pct(grp["equity"]).min()
        dd_pct = 0.0 if pd.isna(raw_dd) else float(raw_dd)

        if has_trades:
            t_grp = tr[tr["period"] == period]
            n_tr = len(t_grp)
            net_p = float(t_grp["net_pnl"].sum()) if n_tr > 0 else 0.0
            win_r = float((t_grp["net_pnl"] > 0.0).mean() * 100.0) if n_tr > 0 else 0.0
        else:
            n_tr = 0
            net_p = 0.0
            win_r = 0.0

        rows.append(
            {
                "period": str(period),
                "start_equity": round(start_eq, 2),
                "end_equity": round(end_eq, 2),
                "return_pct": round(ret_pct, 2),
                "max_dd_pct": round(dd_pct, 2),
                "trades": n_tr,
                "net_pnl": round(net_p, 2),
                "win_rate_pct": round(win_r, 2),
            }
        )
    return pd.DataFrame(rows)


def _ann_sharpe(sample: np.ndarray) -> np.ndarray:
    """Return annualized Sharpe ratio as a 1-element array for ``arch`` bootstrap ``apply``."""

    std = float(sample.std(ddof=1))
    return np.array([(float(sample.mean()) / std) * math.sqrt(252.0) if std > 0.0 else 0.0])


@validate_call(config=MODEL_CONFIG)
def bootstrap_sharpe_ci(
    equity_df: pd.DataFrame,
    *,
    block: PositiveInt | None = 21,
    n_boot: PositiveInt = 2000,
    seed: int = 0,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    alpha: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.05,
    method: Literal["moving_block", "stationary"] = "moving_block",
) -> dict[str, float]:
    """Block bootstrap confidence interval for annualized daily excess Sharpe ratio."""

    if equity_df.empty:
        return {"lo": 0.0, "median": 0.0, "hi": 0.0}

    eq = sorted_equity(equity_df)
    daily_ret = daily_returns(eq)
    n = len(daily_ret)
    if n < 2:
        return {"lo": 0.0, "median": 0.0, "hi": 0.0}

    excess = daily_ret - (risk_free_rate / 252.0)
    if block is None:
        if n < 12:
            b = max(1, min(n, round(n ** (1.0 / 3.0))))
        else:
            try:
                opt_col = "circular" if method == "moving_block" else "stationary"
                opt = float(optimal_block_length(excess)[opt_col].iloc[0])
                b = max(1, min(n, round(opt))) if math.isfinite(opt) else 1
            except ValueError:
                b = max(1, min(n, round(n ** (1.0 / 3.0))))
    else:
        b = min(int(block), n)

    bs = (
        MovingBlockBootstrap(b, excess, seed=seed)
        if method == "moving_block"
        else StationaryBootstrap(b, excess, seed=seed)
    )
    sharpes = bs.apply(_ann_sharpe, reps=n_boot)[:, 0]
    half_alpha = 50.0 * alpha
    lo, med, hi = np.percentile(sharpes, [half_alpha, 50.0, 100.0 - half_alpha])
    return {"lo": float(lo), "median": float(med), "hi": float(hi)}


@validate_call
def walk_forward_splits(
    start_date: date,
    end_date: date,
    *,
    train_days: PositiveInt,
    test_days: PositiveInt,
    embargo_days: NonNegativeInt,
    max_dte: int | None = None,
    step_days: PositiveInt | None = None,
    expanding: bool = False,
) -> list[tuple[tuple[date, date], tuple[date, date]]]:
    """Generate ``((train_start, train_end), (test_start, test_end))`` calendar splits."""

    if start_date > end_date:
        raise ValueError("start_date must be <= end_date")
    if max_dte is not None and embargo_days < max_dte:
        raise ValueError(
            f"embargo_days ({embargo_days}) must be >= max_dte ({max_dte}) "
            "to prevent open options from spanning the split boundary"
        )

    step = test_days if step_days is None else step_days
    splits: list[tuple[tuple[date, date], tuple[date, date]]] = []
    cur_train_end = start_date + timedelta(days=train_days - 1)
    while True:
        cur_train_start = start_date if expanding else cur_train_end - timedelta(days=train_days - 1)
        test_start = cur_train_end + timedelta(days=embargo_days + 1)
        if test_start > end_date:
            break
        test_end = min(end_date, test_start + timedelta(days=test_days - 1))
        splits.append(((cur_train_start, cur_train_end), (test_start, test_end)))
        cur_train_end = cur_train_end + timedelta(days=step)

    return splits


__all__ = [
    "bootstrap_sharpe_ci",
    "build_dataframes",
    "compute_metrics",
    "daily_returns",
    "deflated_sharpe_ratio",
    "drawdown_pct",
    "period_breakdown",
    "probabilistic_sharpe_ratio",
    "sorted_equity",
    "walk_forward_splits",
]
