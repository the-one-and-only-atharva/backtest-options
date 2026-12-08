"""Backtest runner, result container, and strategy comparison."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .analytics import (
    bootstrap_sharpe_ci,
    build_dataframes,
    compute_metrics,
    daily_returns,
    deflated_sharpe_ratio,
    period_breakdown,
    sorted_equity,
)
from .calendar import MarketCalendar
from .data import NiftyParquetData
from .engine import BacktestEngine
from .margin import MarginManager, NSEMarginModel
from .models import DEFAULT_RISK_FREE_RATE, ChainSnapshot
from .plotting import plot_results
from .portfolio import Portfolio
from .protocols import CostModel
from .risk import RiskRules
from .strategies import BaseStrategy, CompositeStrategy, Strategy, StrategyBook
from .utils.formatting import format_summary, format_summary_html

_UNSET: Any = object()
_RISK_RULE_FIELDS = frozenset(f.name for f in fields(RiskRules))

_COMPARISON_COLUMNS: tuple[str, ...] = (
    "total_return_pct",
    "cagr_pct",
    "sharpe",
    "psr",
    "dsr",
    "sortino",
    "calmar",
    "max_drawdown_pct",
    "total_trades",
    "win_rate_pct",
    "profit_factor",
    "net_pnl",
    "gross_pnl",
    "total_costs_inr",
    "total_slippage_inr",
    "friction_drag_pct",
    "return_on_avg_margin_pct",
    "peak_margin_pct",
    "margin_calls",
)
_INT_COMPARISON_COLUMNS = frozenset({"total_trades", "margin_calls"})


def _resolve_margin_manager(
    margin_manager: MarginManager | None,
    *,
    max_capital_util: float | None,
    max_capital_per_trade: float | None,
    risk_free_rate: float,
) -> MarginManager | None:
    """Build a fresh ``MarginManager`` per run from user config, or ``None`` if disabled."""

    def _with_rate(model: NSEMarginModel) -> NSEMarginModel:
        if (
            risk_free_rate != DEFAULT_RISK_FREE_RATE
            and model.risk_free_rate == DEFAULT_RISK_FREE_RATE
        ):
            return replace(model, risk_free_rate=risk_free_rate)
        return model

    cap_kwargs: dict[str, Any] = {"max_capital_per_trade": max_capital_per_trade}
    if max_capital_util is not None:
        cap_kwargs["max_capital_util"] = max_capital_util

    if margin_manager is _UNSET:
        return MarginManager(
            model=NSEMarginModel(risk_free_rate=risk_free_rate), **cap_kwargs
        )
    if margin_manager is None:
        return None
    if isinstance(margin_manager, MarginManager):
        if max_capital_util is not None or max_capital_per_trade is not None:
            raise ValueError(
                "Cannot pass both `margin_manager` and `max_capital_util` / `max_capital_per_trade`."
            )
        return MarginManager(
            model=_with_rate(margin_manager.model),
            max_capital_util=margin_manager.max_capital_util,
            max_capital_per_trade=margin_manager.max_capital_per_trade,
            execution_order=margin_manager.execution_order,
            track_ewma_vol=margin_manager.track_ewma_vol,
        )
    raise TypeError(
        "margin_manager must be a MarginManager, None, or omitted."
    )


def _resolve_risk_rules(
    risk_rules: RiskRules | None,
    *,
    default_rate: float = DEFAULT_RISK_FREE_RATE,
    **shortcuts: Any,
) -> RiskRules:
    """Resolve ``RiskRules`` from either an explicit instance or keyword shortcuts."""

    unknown = set(shortcuts) - _RISK_RULE_FIELDS
    if unknown:
        raise TypeError(f"Unexpected keyword argument(s): {', '.join(sorted(unknown))}")
    active = {key: val for key, val in shortcuts.items() if val is not None}
    if risk_rules is not None:
        if active:
            conflict_keys = ", ".join(sorted(active))
            raise ValueError(
                f"Cannot pass both `risk_rules` and risk shortcut argument(s): {conflict_keys}."
            )
        if (
            default_rate != DEFAULT_RISK_FREE_RATE
            and risk_rules.risk_free_rate == DEFAULT_RISK_FREE_RATE
        ):
            return replace(risk_rules, risk_free_rate=default_rate)
        return risk_rules
    return RiskRules(risk_free_rate=default_rate, **active)


def _walk_strategies(strategy: Strategy) -> Iterator[BaseStrategy]:
    """Yield every ``BaseStrategy`` node inside ``strategy`` (including books and composites)."""

    if isinstance(strategy, CompositeStrategy):
        yield strategy
        for comp in strategy.components:
            yield from _walk_strategies(comp)
    elif isinstance(strategy, StrategyBook):
        for member in strategy.strategies:
            yield from _walk_strategies(member)
    elif isinstance(strategy, BaseStrategy):
        yield strategy


@contextmanager
def _scoped_strategy_settings(
    strategy: Strategy,
    *,
    risk_free_rate: float,
    min_volume: int | None,
) -> Iterator[None]:
    """Temporarily apply runner-level ``risk_free_rate`` and ``min_volume`` to strategies."""

    saved: list[tuple[BaseStrategy, str, Any]] = []
    try:
        for strat in _walk_strategies(strategy):
            if (
                risk_free_rate != DEFAULT_RISK_FREE_RATE
                and strat.risk_free_rate == DEFAULT_RISK_FREE_RATE
            ):
                saved.append((strat, "risk_free_rate", strat.risk_free_rate))
                strat.risk_free_rate = risk_free_rate
            if min_volume is not None:
                saved.append((strat, "min_volume", strat.min_volume))
                strat.min_volume = min_volume
        yield
    finally:
        for strat, attr, old_val in reversed(saved):
            setattr(strat, attr, old_val)


@dataclass(slots=True)
class BacktestResult:
    """Container for portfolio outputs, DataFrames, and summary metrics."""

    portfolio: Portfolio
    equity_df: pd.DataFrame
    trades_df: pd.DataFrame
    metrics: dict[str, Any]
    strategy_name: str = ""
    strategy_repr: str = ""

    def summary(self) -> str:
        """Return a plain-text performance report."""

        return format_summary(self.metrics)

    def _repr_html_(self) -> str:
        """Render an HTML summary table for Jupyter notebooks."""

        return format_summary_html(
            self.metrics,
            title=self.strategy_name or "Backtest Result",
            strategy_repr=self.strategy_repr or None,
        )

    def plot(
        self,
        title: str | None = None,
        save_path: str | Path | None = None,
        show: bool = True,
    ):
        """Plot equity curve, drawdown %, and per-trade PnL."""

        return plot_results(
            self.equity_df,
            self.trades_df,
            title=title or self.strategy_name or "Backtest Performance",
            save_path=save_path,
            show=show,
        )

    def period_breakdown(self, freq: str = "Y") -> pd.DataFrame:
        """Compute yearly (``'Y'``) or monthly (``'M'``) performance breakdown."""

        return period_breakdown(
            self.equity_df,
            self.trades_df,
            freq=freq,
            initial_capital=self.portfolio.initial_capital,
        )

    def sharpe_ci(self, **kwargs: Any) -> dict[str, float]:
        """Compute a block bootstrap confidence interval for daily Sharpe."""

        return bootstrap_sharpe_ci(self.equity_df, **kwargs)

    def save(self, out_dir: str | Path) -> Path:
        """Write ``equity_curve.csv`` and ``trades.csv`` to ``out_dir``."""

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        self.equity_df.to_csv(out_path / "equity_curve.csv", index=False)
        self.trades_df.to_csv(out_path / "trades.csv", index=False)
        return out_path


def run_backtest(
    strategy: Strategy,
    data: Iterable[ChainSnapshot] | None = None,
    *,
    data_dir: str | Path = "data",
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    freq: str = "1min",
    max_dte: int = 45,
    capital: float = 1_000_000.0,
    risk_rules: RiskRules | None = None,
    cost_model: CostModel | None = None,
    margin_manager: MarginManager | None = _UNSET,
    max_capital_util: float | None = None,
    max_capital_per_trade: float | None = None,
    lot_size: int | None = None,
    remargin_interval_minutes: int | None = 15,
    close_open_at_end: bool = True,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    **risk_kwargs: Any,
) -> BacktestResult:
    """Run a strategy with NSE costs, slippage, and margin enabled.

    Builds a fresh ``Portfolio`` and ``MarginManager`` on each call so repeated
    notebook runs never carry over prior positions, cash, or EWMA state.
    Any extra keyword arguments (e.g. ``profit_target_pct``, ``stop_loss_pct``,
    ``min_volume``) are forwarded to ``RiskRules``.
    """

    if capital <= 0.0:
        raise ValueError("capital must be > 0")

    resolved_margin = _resolve_margin_manager(
        margin_manager,
        max_capital_util=max_capital_util,
        max_capital_per_trade=max_capital_per_trade,
        risk_free_rate=risk_free_rate,
    )
    resolved_rules = _resolve_risk_rules(
        risk_rules,
        default_rate=risk_free_rate,
        **risk_kwargs,
    )
    market_data: Iterable[ChainSnapshot] = (
        data
        if data is not None
        else NiftyParquetData(
            data_dir=data_dir,
            start_date=start_date,
            end_date=end_date,
            freq=freq,
            max_dte=max_dte,
        )
    )
    portfolio = Portfolio(
        initial_capital=capital,
        lot_size=lot_size,
        cost_model=cost_model,
        margin_manager=resolved_margin,
    )
    with _scoped_strategy_settings(
        strategy,
        risk_free_rate=risk_free_rate,
        min_volume=risk_kwargs.get("min_volume"),
    ):
        BacktestEngine(
            data=market_data,
            strategy=strategy,
            portfolio=portfolio,
            risk_rules=resolved_rules,
            close_open_at_end=close_open_at_end,
            remargin_interval_minutes=remargin_interval_minutes,
        ).run()

    equity_df, trades_df = build_dataframes(portfolio.equity_curve, portfolio.trades)
    metrics = compute_metrics(
        equity_df,
        trades_df,
        initial_capital=portfolio.initial_capital,
        risk_free_rate=risk_free_rate,
    )
    strategy_name = getattr(strategy, "name", "") or type(strategy).__name__
    return BacktestResult(
        portfolio=portfolio,
        equity_df=equity_df,
        trades_df=trades_df,
        metrics=metrics,
        strategy_name=strategy_name,
        strategy_repr=repr(strategy),
    )


def compare_strategies(
    strategies: Mapping[str, Strategy] | Sequence[Strategy],
    data: Iterable[ChainSnapshot],
    **backtest_kwargs: Any,
) -> pd.DataFrame:
    """Evaluate multiple strategies over identical snapshots and return a metric DataFrame."""

    snapshots = data if isinstance(data, (list, tuple)) else list(data)
    if isinstance(strategies, Mapping):
        named_strategies = list(strategies.items())
    else:
        seen: set[str] = set()
        named_strategies = []
        for idx, strat in enumerate(strategies):
            base = getattr(strat, "name", "") or type(strat).__name__
            label = base if base not in seen else f"{base} #{idx + 1}"
            seen.add(label)
            named_strategies.append((label, strat))

    if not named_strategies:
        empty = pd.DataFrame(columns=_COMPARISON_COLUMNS)
        empty.index.name = "strategy"
        return empty

    rows: dict[str, dict[str, float | int]] = {}
    excess_by_label: dict[str, np.ndarray] = {}
    daily_sharpes: list[float] = []
    rf_rate = backtest_kwargs.get("risk_free_rate", DEFAULT_RISK_FREE_RATE)

    for label, strategy in named_strategies:
        result = run_backtest(strategy, snapshots, **backtest_kwargs)
        m = result.metrics
        rows[label] = {
            col: int(m.get(col, 0))
            if col in _INT_COMPARISON_COLUMNS
            else float(m.get(col, 0.0))
            for col in _COMPARISON_COLUMNS
        }
        excess = (
            daily_returns(sorted_equity(result.equity_df)) - (rf_rate / 252.0)
            if not result.equity_df.empty
            else np.empty(0, dtype=np.float64)
        )
        excess_by_label[label] = excess
        daily_sharpes.append(float(m.get("sharpe", 0.0)) / math.sqrt(252.0))

    n_trials = len(named_strategies)
    sr_var = float(np.var(daily_sharpes, ddof=1)) if n_trials > 1 else 0.0
    for label in rows:
        rows[label]["dsr"] = deflated_sharpe_ratio(
            excess_by_label[label], n_trials=n_trials, sr_variance=sr_var
        )

    df = pd.DataFrame.from_dict(rows, orient="index", columns=_COMPARISON_COLUMNS)
    df.index.name = "strategy"
    return df


__all__ = [
    "BacktestResult",
    "compare_strategies",
    "run_backtest",
]
