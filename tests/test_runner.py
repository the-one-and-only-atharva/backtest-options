"""Tests for run_backtest, BacktestResult, and compare_strategies."""

from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pytest

from backtest_options.costs import NSECostModel
from backtest_options.margin import MarginManager, NSEMarginModel
from backtest_options.models import ChainSnapshot, ExitReason
from backtest_options.risk import RiskRules
from backtest_options.runner import (
    BacktestResult,
    compare_strategies,
    run_backtest,
)
from backtest_options.strategies import ShortStraddle, ShortStrangle
from .helpers import make_chain


def _multi_strike_snapshots() -> list[ChainSnapshot]:
    """Build deterministic multi-day snapshots with ATM and OTM deltas for straddle/strangle tests."""

    expiry = date(2024, 1, 11)
    # (timestamp, spot, ce21900, pe21900, ce22000, pe22000, ce22100, pe22100)
    bars = [
        (datetime(2024, 1, 4, 9, 30), 22000.0, 210.0, 100.0, 140.0, 130.0, 80.0, 200.0),
        (datetime(2024, 1, 4, 9, 35), 22005.0, 208.0, 98.0, 138.0, 128.0, 78.0, 198.0),
        (datetime(2024, 1, 5, 9, 30), 22000.0, 190.0, 85.0, 115.0, 105.0, 60.0, 185.0),
        (datetime(2024, 1, 5, 9, 35), 22000.0, 185.0, 80.0, 110.0, 100.0, 56.0, 180.0),
        (datetime(2024, 1, 8, 9, 30), 22000.0, 150.0, 50.0, 75.0, 70.0, 32.0, 155.0),
        (datetime(2024, 1, 8, 9, 35), 22000.0, 145.0, 48.0, 70.0, 65.0, 30.0, 150.0),
    ]
    snaps: list[ChainSnapshot] = []
    for ts, spot, c_lo, p_lo, c_atm, p_atm, c_hi, p_hi in bars:
        specs = [
            (21900, "CE", c_lo, 500, 0.72, 0.001, -5.0, 10.0),
            (21900, "PE", p_lo, 500, -0.18, 0.001, -5.0, 10.0),
            (22000, "CE", c_atm, 1000, 0.50, 0.002, -8.0, 12.0),
            (22000, "PE", p_atm, 1000, -0.50, 0.002, -8.0, 12.0),
            (22100, "CE", c_hi, 500, 0.18, 0.001, -5.0, 10.0),
            (22100, "PE", p_hi, 500, -0.72, 0.001, -5.0, 10.0),
        ]
        snaps.append(make_chain(ts, spot, specs, expiry=expiry))
    return snaps


def test_run_backtest_defaults_and_fresh_portfolio_per_run() -> None:
    snaps = _multi_strike_snapshots()
    strategy = ShortStraddle(target_dte=7, min_dte=0, max_dte=30, lots=1)
    rules = RiskRules(profit_target_pct=20.0)

    res1 = run_backtest(strategy, snaps, risk_rules=rules)
    res2 = run_backtest(strategy, snaps, risk_rules=rules)

    assert isinstance(res1, BacktestResult)
    assert res1.portfolio is not res2.portfolio
    assert res1.portfolio.margin_manager is not None
    assert res1.portfolio.margin_manager is not res2.portfolio.margin_manager
    assert isinstance(res1.portfolio.cost_model, NSECostModel)
    assert res1.portfolio.cost_model.brokerage_per_order > 0.0
    assert res1.portfolio.cost_model.slippage_bps > 0.0

    assert res1.metrics["total_trades"] >= 1
    assert res1.metrics["total_costs_inr"] > 0.0
    assert res1.metrics["total_slippage_inr"] > 0.0
    assert res1.portfolio.trades[0].margin > 0.0
    assert res1.metrics == res2.metrics


def test_run_backtest_capital_and_margin_variants() -> None:
    snaps = _multi_strike_snapshots()
    strategy = ShortStraddle(target_dte=7, min_dte=0, max_dte=30, lots=1)
    res_default = run_backtest(strategy, snaps, capital=1_000_000.0)
    assert res_default.portfolio.initial_capital == 1_000_000.0
    assert res_default.portfolio.margin_manager is not None
    assert res_default.portfolio.margin_manager.max_capital_util == 0.80

    res_big = run_backtest(strategy, snaps, capital=2_500_000.0)
    assert res_big.portfolio.initial_capital == 2_500_000.0

    with pytest.raises(ValueError, match="capital"):
        run_backtest(strategy, snaps, capital=0.0)

    # Explicit None disables margin tracking
    res_no_margin = run_backtest(
        strategy, snaps, margin_manager=None, cost_model=NSECostModel.zero()
    )
    assert res_no_margin.portfolio.margin_manager is None
    assert res_no_margin.metrics["total_costs_inr"] == 0.0
    assert res_no_margin.metrics["total_slippage_inr"] == 0.0

    # Raw NSEMarginModel is rejected; wrap it in MarginManager explicitly
    with pytest.raises(TypeError, match="MarginManager"):
        run_backtest(strategy, snaps, margin_manager=NSEMarginModel())  # type: ignore[arg-type]

    # Passing a MarginManager recreates fresh state per run
    custom_mm = MarginManager(max_capital_util=0.65)
    r1 = run_backtest(strategy, snaps, margin_manager=custom_mm)
    r2 = run_backtest(strategy, snaps, margin_manager=custom_mm)
    assert r1.portfolio.margin_manager is not custom_mm
    assert r1.portfolio.margin_manager is not r2.portfolio.margin_manager
    assert r1.portfolio.margin_manager.max_capital_util == 0.65


def test_backtest_result_methods_and_save(tmp_path: Path) -> None:
    snaps = _multi_strike_snapshots()
    res = run_backtest(
        ShortStraddle(target_dte=7, min_dte=0, max_dte=30, lots=1),
        snaps,
        profit_target_pct=20.0,
    )

    assert "Backtest Summary" in res.summary()
    html_card = res._repr_html_()
    assert "<div" in html_card
    assert "ShortStraddle" in html_card
    assert "Net PnL" in html_card
    assert ">Return on Margin<" in html_card
    assert ">Sortino<" in html_card
    assert ">Calmar<" in html_card
    assert "Avg / Peak Margin" in html_card

    pb = res.period_breakdown(freq="M")
    assert not pb.empty
    assert list(pb["period"]) == ["2024-01"]

    ci = res.sharpe_ci(block=2, n_boot=100, seed=7)
    assert set(ci) == {"lo", "median", "hi"}
    assert ci["lo"] <= ci["median"] <= ci["hi"]

    fig = res.plot(show=False)
    import plotly.graph_objects as go
    assert isinstance(fig, go.Figure)

    out_dir = res.save(tmp_path / "artifacts")
    assert out_dir == tmp_path / "artifacts"
    assert (out_dir / "equity_curve.csv").is_file()
    assert (out_dir / "trades.csv").is_file()
    assert len(pd.read_csv(out_dir / "equity_curve.csv")) == len(res.equity_df)


def test_run_backtest_shortcuts_and_conflict_validation() -> None:
    snaps = _multi_strike_snapshots()
    res = run_backtest(
        ShortStraddle(target_dte=7, min_dte=0, max_dte=30, lots=1),
        snaps,
        profit_target_pct=20.0,
        stop_loss_pct=100.0,
    )
    assert any(
        t.exit_reason == ExitReason.PROFIT_TARGET for t in res.portfolio.trades
    )

    with pytest.raises(ValueError, match="Cannot pass both"):
        run_backtest(
            ShortStraddle(target_dte=7, min_dte=0, max_dte=30, lots=1),
            snaps,
            risk_rules=RiskRules(profit_target_pct=50.0),
            stop_loss_pct=100.0,
        )

    with pytest.raises(ValueError, match="Cannot pass both"):
        run_backtest(
            ShortStraddle(target_dte=7, min_dte=0, max_dte=30, lots=1),
            snaps,
            risk_rules=RiskRules(profit_target_pct=50.0),
            trailing_profit_arm_pct=25.0,
        )


def test_compare_strategies_materializes_generator_and_returns_table() -> None:
    snaps = _multi_strike_snapshots()
    # Single-use generator proves compare_strategies materializes once
    gen = (snap for snap in snaps)
    table = compare_strategies(
        {
            "Straddle": ShortStraddle(target_dte=7, min_dte=0, max_dte=30, lots=1),
            "Strangle": ShortStrangle(
                target_dte=7,
                min_dte=0,
                max_dte=30,
                call_delta=0.18,
                put_delta=-0.18,
                lots=1,
            ),
        },
        gen,
        risk_rules=RiskRules(profit_target_pct=20.0),
    )

    expected_cols = [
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
    ]
    assert list(table.index) == ["Straddle", "Strangle"]
    assert table.index.name == "strategy"
    assert list(table.columns) == expected_cols
    assert table.loc["Straddle", "total_trades"] >= 1
    assert table.loc["Strangle", "total_trades"] >= 1
    assert table.loc["Straddle", "total_costs_inr"] > 0.0

    # Sequence input disambiguates duplicate names and handles empty input
    seq_table = compare_strategies(
        [
            ShortStraddle(target_dte=7, min_dte=0, max_dte=30, lots=1),
            ShortStraddle(target_dte=7, min_dte=0, max_dte=30, lots=1),
        ],
        snaps,
    )
    assert list(seq_table.index) == ["ShortStraddle", "ShortStraddle #2"]
    assert compare_strategies([], snaps).empty


def test_compare_strategies_supports_risk_shortcuts() -> None:
    snaps = _multi_strike_snapshots()
    table = compare_strategies(
        {
            "Straddle": ShortStraddle(target_dte=7, min_dte=0, max_dte=30, lots=1),
            "Strangle": ShortStrangle(
                target_dte=7,
                min_dte=0,
                max_dte=30,
                call_delta=0.18,
                put_delta=-0.18,
                lots=1,
            ),
        },
        snaps,
        profit_target_pct=20.0,
        stop_loss_pct=100.0,
    )
    assert list(table.index) == ["Straddle", "Strangle"]
    assert table.loc["Straddle", "total_trades"] >= 1
    assert table.loc["Strangle", "total_trades"] >= 1

    with pytest.raises(ValueError, match="Cannot pass both"):
        compare_strategies(
            {"Straddle": ShortStraddle(target_dte=7, min_dte=0, max_dte=30, lots=1)},
            snaps,
            risk_rules=RiskRules(profit_target_pct=20.0),
            profit_target_pct=20.0,
        )


def test_runner_margin_conflict_and_risk_free_rate_propagation() -> None:
    snaps = _multi_strike_snapshots()
    strat = ShortStraddle(target_dte=7, min_dte=0, max_dte=30, lots=1)

    with pytest.raises(ValueError, match="margin_manager"):
        run_backtest(
            strat,
            snaps,
            margin_manager=MarginManager(max_capital_util=0.7),
            max_capital_util=0.6,
        )

    with pytest.raises(ValueError, match="margin_manager"):
        run_backtest(
            strat,
            snaps,
            margin_manager=MarginManager(),
            max_capital_per_trade=0.3,
        )

    # Explicit risk_free_rate and min_volume propagate into strategy, RiskRules, and NSEMarginModel
    res = run_backtest(strat, snaps, risk_free_rate=0.08, min_volume=50)
    assert res.portfolio.margin_manager is not None
    assert res.portfolio.margin_manager.model.risk_free_rate == pytest.approx(0.08)
    # Strategy attributes are restored cleanly after the run
    assert strat.risk_free_rate == pytest.approx(0.065)
    assert strat.min_volume == 1

    # Conflicting risk_rules + min_volume shortcut raises ValueError
    with pytest.raises(ValueError, match="Cannot pass both"):
        run_backtest(strat, snaps, risk_rules=RiskRules(), min_volume=10)

    # Custom min_volume=1000 drops low-volume strikes (500) during run_backtest
    res_illiquid = run_backtest(
        ShortStrangle(target_dte=7, min_dte=0, max_dte=30, call_delta=0.18, put_delta=-0.18, lots=1),
        snaps,
        min_volume=1000,
    )
    assert res_illiquid.metrics["total_trades"] == 0
