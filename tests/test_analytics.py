"""Tests for performance metrics, period breakdown, Sharpe bootstrap CI, and plotting."""

from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtest_options.analytics import (
    bootstrap_sharpe_ci,
    build_dataframes,
    compute_metrics,
    deflated_sharpe_ratio,
    period_breakdown,
    probabilistic_sharpe_ratio,
    walk_forward_splits,
)
from backtest_options.models import ChainSnapshot, ExitReason, OptionQuote, OrderRequest, Position, TradeRecord, buy, sell
from backtest_options.plotting import plot_results
from backtest_options.portfolio import Portfolio
from backtest_options.utils.formatting import format_summary, format_summary_html, format_table


def _sample_records() -> tuple[dict[str, list], list[TradeRecord]]:
    equity_curve = {
        "timestamp": [
            datetime(2023, 12, 28, 15, 29),
            datetime(2023, 12, 29, 15, 29),
            datetime(2024, 1, 2, 15, 29),
            datetime(2024, 1, 3, 15, 29),
            datetime(2024, 2, 5, 15, 29),
        ],
        "spot": [21700.0, 21750.0, 21700.0, 21800.0, 21900.0],
        "equity": [1_000_000.0, 1_010_000.0, 990_000.0, 1_020_000.0, 1_040_000.0],
        "used_margin": [100_000.0, 120_000.0, 250_000.0, 150_000.0, 0.0],
    }
    trades = [
        TradeRecord(
            pos_id=1,
            strategy_name="ShortStraddle",
            entry_time=datetime(2023, 12, 28, 9, 30),
            exit_time=datetime(2023, 12, 29, 15, 20),
            expiry=date(2023, 12, 29),
            entry_spot=21700.0,
            exit_spot=21750.0,
            legs_summary="-1x21700CE -1x21700PE",
            net_credit=15000.0,
            gross_pnl=11000.0,
            net_pnl=10000.0,
            pnl_pct=66.67,
            exit_reason=ExitReason.EXPIRY_EXIT,
            costs=600.0,
            slippage=400.0,
            margin=200_000.0,
        ),
        TradeRecord(
            pos_id=2,
            strategy_name="ShortStraddle",
            entry_time=datetime(2024, 1, 1, 9, 30),
            exit_time=datetime(2024, 1, 2, 15, 20),
            expiry=date(2024, 1, 4),
            entry_spot=21750.0,
            exit_spot=21700.0,
            legs_summary="-1x21750CE -1x21750PE",
            net_credit=15000.0,
            gross_pnl=-19000.0,
            net_pnl=-20000.0,
            pnl_pct=-126.67,
            exit_reason=ExitReason.MARGIN_CALL,
            costs=700.0,
            slippage=300.0,
            margin=300_000.0,
        ),
        TradeRecord(
            pos_id=3,
            strategy_name="ShortStraddle",
            entry_time=datetime(2024, 1, 2, 9, 30),
            exit_time=datetime(2024, 1, 3, 15, 20),
            expiry=date(2024, 1, 4),
            entry_spot=21700.0,
            exit_spot=21800.0,
            legs_summary="-1x21700CE -1x21700PE",
            net_credit=16000.0,
            gross_pnl=52000.0,
            net_pnl=50000.0,
            pnl_pct=325.0,
            exit_reason=ExitReason.PROFIT_TARGET,
            costs=1200.0,
            slippage=800.0,
            margin=100_000.0,
        ),
    ]
    return equity_curve, trades


def test_compute_metrics_and_format_summary() -> None:
    eq_curve, trades = _sample_records()
    equity_df, trades_df = build_dataframes(eq_curve, trades)
    assert len(equity_df) == 5
    assert len(trades_df) == 3

    m = compute_metrics(equity_df, trades_df, initial_capital=1_000_000.0, risk_free_rate=0.0)
    assert m["start_date"] == "2023-12-28"
    assert m["end_date"] == "2024-02-05"
    assert m["final_equity"] == 1_040_000.0
    assert m["net_pnl"] == 40_000.0
    assert m["total_return_pct"] == pytest.approx(4.0)

    # Max DD is 990_000 - 1_010_000 = -20_000 (-1.980198...%)
    assert m["max_drawdown_inr"] == pytest.approx(-20_000.0)
    assert m["max_drawdown_pct"] == pytest.approx(-20_000.0 / 1_010_000.0 * 100.0)
    # Peak margin is 250_000 / 990_000
    assert m["peak_margin_pct"] == pytest.approx(250_000.0 / 990_000.0 * 100.0)

    # Gross PnL = 11000 - 19000 + 52000 = 44000 (already pre-slippage and pre-costs)
    # Costs = 2500, Slippage = 1500 -> friction drag = 4000 / 44000 * 100
    assert m["gross_pnl"] == pytest.approx(44_000.0)
    assert m["total_costs_inr"] == pytest.approx(2_500.0)
    assert m["total_slippage_inr"] == pytest.approx(1_500.0)
    assert m["friction_drag_pct"] == pytest.approx(4_000.0 / 44_000.0 * 100.0)

    assert m["total_trades"] == 3
    assert m["win_rate_pct"] == pytest.approx(200.0 / 3.0)
    assert m["avg_win_inr"] == pytest.approx(30_000.0)
    assert m["avg_loss_inr"] == pytest.approx(-20_000.0)
    assert m["payoff_ratio"] == pytest.approx(1.5)
    assert m["profit_factor"] == pytest.approx(3.0)
    assert m["max_losing_streak"] == 1
    assert m["margin_calls"] == 1
    # Time-weighted mean over the 4 active bars [100k, 120k, 250k, 150k] = 155,000
    assert m["avg_margin_inr"] == pytest.approx(155_000.0)
    assert m["return_on_avg_margin_pct"] == pytest.approx(40_000.0 / 155_000.0 * 100.0)
    assert 0.0 <= m["psr"] <= 1.0
    assert m["exit_reasons"] == {
        "EXPIRY_EXIT": 1,
        "MARGIN_CALL": 1,
        "PROFIT_TARGET": 1,
    }

    # Risk-free rate reduces Sharpe and Sharpe t-stat
    m_rf = compute_metrics(equity_df, trades_df, initial_capital=1_000_000.0, risk_free_rate=0.065)
    assert m_rf["sharpe"] < m["sharpe"]
    assert m_rf["sharpe_t_stat"] < m["sharpe_t_stat"]
    assert m["calmar"] == pytest.approx(m["cagr_pct"] / abs(m["max_drawdown_pct"]))
    assert m["sortino"] > 0.0

    summary = format_summary(m)
    assert "Backtest Summary" in summary
    assert "Sharpe t-stat" in summary
    assert "Margin Calls" in summary

    # Empty edge cases and validation
    empty_eq, empty_tr = build_dataframes({}, [])
    empty_m = compute_metrics(empty_eq, empty_tr, initial_capital=1_000_000.0)
    assert empty_m == {"total_return_pct": 0.0, "total_trades": 0}
    assert format_summary(empty_m) == "No backtest data recorded."

    no_trades_m = compute_metrics(equity_df, empty_tr, initial_capital=1_000_000.0)
    assert no_trades_m["total_trades"] == 0
    assert no_trades_m["friction_drag_pct"] == 0.0

    with pytest.raises(ValueError):
        compute_metrics(equity_df, trades_df, initial_capital=0.0)


def test_period_breakdown_yearly_and_monthly() -> None:
    eq_curve, trades = _sample_records()
    equity_df, trades_df = build_dataframes(eq_curve, trades)

    yearly = period_breakdown(equity_df, trades_df, freq="Y")
    assert list(yearly["period"]) == ["2023", "2024"]
    assert yearly.iloc[0]["start_equity"] == 1_000_000.0
    assert yearly.iloc[0]["end_equity"] == 1_010_000.0
    assert yearly.iloc[0]["return_pct"] == pytest.approx(1.0)
    assert yearly.iloc[0]["trades"] == 1
    # 2024 chains from 2023 end_equity (1_010_000 -> 1_040_000)
    assert yearly.iloc[1]["start_equity"] == 1_010_000.0
    assert yearly.iloc[1]["end_equity"] == 1_040_000.0
    assert yearly.iloc[1]["trades"] == 2
    assert yearly.iloc[1]["win_rate_pct"] == pytest.approx(50.0)

    monthly = period_breakdown(equity_df, trades_df, freq="M")
    assert list(monthly["period"]) == ["2023-12", "2024-01", "2024-02"]
    assert monthly.iloc[2]["trades"] == 0
    assert monthly.iloc[2]["net_pnl"] == 0.0

    assert period_breakdown(pd.DataFrame(), trades_df).empty
    with pytest.raises(ValueError):
        period_breakdown(equity_df, trades_df, initial_capital=-100.0)


def test_bootstrap_sharpe_ci() -> None:
    eq_curve, _ = _sample_records()
    equity_df = pd.DataFrame(eq_curve)

    ci_a = bootstrap_sharpe_ci(equity_df, block=2, n_boot=200, seed=42, risk_free_rate=0.0)
    ci_b = bootstrap_sharpe_ci(equity_df, block=2, n_boot=200, seed=42, risk_free_rate=0.0)
    assert ci_a == ci_b
    assert ci_a["lo"] <= ci_a["median"] <= ci_a["hi"]

    ci_rf = bootstrap_sharpe_ci(equity_df, block=2, n_boot=200, seed=42, risk_free_rate=0.065)
    assert ci_rf["median"] < ci_a["median"]

    ci_stat = bootstrap_sharpe_ci(
        equity_df, block=None, method="stationary", n_boot=200, seed=42, risk_free_rate=0.0
    )
    assert ci_stat["lo"] <= ci_stat["median"] <= ci_stat["hi"]

    long_dates = pd.bdate_range("2024-01-01", periods=20)
    long_eq = pd.DataFrame(
        {"timestamp": long_dates, "equity": 1_000_000.0 + np.arange(20) * 500.0}
    )
    ci_opt = bootstrap_sharpe_ci(long_eq, block=None, method="stationary", n_boot=100, seed=42)
    assert ci_opt["lo"] <= ci_opt["median"] <= ci_opt["hi"]

    assert bootstrap_sharpe_ci(pd.DataFrame()) == {"lo": 0.0, "median": 0.0, "hi": 0.0}
    short_df = equity_df.iloc[:1]
    assert bootstrap_sharpe_ci(short_df) == {"lo": 0.0, "median": 0.0, "hi": 0.0}

    with pytest.raises(ValueError):
        bootstrap_sharpe_ci(equity_df, block=0)
    with pytest.raises(ValueError):
        bootstrap_sharpe_ci(equity_df, n_boot=0)
    with pytest.raises(ValueError):
        bootstrap_sharpe_ci(equity_df, alpha=1.0)
    with pytest.raises(ValueError):
        bootstrap_sharpe_ci(equity_df, method="invalid")  # type: ignore[arg-type]


def test_plot_results_headless(tmp_path: Path) -> None:
    import plotly.graph_objects as go

    eq_curve, trades = _sample_records()
    equity_df, trades_df = build_dataframes(eq_curve, trades)

    out_html = tmp_path / "perf.html"
    p_fig = plot_results(
        equity_df, trades_df, title="Test Run", save_path=out_html, show=False
    )
    assert isinstance(p_fig, go.Figure)
    assert out_html.is_file() and out_html.stat().st_size > 0

    fig_empty = plot_results(equity_df, pd.DataFrame(), show=False)
    assert isinstance(fig_empty, go.Figure)

    with pytest.raises(ValueError):
        plot_results(pd.DataFrame(), trades_df, show=False)


def test_plot_results_show_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    import plotly.graph_objects as go

    eq_curve, trades = _sample_records()
    equity_df, trades_df = build_dataframes(eq_curve, trades)

    calls: list[go.Figure] = []
    monkeypatch.setattr(go.Figure, "show", lambda self: calls.append(self))

    res = plot_results(equity_df, trades_df, show=True)
    assert res is None
    assert len(calls) == 1


def test_format_summary_html() -> None:
    eq_curve, trades = _sample_records()
    equity_df, trades_df = build_dataframes(eq_curve, trades)
    m = compute_metrics(equity_df, trades_df, initial_capital=1_000_000.0, risk_free_rate=0.0)

    rendered = format_summary_html(
        m,
        title="ShortStraddle <test> & Co",
        strategy_repr="ShortStraddle(target_dte=7, lots=1) <tag>",
    )
    assert "<div" in rendered
    # Escapes untrusted title and strategy_repr
    assert "ShortStraddle &lt;test&gt; &amp; Co" in rendered
    assert "ShortStraddle(target_dte=7, lots=1) &lt;tag&gt;" in rendered
    assert "<script>" not in rendered

    # All section headings and separate KPI cards appear in logical neighbour groups
    for snippet in (
        ">Returns<",
        ">Ratios<",
        ">Risk, Margin &amp; Trades<",
        ">Net PnL<",
        ">Total Return<",
        ">CAGR<",
        ">Return on Margin<",
        ">Sharpe<",
        ">Sortino<",
        ">Calmar<",
        ">Profit Factor<",
        ">Max Drawdown<",
        ">Avg / Peak Margin<",
        ">Friction Drag<",
        ">Win Rate<",
        "t-stat:",
        "Payoff:",
        "Exp:",
        "Margin Calls: 1",
        "EXPIRY_EXIT: 1",
        "MARGIN_CALL: 1",
        "PROFIT_TARGET: 1",
    ):
        assert snippet in rendered

    ordered_labels = [
        ">Net PnL<",
        ">Total Return<",
        ">CAGR<",
        ">Return on Margin<",
        ">Sharpe<",
        ">Sortino<",
        ">Calmar<",
        ">Profit Factor<",
        ">Max Drawdown<",
        ">Avg / Peak Margin<",
        ">Friction Drag<",
        ">Win Rate<",
    ]
    positions = [rendered.index(lbl) for lbl in ordered_labels]
    assert positions == sorted(positions)

    # Infinite profit factor renders as inf when there are no losing trades
    winning_only = [trades[0]]
    _, win_tr_df = build_dataframes(eq_curve, winning_only)
    m_inf = compute_metrics(equity_df, win_tr_df, initial_capital=1_000_000.0)
    rendered_inf = format_summary_html(m_inf)
    assert ">inf<" in rendered_inf

    # Empty or missing metrics fall back to a status message
    empty_html = format_summary_html(
        {"total_return_pct": 0.0, "total_trades": 0},
        title="Empty <Run>",
        strategy_repr="Dummy()",
    )
    assert "Empty &lt;Run&gt;" in empty_html
    assert "Dummy()" in empty_html
    assert "No backtest data recorded." in empty_html


def test_mae_mfe_psr_dsr_walk_forward_and_format_table() -> None:
    # 1. MAE/MFE tracked across mark_to_market and persisted to TradeRecord
    exp = date(2024, 1, 11)
    t0 = datetime(2024, 1, 2, 9, 30)
    t1 = datetime(2024, 1, 2, 10, 0)
    t2 = datetime(2024, 1, 2, 11, 0)
    t3 = datetime(2024, 1, 2, 12, 0)

    port = Portfolio(lot_size=50, cost_model=None, margin_manager=None)
    q0 = OptionQuote("NIFTY2411122000CE", exp, 22000, "CE", t0, 100.0, 50)
    pos = port.open_position(
        OrderRequest("TestStrat", [sell(q0)]),
        ChainSnapshot.from_quotes(t0, 22000.0, [q0]),
    )
    assert pos is not None
    # Price rises to 130 (-30% gross), then drops to 60 (+40% gross), then closes at 80 (+20%)
    pos.mark_to_market(
        ChainSnapshot.from_quotes(t1, 22050.0, [OptionQuote("NIFTY2411122000CE", exp, 22000, "CE", t1, 130.0, 50)]),
        min_volume=1,
    )
    pos.mark_to_market(
        ChainSnapshot.from_quotes(t2, 21950.0, [OptionQuote("NIFTY2411122000CE", exp, 22000, "CE", t2, 60.0, 50)]),
        min_volume=1,
    )
    c3 = ChainSnapshot.from_quotes(t3, 22000.0, [OptionQuote("NIFTY2411122000CE", exp, 22000, "CE", t3, 80.0, 50)])
    pos.mark_to_market(c3, min_volume=1)
    trade = port.close_position(pos, c3, ExitReason.PROFIT_TARGET)
    assert trade.mae_pct == pytest.approx(-30.0)
    assert trade.mfe_pct == pytest.approx(40.0)

    # 2. PSR and DSR statistical properties
    sym = np.array([0.002, 0.003, 0.001, 0.0025, 0.0015, 0.003, -0.001, 0.002, 0.0025, 0.001])
    neg_skew = np.array([0.004, 0.004, 0.004, 0.004, 0.004, 0.004, -0.025, 0.004, 0.004, 0.004])
    assert probabilistic_sharpe_ratio(sym) > 0.5
    assert probabilistic_sharpe_ratio(neg_skew) < probabilistic_sharpe_ratio(sym)
    dsr_few = deflated_sharpe_ratio(sym, n_trials=2, sr_variance=0.02)
    dsr_many = deflated_sharpe_ratio(sym, n_trials=20, sr_variance=0.02)
    assert dsr_many <= dsr_few

    # 3. Walk-forward splits enforce embargo >= max_dte
    splits = walk_forward_splits(
        "2024-01-01", "2024-06-30", train_days=60, test_days=30, embargo_days=14, max_dte=14
    )
    assert len(splits) >= 2
    for (tr_s, tr_e), (te_s, te_e) in splits:
        assert tr_s <= tr_e and te_s <= te_e
        assert (te_s - tr_e).days == 15

    with pytest.raises(ValueError, match="embargo_days"):
        walk_forward_splits(
            "2024-01-01", "2024-06-30", train_days=60, test_days=30, embargo_days=5, max_dte=14
        )

    # 4. great_tables format_table smoke check
    eq_curve, tr_list = _sample_records()
    eq_df, tr_df = build_dataframes(eq_curve, tr_list)
    pb = period_breakdown(eq_df, tr_df, freq="M")
    gt_html = format_table(pb, title="Monthly Breakdown").as_raw_html()
    assert "<table" in gt_html and "Monthly Breakdown" in gt_html

    # 5. moving_block optimal block length uses circular column without errors
    long_dates = pd.bdate_range("2024-01-01", periods=25)
    long_eq = pd.DataFrame(
        {"timestamp": long_dates, "equity": 1_000_000.0 + np.cumsum(np.linspace(100.0, 500.0, 25))}
    )
    ci_mb = bootstrap_sharpe_ci(long_eq, block=None, method="moving_block", n_boot=100, seed=42)
    assert ci_mb["lo"] <= ci_mb["median"] <= ci_mb["hi"]


def test_read_only_account_view_and_concise_reprs() -> None:
    from backtest_options.calendar import MarketCalendar
    from backtest_options.costs import NSECostModel
    from backtest_options.engine import BacktestEngine
    from backtest_options.margin import MarginManager, NSEMarginModel
    from backtest_options.portfolio import ReadOnlyAccountView
    from backtest_options.risk import RiskRules
    from backtest_options.strategies import ShortStraddle

    assert "__getattr__" not in vars(ReadOnlyAccountView)
    port = Portfolio(lot_size=50, cost_model=None, margin_manager=None)
    view = port.scoped("S1")
    assert isinstance(view, ReadOnlyAccountView)
    assert view.equity == port.equity
    assert view.cash == port.cash
    assert "ReadOnlyAccountView(" in repr(view)

    assert repr(RiskRules()) == "RiskRules()"
    assert repr(NSECostModel()) == "NSECostModel()"
    assert repr(NSEMarginModel()) == "NSEMarginModel()"
    assert repr(MarginManager()) == "MarginManager()"
    assert repr(MarketCalendar()) == "MarketCalendar(0 events)"
    assert "Portfolio(" in repr(port)
    snap = ChainSnapshot.from_quotes(datetime(2024, 1, 2, 9, 30), 22000.0, [])
    assert repr(snap) == "ChainSnapshot(2024-01-02 09:30, spot=22000.00, 0 expiries)"
    eng = BacktestEngine(data=[], strategy=ShortStraddle(), portfolio=port)
    assert repr(eng) == "BacktestEngine(strategy=ShortStraddle(), close_open_at_end=True)"
