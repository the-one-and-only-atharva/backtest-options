"""Tests for RiskRules PnL, time, stale-leg, and forward-referenced breach exits."""

from datetime import datetime

import pytest

from backtest_options.models import ChainSnapshot, Leg, OrderRequest, buy, sell
from backtest_options.portfolio import Portfolio
from backtest_options.risk import RiskRules
from backtest_options.strategies import Strategy

from .helpers import (
    EXPIRY,
    INITIAL_CAPITAL,
    LOT_SIZE,
    STRADDLE_TICKS,
    make_chain,
    run,
)


class _CallCreditSpread(Strategy):
    name = "CallCreditSpread"

    def on_tick(self, chain: ChainSnapshot, portfolio: Portfolio):
        if portfolio.open_positions or portfolio.trades:
            return ()
        sc = chain.quote_by_strike(EXPIRY, 22000, "CE")
        lc = chain.quote_by_strike(EXPIRY, 22300, "CE")
        return [OrderRequest(self.name, [sell(sc), buy(lc)])] if sc and lc else ()


class _PutCreditSpread(Strategy):
    name = "PutCreditSpread"

    def on_tick(self, chain: ChainSnapshot, portfolio: Portfolio):
        if portfolio.open_positions or portfolio.trades:
            return ()
        sp = chain.quote_by_strike(EXPIRY, 22000, "PE")
        lp = chain.quote_by_strike(EXPIRY, 21700, "PE")
        return [OrderRequest(self.name, [sell(sp), buy(lp)])] if sp and lp else ()


def _call_spread_ticks() -> tuple[list[ChainSnapshot], datetime]:
    t0 = datetime(2024, 1, 2, 9, 25)
    t1 = datetime(2024, 1, 2, 9, 30)
    t2 = datetime(2024, 1, 2, 10, 0)
    t3 = datetime(2024, 1, 2, 10, 5)
    # At t0/t1, implied_forward ≈ 21950 (< 22000); at t2, spot = 22250 (< 22300) while forward ≈ 22320
    data = [
        make_chain(
            t0,
            21950.0,
            [
                (22000, "CE", 100.0, 100, 0.45, 0.0, 0.0, 0.0),
                (22000, "PE", 150.0, 100, -0.55, 0.0, 0.0, 0.0),
                (22300, "CE", 30.0, 100, 0.2, 0.0, 0.0, 0.0),
            ],
        ),
        make_chain(
            t1,
            21950.0,
            [
                (22000, "CE", 100.0, 100, 0.45, 0.0, 0.0, 0.0),
                (22000, "PE", 150.0, 100, -0.55, 0.0, 0.0, 0.0),
                (22300, "CE", 30.0, 100, 0.2, 0.0, 0.0, 0.0),
            ],
        ),
        make_chain(
            t2,
            22250.0,
            [
                (22000, "CE", 340.0, 100, 0.85, 0.0, 0.0, 0.0),
                (22300, "CE", 140.0, 100, 0.52, 0.0, 0.0, 0.0),
                (22300, "PE", 120.0, 100, -0.48, 0.0, 0.0, 0.0),
            ],
        ),
        make_chain(
            t3,
            22250.0,
            [
                (22000, "CE", 340.0, 100, 0.85, 0.0, 0.0, 0.0),
                (22300, "CE", 140.0, 100, 0.52, 0.0, 0.0, 0.0),
                (22300, "PE", 120.0, 100, -0.48, 0.0, 0.0, 0.0),
            ],
        ),
    ]
    return data, t3


def test_end_of_backtest() -> None:
    portfolio = run(STRADDLE_TICKS, RiskRules(expiry_exit_time=None))

    assert len(portfolio.trades) == 1
    assert len(portfolio.open_positions) == 0
    assert portfolio.trades[0].gross_pnl == 4000.0
    assert portfolio.trades[0].exit_reason == "END_OF_BACKTEST"
    assert portfolio.trades[0].legs_summary == "-1x22000CE -1x22000PE"
    assert portfolio.cash == 1_004_000.0
    assert portfolio.equity_curve["equity"] == [
        1_000_000.0,
        1_000_000.0,
        1_004_000.0,
    ]
    ts = portfolio.equity_curve["timestamp"]
    assert len(ts) == len(set(ts))


def test_profit_target_and_expiry_exit() -> None:
    ticks = [
        (datetime(2024, 1, 2, 9, 30), 22010.0, 120.0, 100.0),
        (datetime(2024, 1, 2, 9, 35), 22010.0, 120.0, 100.0),
        (datetime(2024, 1, 3, 9, 30), 22000.0, 80.0, 70.0),
        (datetime(2024, 1, 3, 9, 35), 22000.0, 80.0, 70.0),
        (datetime(2024, 1, 3, 9, 40), 22000.0, 80.0, 70.0),
        (datetime(2024, 1, 4, 15, 20), 22050.0, 60.0, 10.0),
        (datetime(2024, 1, 4, 15, 25), 22050.0, 60.0, 10.0),
    ]
    portfolio = run(ticks, RiskRules(profit_target_pct=20.0))

    assert len(portfolio.trades) == 2
    assert len(portfolio.open_positions) == 0
    assert portfolio.trades[0].exit_reason == "PROFIT_TARGET"
    assert portfolio.trades[0].gross_pnl == 3500.0
    assert portfolio.trades[1].exit_reason == "EXPIRY_EXIT"
    assert portfolio.trades[1].gross_pnl == 4000.0
    assert portfolio.cash == 1_007_500.0


def test_stop_loss() -> None:
    ticks = [
        (datetime(2024, 1, 2, 9, 30), 22000.0, 100.0, 100.0),
        (datetime(2024, 1, 2, 9, 35), 22000.0, 100.0, 100.0),
        (datetime(2024, 1, 2, 10, 0), 22200.0, 220.0, 90.0),
        (datetime(2024, 1, 2, 10, 5), 22200.0, 220.0, 90.0),
    ]
    portfolio = run(
        ticks,
        RiskRules(stop_loss_pct=50.0, expiry_exit_time=None),
        close_open_at_end=False,
    )

    assert len(portfolio.trades) == 1
    assert portfolio.trades[0].exit_reason == "STOP_LOSS"
    assert portfolio.trades[0].exit_time == datetime(2024, 1, 2, 10, 5)
    assert portfolio.trades[0].gross_pnl == -5500.0


def test_intraday_exit_blocks_reentry() -> None:
    ticks = [
        (datetime(2024, 1, 2, 9, 25), 22000.0, 100.0, 100.0),
        (datetime(2024, 1, 2, 9, 30), 22000.0, 100.0, 100.0),
        (datetime(2024, 1, 2, 15, 15), 22000.0, 90.0, 90.0),
        (datetime(2024, 1, 2, 15, 20), 22000.0, 85.0, 85.0),
    ]
    portfolio = run(ticks, RiskRules(intraday_exit_time="15:15"))

    assert len(portfolio.trades) == 1
    assert len(portfolio.open_positions) == 0
    assert portfolio.trades[0].exit_reason == "INTRADAY_EXIT"
    assert portfolio.trades[0].gross_pnl == 1500.0


def test_stale_leg_blocks_profit_target() -> None:
    ticks = [
        (datetime(2024, 1, 2, 9, 25), 22000.0, 100.0, 100.0),
        (datetime(2024, 1, 2, 9, 30), 22000.0, 100.0, 100.0),
        (datetime(2024, 1, 2, 10, 0), 22000.0, 30.0, None),
        (datetime(2024, 1, 2, 10, 5), 22000.0, 30.0, 100.0),
        (datetime(2024, 1, 2, 10, 10), 22000.0, 30.0, 100.0),
    ]
    portfolio = run(
        ticks,
        RiskRules(profit_target_pct=30.0, expiry_exit_time=None),
        close_open_at_end=False,
    )

    assert len(portfolio.trades) == 1
    assert portfolio.trades[0].exit_reason == "PROFIT_TARGET"
    assert portfolio.trades[0].exit_time == datetime(2024, 1, 2, 10, 10)
    assert portfolio.trades[0].gross_pnl == 3500.0


def test_exit_dte_zero() -> None:
    ticks = [
        (datetime(2024, 1, 3, 9, 25), 22000.0, 100.0, 100.0),
        (datetime(2024, 1, 3, 9, 30), 22000.0, 100.0, 100.0),
        (datetime(2024, 1, 4, 9, 30), 22000.0, 75.0, 75.0),
        (datetime(2024, 1, 4, 9, 35), 22000.0, 75.0, 75.0),
    ]
    portfolio = run(ticks, RiskRules(exit_dte=0, expiry_exit_time=None))

    assert len(portfolio.trades) == 1
    assert portfolio.trades[0].exit_reason == "DTE_EXIT"
    assert portfolio.trades[0].gross_pnl == 2500.0


@pytest.mark.parametrize("use_forward_triggers", [True, False])
def test_ce_wing_breach_forward_vs_spot(use_forward_triggers: bool) -> None:
    data, t3 = _call_spread_ticks()
    portfolio = run(
        data,
        RiskRules(
            exit_on_wing_breach=True,
            use_forward_triggers=use_forward_triggers,
            expiry_exit_time=None,
        ),
        strategy=_CallCreditSpread(),
        close_open_at_end=False,
    )

    if use_forward_triggers:
        assert len(portfolio.trades) == 1
        assert portfolio.trades[0].exit_reason == "WING_BREACH_EXIT"
        assert portfolio.trades[0].exit_time == t3
    else:
        assert len(portfolio.trades) == 0
        assert len(portfolio.open_positions) == 1


@pytest.mark.parametrize("use_forward_triggers", [True, False])
def test_short_breach_forward_vs_spot(use_forward_triggers: bool) -> None:
    base_data, t3 = _call_spread_ticks()
    t2 = datetime(2024, 1, 2, 10, 0)
    # At t2, spot = 21980 (< 22000) while implied_forward ≈ 22030 (>= 22000)
    short_breach_data = [
        base_data[0],
        base_data[1],
        make_chain(
            t2,
            21980.0,
            [
                (22000, "CE", 150.0, 100, 0.55, 0.0, 0.0, 0.0),
                (22000, "PE", 120.0, 100, -0.45, 0.0, 0.0, 0.0),
                (22300, "CE", 40.0, 100, 0.25, 0.0, 0.0, 0.0),
            ],
        ),
        make_chain(
            t3,
            21980.0,
            [
                (22000, "CE", 150.0, 100, 0.55, 0.0, 0.0, 0.0),
                (22000, "PE", 120.0, 100, -0.45, 0.0, 0.0, 0.0),
                (22300, "CE", 40.0, 100, 0.25, 0.0, 0.0, 0.0),
            ],
        ),
    ]
    portfolio = run(
        short_breach_data,
        RiskRules(
            exit_on_short_breach=True,
            use_forward_triggers=use_forward_triggers,
            expiry_exit_time=None,
        ),
        strategy=_CallCreditSpread(),
        close_open_at_end=False,
    )

    if use_forward_triggers:
        assert len(portfolio.trades) == 1
        assert portfolio.trades[0].exit_reason == "SHORT_BREACH_EXIT"
        assert portfolio.trades[0].exit_time == t3
    else:
        assert len(portfolio.trades) == 0
        assert len(portfolio.open_positions) == 1


@pytest.mark.parametrize("use_forward_triggers", [True, False])
def test_pe_wing_breach_forward_vs_spot(use_forward_triggers: bool) -> None:
    t0 = datetime(2024, 1, 2, 9, 25)
    t1 = datetime(2024, 1, 2, 9, 30)
    t2 = datetime(2024, 1, 2, 10, 0)
    t3 = datetime(2024, 1, 2, 10, 5)
    pe_wing_data = [
        make_chain(
            t0,
            22050.0,
            [
                (22000, "CE", 150.0, 100, 0.55, 0.0, 0.0, 0.0),
                (22000, "PE", 100.0, 100, -0.45, 0.0, 0.0, 0.0),
                (21700, "PE", 30.0, 100, -0.20, 0.0, 0.0, 0.0),
            ],
        ),
        make_chain(
            t1,
            22050.0,
            [
                (22000, "CE", 150.0, 100, 0.55, 0.0, 0.0, 0.0),
                (22000, "PE", 100.0, 100, -0.45, 0.0, 0.0, 0.0),
                (21700, "PE", 30.0, 100, -0.20, 0.0, 0.0, 0.0),
            ],
        ),
        make_chain(
            t2,
            21740.0,
            [
                (22000, "PE", 340.0, 100, -0.85, 0.0, 0.0, 0.0),
                (21700, "CE", 100.0, 100, 0.45, 0.0, 0.0, 0.0),
                (21700, "PE", 150.0, 100, -0.55, 0.0, 0.0, 0.0),
            ],
        ),
        make_chain(
            t3,
            21740.0,
            [
                (22000, "PE", 340.0, 100, -0.85, 0.0, 0.0, 0.0),
                (21700, "CE", 100.0, 100, 0.45, 0.0, 0.0, 0.0),
                (21700, "PE", 150.0, 100, -0.55, 0.0, 0.0, 0.0),
            ],
        ),
    ]
    portfolio = run(
        pe_wing_data,
        RiskRules(
            exit_on_wing_breach=True,
            use_forward_triggers=use_forward_triggers,
            expiry_exit_time=None,
        ),
        strategy=_PutCreditSpread(),
        close_open_at_end=False,
    )

    if use_forward_triggers:
        assert len(portfolio.trades) == 1
        assert portfolio.trades[0].exit_reason == "WING_BREACH_EXIT"
        assert portfolio.trades[0].exit_time == t3
    else:
        assert len(portfolio.trades) == 0
        assert len(portfolio.open_positions) == 1


def test_long_only_debit_ignores_wing_breach() -> None:
    data, _ = _call_spread_ticks()

    class _LongOnlyCall(Strategy):
        name = "LongOnlyCall"

        def on_tick(self, chain: ChainSnapshot, portfolio: Portfolio):
            if portfolio.open_positions or portfolio.trades:
                return ()
            c = chain.quote_by_strike(EXPIRY, 22300, "CE")
            return [OrderRequest(self.name, [buy(c)])] if c else ()

    portfolio = run(
        data,
        RiskRules(exit_on_wing_breach=True, use_forward_triggers=True, expiry_exit_time=None),
        strategy=_LongOnlyCall(),
        close_open_at_end=False,
    )
    assert len(portfolio.trades) == 0
    assert len(portfolio.open_positions) == 1


def test_stale_profit_target_falls_through_to_wing_breach() -> None:
    t1 = datetime(2024, 1, 2, 9, 30)
    t2 = datetime(2024, 1, 2, 10, 0)
    entry_chain = make_chain(
        t1,
        21950.0,
        [
            (22000, "CE", 100.0, 100, 0.45, 0.0, 0.0, 0.0),
            (22300, "CE", 30.0, 100, 0.20, 0.0, 0.0, 0.0),
        ],
    )
    stale_port = Portfolio(initial_capital=INITIAL_CAPITAL, lot_size=LOT_SIZE)
    pos = stale_port.open_position(
        _CallCreditSpread().on_tick(entry_chain, stale_port)[0], entry_chain
    )
    assert pos is not None
    stale_breach_chain = make_chain(
        t2,
        22250.0,
        [
            (22000, "CE", 40.0, 0, 0.45, 0.0, 0.0, 0.0),  # volume=0 => leg becomes stale
            (22300, "CE", 140.0, 100, 0.52, 0.0, 0.0, 0.0),
            (22300, "PE", 120.0, 100, -0.48, 0.0, 0.0, 0.0),
        ],
    )
    pos.mark_to_market(stale_breach_chain, min_volume=1)
    assert pos.has_stale_legs
    assert pos.pnl_pct >= 10.0  # PROFIT_TARGET condition is met, but blocked by stale leg
    assert (
        RiskRules(
            profit_target_pct=10.0, exit_on_wing_breach=True, expiry_exit_time=None
        ).check_exit(pos, stale_breach_chain)
        == "WING_BREACH_EXIT"
    )


def test_trailing_profit_validation_errors() -> None:
    with pytest.raises(ValueError, match="both be set"):
        RiskRules(trailing_profit_arm_pct=20.0)
    with pytest.raises(ValueError, match="both be set"):
        RiskRules(trailing_profit_drawback_pct=10.0)
    with pytest.raises(ValueError, match="> 0"):
        RiskRules(trailing_profit_arm_pct=0.0, trailing_profit_drawback_pct=10.0)
    with pytest.raises(ValueError, match="> 0"):
        RiskRules(trailing_profit_arm_pct=20.0, trailing_profit_drawback_pct=-5.0)


def test_trailing_profit_lock_and_peak_tracking() -> None:
    t0 = datetime(2024, 1, 2, 9, 25)
    t1 = datetime(2024, 1, 2, 9, 30)
    t2 = datetime(2024, 1, 2, 10, 0)
    t3 = datetime(2024, 1, 2, 10, 5)
    t4 = datetime(2024, 1, 2, 10, 10)
    t5 = datetime(2024, 1, 2, 10, 15)

    # Credit = 200 (100 CE + 100 PE) at t1.
    # t2: 60+60 -> +40% pnl_pct (>= arm 30%), peak=40%, drawback=0% -> stays open
    # t3: 70+70 -> +30% pnl_pct, peak=40%, drawback=10% (< 15%) -> stays open
    # t4: 80+80 -> +20% pnl_pct, peak=40%, drawback=20% (>= 15%) -> queues TRAILING_PROFIT_EXIT
    # t5: 80+80 -> exit fills
    ticks = [
        (t0, 22000.0, 100.0, 100.0, 100),
        (t1, 22000.0, 100.0, 100.0, 100),
        (t2, 22000.0, 60.0, 60.0, 100),
        (t3, 22000.0, 70.0, 70.0, 100),
        (t4, 22000.0, 80.0, 80.0, 100),
        (t5, 22000.0, 80.0, 80.0, 100),
    ]
    portfolio = run(
        ticks,
        RiskRules(
            trailing_profit_arm_pct=30.0,
            trailing_profit_drawback_pct=15.0,
            expiry_exit_time=None,
        ),
        close_open_at_end=False,
    )
    assert len(portfolio.trades) == 1
    assert portfolio.trades[0].exit_reason == "TRAILING_PROFIT_EXIT"
    assert portfolio.trades[0].exit_time == t5
    assert portfolio.trades[0].gross_pnl == 2000.0


def test_trailing_profit_stale_leg_blocks_exit_and_freezes_peak() -> None:
    t1 = datetime(2024, 1, 2, 9, 30)
    t2 = datetime(2024, 1, 2, 10, 0)
    t3 = datetime(2024, 1, 2, 10, 5)
    t4 = datetime(2024, 1, 2, 10, 10)
    t5 = datetime(2024, 1, 2, 10, 15)

    entry_chain = make_chain(
        t1,
        22000.0,
        [
            (22000, "CE", 100.0, 100, 0.5, 0.0, 0.0, 0.0),
            (22000, "PE", 100.0, 100, -0.5, 0.0, 0.0, 0.0),
        ],
    )
    port = Portfolio(initial_capital=INITIAL_CAPITAL, lot_size=LOT_SIZE)
    order = OrderRequest(
        "Straddle",
        [
            sell(entry_chain.quote_by_strike(EXPIRY, 22000, "CE")),
            sell(entry_chain.quote_by_strike(EXPIRY, 22000, "PE")),
        ],
    )
    pos = port.open_position(order, entry_chain)
    assert pos is not None

    # Stale favorable tick: CE drops to 20 (vol=100), PE has vol=0 -> stale -> peak_pnl_pct stays 0.0
    stale_up_chain = make_chain(
        t2,
        22000.0,
        [
            (22000, "CE", 20.0, 100, 0.2, 0.0, 0.0, 0.0),
            (22000, "PE", 100.0, 0, -0.5, 0.0, 0.0, 0.0),
        ],
    )
    pos.mark_to_market(stale_up_chain, min_volume=1)
    assert pos.has_stale_legs
    assert pos.pnl_pct == pytest.approx(40.0)
    assert pos.peak_pnl_pct == 0.0

    # Live tick: both trade at 50 -> pnl_pct=50%, non-stale -> peak_pnl_pct updates to 50%
    live_peak_chain = make_chain(
        t3,
        22000.0,
        [
            (22000, "CE", 50.0, 100, 0.4, 0.0, 0.0, 0.0),
            (22000, "PE", 50.0, 100, -0.4, 0.0, 0.0, 0.0),
        ],
    )
    pos.mark_to_market(live_peak_chain, min_volume=1)
    assert not pos.has_stale_legs
    assert pos.peak_pnl_pct == pytest.approx(50.0)

    # Stale drawback tick: CE spikes to 180 (vol=100), PE has vol=0 -> pnl_pct=-15% (drawback=65%)
    # Trailing profit exit is stale-blocked, so it falls through to STOP_LOSS.
    stale_drop_chain = make_chain(
        t4,
        22000.0,
        [
            (22000, "CE", 180.0, 100, 0.8, 0.0, 0.0, 0.0),
            (22000, "PE", 50.0, 0, -0.4, 0.0, 0.0, 0.0),
        ],
    )
    pos.mark_to_market(stale_drop_chain, min_volume=1)
    assert pos.has_stale_legs
    rules = RiskRules(
        trailing_profit_arm_pct=30.0,
        trailing_profit_drawback_pct=15.0,
        stop_loss_pct=10.0,
        expiry_exit_time=None,
    )
    assert rules.check_exit(pos, stale_drop_chain) == "STOP_LOSS"

    # Without stop_loss_pct, stale-blocked trailing profit exit returns None until leg is live
    trailing_only = RiskRules(
        trailing_profit_arm_pct=30.0,
        trailing_profit_drawback_pct=15.0,
        expiry_exit_time=None,
    )
    assert trailing_only.check_exit(pos, stale_drop_chain) is None

    live_drop_chain = make_chain(
        t5,
        22000.0,
        [
            (22000, "CE", 80.0, 100, 0.5, 0.0, 0.0, 0.0),
            (22000, "PE", 80.0, 100, -0.5, 0.0, 0.0, 0.0),
        ],
    )
    pos.mark_to_market(live_drop_chain, min_volume=1)
    assert not pos.has_stale_legs
    assert trailing_only.check_exit(pos, live_drop_chain) == "TRAILING_PROFIT_EXIT"


def test_risk_rules_validation_and_repr() -> None:
    rules = RiskRules(
        profit_target_pct=40.0,
        trailing_profit_arm_pct=25.0,
        trailing_profit_drawback_pct=10.0,
        min_volume=5,
        expiry_exit_time=None,
    )
    assert rules.profit_target_pct == 40.0
    assert rules.trailing_profit_arm_pct == 25.0
    assert rules.trailing_profit_drawback_pct == 10.0
    assert rules.min_volume == 5
    assert rules.expiry_exit_time is None
    assert "profit_target_pct=40.0" in repr(rules)


def test_pnl_pct_anchored_after_add_legs_and_net_max_loss() -> None:
    from backtest_options.costs import NSECostModel

    t0 = datetime(2024, 1, 2, 9, 30)
    t1 = datetime(2024, 1, 2, 10, 0)
    chain0 = make_chain(
        t0,
        22000.0,
        [
            (22000, "CE", 100.0, 100, 0.5, 0.0, 0.0, 0.0),
            (22000, "PE", 100.0, 100, -0.5, 0.0, 0.0, 0.0),
            (22300, "CE", 90.0, 100, 0.1, 0.0, 0.0, 0.0),
            (21700, "PE", 90.0, 100, -0.1, 0.0, 0.0, 0.0),
        ],
    )
    port = Portfolio(initial_capital=INITIAL_CAPITAL, lot_size=LOT_SIZE, cost_model=NSECostModel.zero(), margin_manager=None)
    pos = port.open_position(
        OrderRequest(
            "Straddle",
            [
                sell(chain0.quote_by_strike(EXPIRY, 22000, "CE")),
                sell(chain0.quote_by_strike(EXPIRY, 22000, "PE")),
            ],
        ),
        chain0,
    )
    assert pos is not None
    assert pos.initial_credit == pytest.approx(200.0 * LOT_SIZE)

    # Buying expensive protective wings drops net_credit from 10,000 down to 1,000,
    # yet initial_credit stays anchored at 10,000 so pnl_pct does not spike.
    assert port.add_legs(
        pos,
        [
            buy(chain0.quote_by_strike(EXPIRY, 22300, "CE")),
            buy(chain0.quote_by_strike(EXPIRY, 21700, "PE")),
        ],
        chain0,
    )
    chain1 = make_chain(
        t1,
        22000.0,
        [
            (22000, "CE", 90.0, 100, 0.5, 0.0, 0.0, 0.0),
            (22000, "PE", 90.0, 100, -0.5, 0.0, 0.0, 0.0),
            (22300, "CE", 90.0, 100, 0.1, 0.0, 0.0, 0.0),
            (21700, "PE", 90.0, 100, -0.1, 0.0, 0.0, 0.0),
        ],
    )
    pos.mark_to_market(chain1, min_volume=1)
    assert pos.net_credit == pytest.approx(20.0 * LOT_SIZE)
    assert pos.gross_pnl == pytest.approx(20.0 * LOT_SIZE)
    assert pos.pnl_pct == pytest.approx(10.0)

    # max_loss_amount evaluates net_pnl (including entry costs and slippage)
    cost_port = Portfolio(
        initial_capital=INITIAL_CAPITAL,
        lot_size=LOT_SIZE,
        cost_model=NSECostModel(),
        margin_manager=None,
    )
    pos_cost = cost_port.open_position(
        OrderRequest("Straddle", [sell(chain0.quote_by_strike(EXPIRY, 22000, "CE"))]),
        chain0,
    )
    assert pos_cost is not None
    # Gross PnL is 0, while entry friction makes net_pnl strictly negative
    assert pos_cost.gross_pnl == pytest.approx(0.0)
    assert pos_cost.net_pnl < 0.0
    threshold = abs(pos_cost.net_pnl) - 1.0
    assert RiskRules(max_loss_amount=threshold, expiry_exit_time=None).check_exit(pos_cost, chain0) == "MAX_LOSS"


def test_adjust_legs_edge_cases_and_pnl_pct_continuity() -> None:
    from backtest_options.costs import NSECostModel

    t0 = datetime(2024, 1, 2, 9, 30)
    t1 = datetime(2024, 1, 2, 10, 0)
    chain0 = make_chain(
        t0,
        22000.0,
        [
            (22000, "CE", 100.0, 100, 0.5, 0.0, 0.0, 0.0),
            (22000, "PE", 100.0, 100, -0.5, 0.0, 0.0, 0.0),
            (22300, "CE", 30.0, 100, 0.1, 0.0, 0.0, 0.0),
            (22400, "CE", 20.0, 100, 0.05, 0.0, 0.0, 0.0),
        ],
    )
    chain1 = make_chain(
        t1,
        22000.0,
        [
            (22000, "CE", 80.0, 100, 0.5, 0.0, 0.0, 0.0),
            (22000, "PE", 90.0, 100, -0.5, 0.0, 0.0, 0.0),
            (22300, "CE", 25.0, 100, 0.1, 0.0, 0.0, 0.0),
            (22400, "CE", 15.0, 100, 0.05, 0.0, 0.0, 0.0),
        ],
    )
    port = Portfolio(
        initial_capital=INITIAL_CAPITAL,
        lot_size=LOT_SIZE,
        cost_model=NSECostModel.zero(),
        margin_manager=None,
    )
    ce_q = chain0.quote_by_strike(EXPIRY, 22000, "CE")
    pe_q = chain0.quote_by_strike(EXPIRY, 22000, "PE")
    wing_q = chain0.quote_by_strike(EXPIRY, 22300, "CE")
    roll_q = chain1.quote_by_strike(EXPIRY, 22400, "CE")
    assert ce_q and pe_q and wing_q and roll_q

    pos = port.open_position(OrderRequest("Straddle", [sell(ce_q, lots=2), sell(pe_q), buy(wing_q)]), chain0)
    assert pos is not None
    ce_leg, pe_leg, wing_leg = pos.legs

    # Empty adjustment
    assert port.adjust_legs(pos, chain1) is False
    # Unknown leg
    foreign_leg = Leg.from_request(sell(ce_q), LOT_SIZE)
    assert port.remove_legs(pos, [foreign_leg], chain1) is False
    # Excessive lots
    assert port.remove_legs(pos, [(pe_leg, 2)], chain1) is False
    assert port.remove_legs(pos, [(ce_leg, 1), (ce_leg, 2)], chain1) is False
    # Invalid lots (< 1)
    with pytest.raises(ValueError, match="Lots must be >= 1"):
        port.remove_legs(pos, [(ce_leg, 0)], chain1)
    # Removing all legs without replacement is rejected with no state change
    assert port.remove_legs(pos, [ce_leg, pe_leg, wing_leg], chain1) is False
    assert len(pos.legs) == 3

    # Rolling all legs while adding a replacement succeeds
    pos_single = port.open_position(OrderRequest("Single", [sell(ce_q)]), chain0)
    assert pos_single is not None
    assert port.adjust_legs(pos_single, chain1, add=[sell(roll_q)], remove=[pos_single.legs[0]]) is True
    assert len(pos_single.legs) == 1
    assert pos_single.legs[0].strike == 22400

    # pnl_pct continuity after removing a leg (realized_pnl preserves cumulative gross_pnl)
    pos.mark_to_market(chain1, min_volume=1)
    pnl_pct_before = pos.pnl_pct
    assert port.remove_legs(pos, [wing_leg], chain1) is True
    assert pos.pnl_pct == pytest.approx(pnl_pct_before)
