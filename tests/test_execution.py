"""Tests for BacktestEngine 1-bar execution delay, volume guards, and settlement."""

from datetime import date, datetime, timedelta

import pytest

from backtest_options.costs import NSECostModel
from backtest_options.engine import BacktestEngine
from backtest_options.margin import MarginManager, NSEMarginModel
from backtest_options.models import (
    AdjustmentRequest,
    ChainSnapshot,
    ExitReason,
    OptionQuote,
    OrderRequest,
    buy,
    sell,
)
from backtest_options.portfolio import Portfolio
from backtest_options.risk import RiskRules
from backtest_options.strategies import ShortStraddle, Strategy

from .helpers import EXPIRY, LOT_SIZE, make_chain, make_tick, run


def test_zero_volume_and_min_volume_guards() -> None:
    t0 = datetime(2024, 1, 2, 9, 30)
    t1 = datetime(2024, 1, 2, 9, 35)
    t2 = datetime(2024, 1, 2, 9, 40)

    # Zero-volume entry rejected by default (min_volume=1), accepted when min_volume=0
    zero_vol_ticks = [
        make_tick(t0, 22000.0, 100.0, 100.0, volume=0),
        make_tick(t1, 22000.0, 100.0, 100.0, volume=0),
    ]
    p_default = run(zero_vol_ticks, RiskRules(expiry_exit_time=None))
    assert len(p_default.trades) == 0

    p_zero_ok = run(
        zero_vol_ticks,
        RiskRules(expiry_exit_time=None, min_volume=0),
        strategy=ShortStraddle(target_dte=7, min_dte=0, max_dte=30, lots=1, min_volume=0),
    )
    assert len(p_zero_ok.trades) == 1

    # Custom min_volume=50 rejects volume=20 and accepts volume=50 for entries and adjustments
    rules50 = RiskRules(expiry_exit_time=None, min_volume=50)
    ce_low = OptionQuote("NIFTY22000CE", EXPIRY, 22000, "CE", t0, 100.0, volume=20)
    ce_ok = OptionQuote("NIFTY22000CE", EXPIRY, 22000, "CE", t0, 100.0, volume=50)
    assert not rules50.legs_liquid([sell(ce_low)])
    assert rules50.legs_liquid([sell(ce_ok)])

    p_low_vol = run(
        [make_tick(t0, 22000.0, 100.0, 100.0, volume=20), make_tick(t1, 22000.0, 100.0, 100.0, volume=20)],
        rules50,
    )
    assert len(p_low_vol.trades) == 0

    class _AdjWing(Strategy):
        name = "AdjWing"

        def on_tick(self, chain: ChainSnapshot, portfolio: Portfolio):
            if not portfolio.open_positions and not portfolio.trades:
                c = chain.quote_by_strike(EXPIRY, 22000, "CE")
                return [OrderRequest(self.name, [sell(c)])] if c else ()
            return ()

        def adjust_position(self, position, chain: ChainSnapshot, portfolio: Portfolio):
            if len(position.legs) == 1 and chain.timestamp == t1:
                w = chain.quote_by_strike(EXPIRY, 22200, "CE")
                return [buy(w)] if w else ()
            return ()

    adj_ticks_low = [
        make_chain(t0, 22000.0, [(22000, "CE", 100.0, 50, 0.5, 0.0, 0.0, 0.0)]),
        make_chain(
            t1,
            22000.0,
            [
                (22000, "CE", 100.0, 50, 0.5, 0.0, 0.0, 0.0),
                (22200, "CE", 30.0, 20, 0.2, 0.0, 0.0, 0.0),
            ],
        ),
        make_chain(
            t2,
            22000.0,
            [
                (22000, "CE", 95.0, 50, 0.5, 0.0, 0.0, 0.0),
                (22200, "CE", 28.0, 20, 0.2, 0.0, 0.0, 0.0),
            ],
        ),
    ]
    adj_ticks_ok = [
        adj_ticks_low[0],
        make_chain(
            t1,
            22000.0,
            [
                (22000, "CE", 100.0, 50, 0.5, 0.0, 0.0, 0.0),
                (22200, "CE", 30.0, 50, 0.2, 0.0, 0.0, 0.0),
            ],
        ),
        make_chain(
            t2,
            22000.0,
            [
                (22000, "CE", 95.0, 50, 0.5, 0.0, 0.0, 0.0),
                (22200, "CE", 28.0, 50, 0.2, 0.0, 0.0, 0.0),
            ],
        ),
    ]
    assert run(adj_ticks_low, rules50, strategy=_AdjWing()).trades[0].legs_summary == "-1x22000CE"
    assert run(adj_ticks_ok, rules50, strategy=_AdjWing()).trades[0].legs_summary == "-1x22000CE +1x22200CE"


@pytest.mark.parametrize("reason_name", ["PROFIT_TARGET", "TRAILING_PROFIT_EXIT"])
def test_zero_volume_blocks_profit_exits_until_live(reason_name: str) -> None:
    t0 = datetime(2024, 1, 2, 9, 30)
    t1 = datetime(2024, 1, 2, 9, 35)
    t2 = datetime(2024, 1, 2, 9, 40)
    t3 = datetime(2024, 1, 2, 9, 45)
    t4 = datetime(2024, 1, 2, 9, 50)

    rules = (
        RiskRules(profit_target_pct=30.0, expiry_exit_time=None)
        if reason_name == "PROFIT_TARGET"
        else RiskRules(
            expiry_exit_time=None,
            custom_exit=lambda p, c: "TRAILING_PROFIT_EXIT" if p.pnl_pct >= 30.0 else None,
        )
    )
    ticks = [
        (t0, 22000.0, 100.0, 100.0, 100),  # signal entry
        (t1, 22000.0, 100.0, 100.0, 100),  # fill entry
        (t2, 22000.0, 40.0, 40.0, 0),  # zero volume -> leg stale -> exit blocked
        (t3, 22000.0, 40.0, 40.0, 100),  # live volume -> exit queued
        (t4, 22000.0, 40.0, 40.0, 100),  # exit fills
    ]
    p_stale = run(ticks, rules, close_open_at_end=False)
    assert len(p_stale.trades) == 1
    assert p_stale.trades[0].exit_reason == reason_name
    assert p_stale.trades[0].exit_time == t4


def test_execution_delay_entries_adjustments_and_exits() -> None:
    t0 = datetime(2024, 1, 2, 9, 15)
    t1 = datetime(2024, 1, 2, 9, 16)
    t2 = datetime(2024, 1, 2, 9, 17)
    t3 = datetime(2024, 1, 2, 9, 18)

    class _DelayedTestStrategy(Strategy):
        name = "DelayedTest"

        def on_tick(self, chain: ChainSnapshot, portfolio: Portfolio):
            if not portfolio.open_positions and not portfolio.trades:
                c = chain.quote_by_strike(EXPIRY, 22000, "CE")
                return [OrderRequest(self.name, [sell(c)])] if c else ()
            return ()

        def adjust_position(self, position, chain: ChainSnapshot, portfolio: Portfolio):
            if len(position.legs) == 1:
                w = chain.quote_by_strike(EXPIRY, 22500, "CE")
                return [buy(w)] if w else ()
            return ()

        def should_exit(self, position, chain: ChainSnapshot) -> str | None:
            return "SIGNAL_EXIT" if len(position.legs) == 2 else None

    def snap(ts: datetime, short_px: float, wing_px: float) -> ChainSnapshot:
        return make_chain(
            ts,
            22000.0,
            [
                (22000, "CE", short_px, 100, 0.50, 0.0, 0.0, 0.0),
                (22500, "CE", wing_px, 100, 0.20, 0.0, 0.0, 0.0),
            ],
        )

    data = [
        snap(t0, 150.0, 50.0),  # entry signal at t0 -> fills at t1 (200.0)
        snap(t1, 200.0, 60.0),  # entry fills at t1; adjust_position at t1 -> queues wing for t2
        snap(t2, 180.0, 80.0),  # wing fills at t2 (80.0); should_exit triggers at t2 -> exits at t3
        snap(t3, 170.0, 95.0),  # exit fills at t3 (170.0, 95.0)
    ]
    portfolio = run(
        data,
        RiskRules(expiry_exit_time=None),
        strategy=_DelayedTestStrategy(),
        close_open_at_end=False,
    )

    assert len(portfolio.trades) == 1
    trade = portfolio.trades[0]
    assert trade.entry_time == t1
    assert trade.exit_time == t3
    assert trade.exit_reason == "SIGNAL_EXIT"
    # Short CE: 200 -> 170 (+30), Wing CE: 80 -> 95 (+15); total +45 * 50 = +2250
    assert trade.gross_pnl == 2250.0


def test_execution_delay_cancels_missing_and_untraded() -> None:
    t0 = datetime(2024, 1, 2, 9, 15)
    t1 = datetime(2024, 1, 2, 9, 16)
    t2 = datetime(2024, 1, 2, 9, 17)
    t3 = datetime(2024, 1, 2, 9, 18)

    # 1. Pending entry canceled if any leg is missing or zero-volume on t + 1
    p_missing = run(
        [
            make_tick(t0, 22000.0, 100.0, 100.0, volume=100),
            make_tick(t1, 22000.0, 95.0, None, volume=100),
        ],
        RiskRules(expiry_exit_time=None),
    )
    assert len(p_missing.trades) == 0

    p_untraded = run(
        [
            make_tick(t0, 22000.0, 100.0, 100.0, volume=100),
            make_tick(t1, 22000.0, 95.0, 95.0, volume=0),
        ],
        RiskRules(expiry_exit_time=None),
    )
    assert len(p_untraded.trades) == 0

    # 2. Pending adjustment canceled if missing or zero-volume on t + 1
    class _WingAdjustOnce(Strategy):
        name = "WingAdjustOnce"

        def on_tick(self, chain: ChainSnapshot, portfolio: Portfolio):
            if not portfolio.open_positions and not portfolio.trades:
                c = chain.quote_by_strike(EXPIRY, 22000, "CE")
                return [OrderRequest(self.name, [sell(c)])] if c else ()
            return ()

        def adjust_position(self, position, chain: ChainSnapshot, portfolio: Portfolio):
            if len(position.legs) == 1 and chain.timestamp == t1:
                w = chain.quote_by_strike(EXPIRY, 22500, "CE")
                return [buy(w)] if w else ()
            return ()

    adj_base = [
        make_chain(t0, 22000.0, [(22000, "CE", 150.0, 100, 0.5, 0.0, 0.0, 0.0)]),
        make_chain(
            t1,
            22000.0,
            [
                (22000, "CE", 150.0, 100, 0.5, 0.0, 0.0, 0.0),
                (22500, "CE", 40.0, 100, 0.2, 0.0, 0.0, 0.0),
            ],
        ),
    ]

    adj_missing = run(
        [*adj_base, make_chain(t2, 22000.0, [(22000, "CE", 140.0, 100, 0.5, 0.0, 0.0, 0.0)])],
        RiskRules(expiry_exit_time=None),
        strategy=_WingAdjustOnce(),
    )
    assert len(adj_missing.trades) == 1
    assert adj_missing.trades[0].legs_summary == "-1x22000CE"

    adj_zero_vol = run(
        [
            *adj_base,
            make_chain(
                t2,
                22000.0,
                [
                    (22000, "CE", 140.0, 100, 0.5, 0.0, 0.0, 0.0),
                    (22500, "CE", 45.0, 0, 0.2, 0.0, 0.0, 0.0),
                ],
            ),
        ],
        RiskRules(expiry_exit_time=None),
        strategy=_WingAdjustOnce(),
    )
    assert len(adj_zero_vol.trades) == 1
    assert adj_zero_vol.trades[0].legs_summary == "-1x22000CE"

    # 3. Pending PROFIT_TARGET exit blocked on t + 1 if stale/zero-volume, executes once live
    exit_base = [
        (t0, 22000.0, 100.0, 100.0, 100),  # entry queued
        (t1, 22000.0, 100.0, 100.0, 100),  # entry fills at 100/100
        (t2, 22000.0, 40.0, 40.0, 100),  # PROFIT_TARGET queued at t2
        (t3, 22000.0, 40.0, 40.0, 0),  # zero volume at t3 -> pending exit blocked
        (t3 + timedelta(minutes=1), 22000.0, 35.0, 35.0, 100),  # re-queued -> stays open
    ]
    p_exit_delay = run(
        exit_base,
        RiskRules(profit_target_pct=30.0, expiry_exit_time=None),
        close_open_at_end=False,
    )
    assert len(p_exit_delay.trades) == 0
    assert len(p_exit_delay.open_positions) == 1

    # With one more live tick at t3+2min, the queued PROFIT_TARGET fills
    p_exit_complete = run(
        [*exit_base, (t3 + timedelta(minutes=2), 22000.0, 30.0, 30.0, 100)],
        RiskRules(profit_target_pct=30.0, expiry_exit_time=None),
        close_open_at_end=False,
    )
    assert len(p_exit_complete.trades) == 1
    assert p_exit_complete.trades[0].exit_reason == "PROFIT_TARGET"
    assert p_exit_complete.trades[0].exit_time == t3 + timedelta(minutes=2)


def test_execution_delay_expired_settles_immediately() -> None:
    t0 = datetime(2024, 1, 3, 9, 30)
    t1 = datetime(2024, 1, 4, 9, 30)
    t_after = datetime(2024, 1, 5, 9, 30)  # DTE < 0 relative to EXPIRY (2024-01-04)

    ticks = [
        (t0, 22000.0, 100.0, 100.0, 100),
        (t1, 22000.0, 80.0, 80.0, 100),
        make_chain(t_after, 22100.0, [(22300, "CE", 50.0, 100, 0.1, 0.0, 0.0, 0.0)]),
    ]
    portfolio = run(
        ticks,
        RiskRules(expiry_exit_time=None),
        close_open_at_end=False,
    )

    assert len(portfolio.trades) == 1
    trade = portfolio.trades[0]
    assert trade.exit_reason == "EXPIRED"
    assert trade.exit_time == t_after
    # Entered at t1 (80 + 80 = 160), settled at 22100 intrinsic (CE=100, PE=0) -> +60 * 50 = 3000
    assert trade.gross_pnl == 3000.0


def test_portfolio_realistic_defaults_and_opt_out() -> None:
    p_default = Portfolio(lot_size=LOT_SIZE)
    assert isinstance(p_default.cost_model, NSECostModel)
    assert p_default.cost_model == NSECostModel()
    assert isinstance(p_default.margin_manager, MarginManager)

    p_wrapped = Portfolio(
        lot_size=LOT_SIZE, margin_manager=MarginManager(NSEMarginModel())
    )
    assert isinstance(p_wrapped.margin_manager, MarginManager)

    p_opt_out = Portfolio(
        lot_size=LOT_SIZE,
        cost_model=NSECostModel.zero(),
        margin_manager=None,
    )
    assert p_opt_out.cost_model == NSECostModel.zero()
    assert p_opt_out.margin_manager is None

    ticks = [
        make_tick(datetime(2024, 1, 2, 9, 30), 22000.0, 120.0, 100.0),
        make_tick(datetime(2024, 1, 2, 9, 35), 22000.0, 120.0, 100.0),
        make_tick(datetime(2024, 1, 3, 9, 30), 22000.0, 80.0, 70.0),
    ]
    strategy = ShortStraddle(target_dte=7, min_dte=0, max_dte=30, lots=1)
    rules = RiskRules(expiry_exit_time=None)

    BacktestEngine(data=ticks, strategy=strategy, portfolio=p_default, risk_rules=rules).run()
    BacktestEngine(data=ticks, strategy=strategy, portfolio=p_opt_out, risk_rules=rules).run()

    assert len(p_default.trades) == 1
    assert p_default.trades[0].costs > 0.0
    assert p_default.trades[0].slippage > 0.0
    assert p_default.trades[0].margin > 0.0
    assert p_default.trades[0].net_pnl < p_default.trades[0].gross_pnl
    assert any(m > 0.0 for m in p_default.equity_curve["used_margin"])

    assert len(p_opt_out.trades) == 1
    assert p_opt_out.trades[0].costs == 0.0
    assert p_opt_out.trades[0].slippage == 0.0
    assert p_opt_out.trades[0].margin == 0.0
    assert p_opt_out.trades[0].net_pnl == p_opt_out.trades[0].gross_pnl


def test_order_metadata_propagates_to_position() -> None:
    t0 = datetime(2024, 1, 2, 9, 30)
    t1 = datetime(2024, 1, 2, 9, 35)
    chain0 = make_tick(t0, 22000.0, 100.0, 100.0)
    chain1 = make_tick(t1, 22000.0, 95.0, 95.0)

    # 1. Direct Portfolio.open_position copies order.metadata
    port = Portfolio(lot_size=LOT_SIZE, cost_model=NSECostModel.zero(), margin_manager=None)
    meta = {"signal": "short_straddle", "regime": 1}
    ce = chain0.quote_by_strike(EXPIRY, 22000, "CE")
    assert ce is not None
    order = OrderRequest("DirectMeta", [sell(ce)], metadata=meta)
    pos = port.open_position(order, chain0)
    assert pos is not None
    assert pos.metadata == {"signal": "short_straddle", "regime": 1}
    meta["regime"] = 999
    assert pos.metadata["regime"] == 1

    # 2. BacktestEngine 1-bar fill delay preserves OrderRequest.metadata
    class _MetaStrategy(Strategy):
        name = "MetaStrategy"

        def on_tick(self, chain: ChainSnapshot, portfolio: Portfolio):
            if portfolio.open_positions or portfolio.trades:
                return ()
            q = chain.quote_by_strike(EXPIRY, 22000, "CE")
            return [OrderRequest(self.name, [sell(q)], metadata={"bar": "t0"})] if q else ()

    engine_port = Portfolio(lot_size=LOT_SIZE, cost_model=NSECostModel.zero(), margin_manager=None)
    BacktestEngine(
        data=[chain0, chain1],
        strategy=_MetaStrategy(),
        portfolio=engine_port,
        risk_rules=RiskRules(expiry_exit_time=None),
        close_open_at_end=False,
    ).run()
    assert len(engine_port.open_positions) == 1
    assert engine_port.open_positions[0].metadata == {"bar": "t0"}


def test_engine_defaults_to_realistic_portfolio() -> None:
    ticks = [
        make_tick(datetime(2024, 1, 2, 9, 30), 22000.0, 120.0, 100.0),
        make_tick(datetime(2024, 1, 2, 9, 35), 22000.0, 120.0, 100.0),
        make_tick(datetime(2024, 1, 3, 9, 30), 22000.0, 80.0, 70.0),
    ]
    engine = BacktestEngine(
        data=ticks,
        strategy=ShortStraddle(target_dte=7, min_dte=0, max_dte=30, lots=1),
        portfolio=None,
        risk_rules=RiskRules(expiry_exit_time=None),
    )
    assert isinstance(engine.portfolio, Portfolio)
    assert engine.portfolio.cost_model == NSECostModel()
    assert isinstance(engine.portfolio.margin_manager, MarginManager)

    result_portfolio = engine.run()
    assert result_portfolio is engine.portfolio
    assert len(result_portfolio.trades) == 1
    assert result_portfolio.trades[0].costs > 0.0
    assert result_portfolio.trades[0].slippage > 0.0
    assert result_portfolio.trades[0].margin > 0.0


def test_multi_expiry_expired_charges_and_read_only_account_view() -> None:
    near_exp = date(2024, 1, 4)
    far_exp = date(2024, 1, 11)
    t_enter = datetime(2024, 1, 4, 9, 30)
    t_after = datetime(2024, 1, 5, 9, 30)

    port = Portfolio(lot_size=LOT_SIZE, cost_model=NSECostModel(), margin_manager=None)
    near_q = OptionQuote("NIFTY2410422000CE", near_exp, 22000, "CE", t_enter, 20.0, volume=100)
    far_q = OptionQuote("NIFTY2411122000CE", far_exp, 22000, "CE", t_enter, 140.0, volume=100)
    chain_enter = ChainSnapshot.from_quotes(t_enter, 22000.0, [near_q, far_q])
    chain_after = ChainSnapshot.from_quotes(
        t_after,
        22100.0,
        [OptionQuote("NIFTY2411122000CE", far_exp, 22000, "CE", t_after, 180.0, volume=100)],
    )

    pos = port.open_position(OrderRequest("Cal", [sell(near_q), buy(far_q)]), chain_enter)
    assert pos is not None
    pos.mark_to_market(chain_after)
    trade = port.close_position(pos, chain_after, ExitReason.EXPIRED)

    # Near leg (< t_after.date()) settles via expiry_cost (0 for short, 0 slippage),
    # while live far leg (>= t_after.date()) pays full leg_execution close charges.
    entry_costs, entry_slip = port._entry_charges(pos.legs)
    expected_far_cost, expected_far_slip = port.cost_model.leg_execution(180.0, LOT_SIZE, -1)
    assert trade.costs == pytest.approx(entry_costs + expected_far_cost)
    assert trade.slippage == pytest.approx(entry_slip + expected_far_slip)

    # Engine hands strategy a read-only AccountView without mutator methods
    class _MutateAttempt(Strategy):
        name = "MutateAttempt"

        def on_tick(self, chain: ChainSnapshot, portfolio):
            assert not hasattr(portfolio, "open_position")
            assert not hasattr(portfolio, "close_all")
            with pytest.raises(AttributeError):
                portfolio.cash = 0.0  # type: ignore[misc]
            return ()

    BacktestEngine(data=[chain_enter], strategy=_MutateAttempt()).run()


def test_execution_delay_remove_and_atomic_roll() -> None:
    t0 = datetime(2024, 1, 2, 9, 15)
    t1 = datetime(2024, 1, 2, 9, 16)
    t2 = datetime(2024, 1, 2, 9, 17)
    t3 = datetime(2024, 1, 2, 9, 18)

    class _RollCallStrike(Strategy):
        name = "RollCall"

        def on_tick(self, chain: ChainSnapshot, portfolio: Portfolio):
            if not portfolio.open_positions and not portfolio.trades:
                c = chain.quote_by_strike(EXPIRY, 22000, "CE")
                p = chain.quote_by_strike(EXPIRY, 22000, "PE")
                return [OrderRequest(self.name, [sell(c), sell(p)])] if c and p else ()
            return ()

        def adjust_position(self, position, chain: ChainSnapshot, portfolio: Portfolio):
            if chain.timestamp == t1:
                ce_22000 = next((l for l in position.legs if l.strike == 22000 and l.option_type == "CE"), None)
                ce_22100 = chain.quote_by_strike(EXPIRY, 22100, "CE")
                if ce_22000 is not None and ce_22100 is not None:
                    return AdjustmentRequest(add=[sell(ce_22100)], remove=[ce_22000])
            if chain.timestamp == t2:
                pe_22000 = next((l for l in position.legs if l.strike == 22000 and l.option_type == "PE"), None)
                if pe_22000 is not None and len(position.legs) == 2:
                    return AdjustmentRequest(remove=[pe_22000])
            return ()

    def snap(ts: datetime, c200: float, p200: float, c100: float, vol_c200: int = 100) -> ChainSnapshot:
        return make_chain(
            ts,
            22000.0,
            [
                (22000, "CE", c200, vol_c200, 0.50, 0.0, 0.0, 0.0),
                (22000, "PE", p200, 100, -0.50, 0.0, 0.0, 0.0),
                (22100, "CE", c100, 100, 0.35, 0.0, 0.0, 0.0),
            ],
        )

    data = [
        snap(t0, 150.0, 140.0, 80.0),  # entry queued at t0
        snap(t1, 160.0, 130.0, 90.0),  # entry fills (160, 130); roll 22000CE->22100CE queued at t1
        snap(t2, 150.0, 120.0, 85.0),  # roll fills (exit 150, add 85); remove 22000PE queued at t2
        snap(t3, 145.0, 100.0, 65.0),  # 22000PE closes at 100; end closes 22100CE at 65
    ]
    port = run(data, RiskRules(expiry_exit_time=None), strategy=_RollCallStrike(), close_open_at_end=True)
    assert len(port.trades) == 1
    trade = port.trades[0]
    assert trade.legs_summary == "-1x22100CE"
    # Short 22000CE: 160 -> 150 (+10), Short 22000PE: 130 -> 100 (+30), Short 22100CE: 85 -> 65 (+20) => +60 * 50 = 3000
    assert trade.gross_pnl == pytest.approx(3000.0)

    # Zero-volume removal leg on t + 1 cancels the entire atomic roll (neither remove nor add fills)
    data_illiquid_remove = [
        snap(t0, 150.0, 140.0, 80.0),
        snap(t1, 160.0, 130.0, 90.0),
        snap(t2, 150.0, 120.0, 85.0, vol_c200=0),
        snap(t3, 145.0, 100.0, 65.0),
    ]
    port_illiquid = run(
        data_illiquid_remove,
        RiskRules(expiry_exit_time=None, min_volume=1),
        strategy=_RollCallStrike(),
        close_open_at_end=True,
    )
    assert len(port_illiquid.trades) == 1
    # Roll on t2 was skipped, so PE removal at t3 removed 22000PE leaving 22000CE only (no 22100CE added)
    assert port_illiquid.trades[0].legs_summary == "-1x22000CE"
