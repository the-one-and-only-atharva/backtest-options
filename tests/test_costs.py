"""Tests for NSECostModel fees, slippage, expiry settlement, and Portfolio accounting."""

from datetime import date, datetime

import pytest

from backtest_options.costs import NSECostModel
from backtest_options.engine import BacktestEngine
from backtest_options.models import ChainSnapshot, OptionQuote, OrderRequest, buy, sell
from backtest_options.portfolio import Portfolio
from backtest_options.risk import RiskRules
from backtest_options.strategies import ShortStraddle, Strategy

from .helpers import EXPIRY, INITIAL_CAPITAL, LOT_SIZE, make_chain, make_tick


def test_zero_cost_model() -> None:
    zero = NSECostModel.zero()
    assert zero.fill_price(100.0, side=+1) == 100.0
    assert zero.fill_price(100.0, side=-1) == 100.0
    assert zero.leg_cost(100.0, quantity=50, side=+1) == 0.0
    assert zero.leg_cost(100.0, quantity=50, side=-1) == 0.0
    assert zero.leg_execution(100.0, quantity=50, side=-1) == (0.0, 0.0)
    assert zero.expiry_cost(150.0, quantity=50, side=+1) == 0.0


def test_leg_cost_and_execution_sell_and_buy() -> None:
    model = NSECostModel()

    # SELL 50 units at market 100.0 -> 20 bps adverse slip => 99.80
    sell_cost, sell_slip = model.leg_execution(100.0, quantity=50, side=-1)
    assert sell_slip == pytest.approx(10.0)
    sell_turnover = 99.80 * 50
    sell_taxable = 20.0 + sell_turnover * (0.0003503 + 0.00009 + 0.000005 + 0.000001)
    expected_sell_cost = sell_taxable * 1.18 + sell_turnover * 0.0015
    assert sell_cost == pytest.approx(expected_sell_cost)

    # BUY 50 units at market 100.0 -> 20 bps adverse slip => 100.20
    buy_cost, buy_slip = model.leg_execution(100.0, quantity=50, side=+1)
    assert buy_slip == pytest.approx(10.0)
    buy_turnover = 100.20 * 50
    buy_taxable = 20.0 + buy_turnover * (0.0003503 + 0.00009 + 0.000005 + 0.000001)
    expected_buy_cost = buy_taxable * 1.18 + buy_turnover * 0.00003
    assert buy_cost == pytest.approx(expected_buy_cost)


def test_adverse_tick_rounding_and_floors() -> None:
    model = NSECostModel(slippage_bps=20.0, min_slippage_ticks=1, tick_size=0.05)

    # IEEE-754 exact-tick boundary stability (100.05 / 0.05 == 2001.0000000000002)
    no_slip = NSECostModel(slippage_bps=0.0, min_slippage_ticks=0, tick_size=0.05)
    assert no_slip.fill_price(100.05, side=+1) == 100.05
    assert no_slip.fill_price(100.05, side=-1) == 100.05

    # Cheap OTM leg uses 1-tick minimum slippage instead of rounding 0.004 -> 0
    assert model.fill_price(2.0, side=+1) == 2.05
    assert model.fill_price(2.0, side=-1) == 1.95

    # Non-multiple of 0.05 rounds adversely (up for buy, down for sell)
    # 55.0 * 1.002 = 55.11 -> ceil to 55.15; 55.0 * 0.998 = 54.89 -> floor to 54.85
    assert model.fill_price(55.0, side=+1) == 55.15
    assert model.fill_price(55.0, side=-1) == 54.85

    # Sell fill never drops below 1 tick (0.05), and sub-tick prices don't round upward
    assert model.fill_price(0.05, side=-1) == 0.05
    assert model.fill_price(0.03, side=-1) == 0.03
    assert model.fill_price(0.0, side=+1) == 0.0


def test_cost_model_validation() -> None:
    with pytest.raises(ValueError):
        NSECostModel(brokerage_per_order=-1.0)


def test_remove_legs_partial_atomic_roll_and_expired_settlement() -> None:
    model = NSECostModel()
    near_exp = EXPIRY
    far_exp = date(2024, 1, 11)
    t0 = datetime(2024, 1, 2, 9, 30)
    t1 = datetime(2024, 1, 3, 9, 30)
    t2 = datetime(2024, 1, 4, 9, 30)
    t_after_near = datetime(2024, 1, 5, 9, 30)

    def _q(exp: date, strike: int, opt_type: str, ts: datetime, px: float) -> OptionQuote:
        tag = f"{exp:%y%m%d}"
        return OptionQuote(f"NIFTY{tag}{strike}{opt_type}", exp, strike, opt_type, ts, px, volume=100)

    c0 = ChainSnapshot.from_quotes(
        t0,
        22000.0,
        [
            _q(near_exp, 22000, "CE", t0, 120.0),
            _q(near_exp, 22000, "PE", t0, 100.0),
        ],
    )
    c1 = ChainSnapshot.from_quotes(
        t1,
        22050.0,
        [
            _q(near_exp, 22000, "CE", t1, 90.0),
            _q(near_exp, 22000, "PE", t1, 70.0),
        ],
    )
    c2 = ChainSnapshot.from_quotes(
        t2,
        22100.0,
        [
            _q(near_exp, 22000, "CE", t2, 110.0),
            _q(near_exp, 22000, "PE", t2, 40.0),
            _q(far_exp, 22100, "CE", t2, 160.0),
        ],
    )
    c_after = ChainSnapshot.from_quotes(
        t_after_near,
        22200.0,
        [
            _q(far_exp, 22100, "CE", t_after_near, 190.0),
        ],
    )

    port = Portfolio(
        initial_capital=INITIAL_CAPITAL,
        lot_size=LOT_SIZE,
        cost_model=model,
        margin_manager=None,
    )
    ce_entry = c0.quote_by_strike(near_exp, 22000, "CE")
    pe_entry = c0.quote_by_strike(near_exp, 22000, "PE")
    assert ce_entry is not None and pe_entry is not None
    pos = port.open_position(OrderRequest("Straddle", [sell(ce_entry, lots=2), sell(pe_entry, lots=1)]), c0)
    assert pos is not None

    ce_leg, pe_leg = pos.legs
    c_ce_in, s_ce_in = model.leg_execution(120.0, 2 * LOT_SIZE, side=-1)
    c_pe_in, s_pe_in = model.leg_execution(100.0, LOT_SIZE, side=-1)

    # Partial 1-lot removal of the 2-lot short call on c1
    pos.mark_to_market(c1)
    assert port.remove_legs(pos, [(ce_leg, 1)], c1) is True
    assert ce_leg.lots == 1
    assert len(pos.legs) == 2

    c_ce_part, s_ce_part = model.leg_execution(90.0, LOT_SIZE, side=+1)
    gross_part = (120.0 - 90.0) * LOT_SIZE
    settled_part = gross_part - c_ce_part - s_ce_part
    assert pos.realized_pnl == pytest.approx(gross_part)
    assert pos.settled_pnl == pytest.approx(settled_part)
    assert port.cash - INITIAL_CAPITAL == pytest.approx(settled_part)
    assert port.equity - INITIAL_CAPITAL == pytest.approx(pos.net_pnl)
    assert port.unrealized_pnl == pytest.approx(pos.net_pnl - settled_part)

    # Atomic roll of remaining short call to far expiry on c2 (position.expiry remains near_exp due to PE)
    pos.mark_to_market(c2)
    far_ce = c2.quote_by_strike(far_exp, 22100, "CE")
    assert far_ce is not None
    assert port.adjust_legs(pos, c2, add=[sell(far_ce, lots=1)], remove=[ce_leg]) is True
    assert len(pos.legs) == 2
    assert pos.expiry == near_exp

    c_ce_rem, s_ce_rem = model.leg_execution(110.0, LOT_SIZE, side=+1)
    c_far_in, s_far_in = model.leg_execution(160.0, LOT_SIZE, side=-1)
    gross_rem = (120.0 - 110.0) * LOT_SIZE
    settled_rem = gross_rem - c_ce_rem - s_ce_rem
    assert pos.realized_pnl == pytest.approx(gross_part + gross_rem)
    assert pos.settled_pnl == pytest.approx(settled_part + settled_rem)
    assert port.cash - INITIAL_CAPITAL == pytest.approx(pos.settled_pnl)
    assert port.equity - INITIAL_CAPITAL == pytest.approx(pos.net_pnl)

    # Expired near-expiry put removal after near_exp settles intrinsically with zero slippage
    assert port.remove_legs(pos, [pe_leg], c_after) is True
    assert pos.expiry == far_exp
    assert len(pos.legs) == 1
    c_pe_exp = model.expiry_cost(0.0, LOT_SIZE, side=-1)
    gross_pe = (100.0 - 0.0) * LOT_SIZE
    settled_pe = gross_pe - c_pe_exp
    assert pos.realized_pnl == pytest.approx(gross_part + gross_rem + gross_pe)
    assert pos.settled_pnl == pytest.approx(settled_part + settled_rem + settled_pe)

    # Close remaining far leg at c_after marks
    pos.mark_to_market(c_after)
    trade = port.close_position(pos, c_after, "SIGNAL_EXIT")
    c_far_out, s_far_out = model.leg_execution(190.0, LOT_SIZE, side=+1)
    gross_far = (160.0 - 190.0) * LOT_SIZE

    expected_gross = gross_part + gross_rem + gross_pe + gross_far
    expected_costs = c_ce_in + c_pe_in + c_ce_part + c_ce_rem + c_far_in + c_pe_exp + c_far_out
    expected_slippage = s_ce_in + s_pe_in + s_ce_part + s_ce_rem + s_far_in + s_far_out
    assert trade.gross_pnl == pytest.approx(expected_gross)
    assert trade.costs == pytest.approx(expected_costs)
    assert trade.slippage == pytest.approx(expected_slippage)
    assert trade.net_pnl == pytest.approx(expected_gross - expected_costs - expected_slippage)
    assert port.cash - INITIAL_CAPITAL == pytest.approx(trade.net_pnl)
    assert port.unrealized_pnl == pytest.approx(0.0)
    assert port.equity == pytest.approx(port.cash)
    with pytest.raises(ValueError):
        NSECostModel(tick_size=0.0)
    with pytest.raises(ValueError):
        NSECostModel(min_slippage_ticks=-1)

    model = NSECostModel()
    with pytest.raises(ValueError):
        model.fill_price(100.0, side=0)
    with pytest.raises(ValueError):
        model.leg_cost(100.0, quantity=50, side=0)


def test_expiry_cost_exercise_rules() -> None:
    model = NSECostModel()
    # Only long ITM options held to expiry pay 0.15% exercised-option STT
    assert model.expiry_cost(intrinsic_price=100.0, quantity=50, side=+1) == pytest.approx(
        100.0 * 50 * 0.0015
    )
    assert model.expiry_cost(intrinsic_price=0.0, quantity=50, side=+1) == 0.0
    assert model.expiry_cost(intrinsic_price=100.0, quantity=50, side=-1) == 0.0


def test_portfolio_round_trip_costs_and_slippage() -> None:
    model = NSECostModel()
    t0 = datetime(2024, 1, 2, 9, 30)
    t1 = datetime(2024, 1, 2, 9, 35)
    t2 = datetime(2024, 1, 3, 9, 30)

    ticks = [
        make_tick(t0, 22000.0, 100.0, 100.0),
        make_tick(t1, 22000.0, 100.0, 100.0),
        make_tick(t2, 22000.0, 60.0, 60.0),
    ]
    portfolio = Portfolio(
        initial_capital=INITIAL_CAPITAL,
        lot_size=LOT_SIZE,
        cost_model=model,
        margin_manager=None,
    )
    BacktestEngine(
        data=ticks,
        strategy=ShortStraddle(target_dte=7, min_dte=0, max_dte=30, lots=1),
        portfolio=portfolio,
        risk_rules=RiskRules(expiry_exit_time=None),
    ).run()

    assert len(portfolio.trades) == 1
    trade = portfolio.trades[0]

    # Entry at t1: sell 100 CE + sell 100 PE; Exit at t2: buy 60 CE + buy 60 PE
    c_in, s_in = model.leg_execution(100.0, LOT_SIZE, side=-1)
    c_out, s_out = model.leg_execution(60.0, LOT_SIZE, side=+1)
    expected_costs = 2 * (c_in + c_out)
    expected_slippage = 2 * (s_in + s_out)

    assert trade.gross_pnl == pytest.approx(4000.0)
    assert trade.costs == pytest.approx(expected_costs)
    assert trade.slippage == pytest.approx(expected_slippage)
    assert trade.net_pnl == pytest.approx(trade.gross_pnl - trade.costs - trade.slippage)
    assert portfolio.cash - INITIAL_CAPITAL == pytest.approx(trade.net_pnl)

    # Entry bar equity (index 1) already reflects entry costs and slippage immediately
    assert portfolio.equity_curve["equity"][1] == pytest.approx(
        INITIAL_CAPITAL - 2 * (c_in + s_in)
    )
    assert portfolio.equity_curve["equity"][-1] == pytest.approx(portfolio.cash)


def test_portfolio_add_legs_and_expired_settlement_costs() -> None:
    model = NSECostModel()
    t0 = datetime(2024, 1, 2, 9, 30)
    t1 = datetime(2024, 1, 3, 9, 30)
    t2 = datetime(2024, 1, 4, 9, 30)
    t_after = datetime(2024, 1, 5, 9, 30)  # DTE < 0 relative to EXPIRY (2024-01-04)

    class _SpreadWithAdj(Strategy):
        name = "SpreadWithAdj"

        def on_tick(self, chain: ChainSnapshot, portfolio: Portfolio):
            if not portfolio.open_positions and not portfolio.trades:
                sc = chain.quote_by_strike(EXPIRY, 22000, "CE")
                return [OrderRequest(self.name, [sell(sc)])] if sc else ()
            return ()

        def adjust_position(self, position, chain: ChainSnapshot, portfolio: Portfolio):
            if len(position.legs) == 1 and chain.timestamp == t1:
                lc = chain.quote_by_strike(EXPIRY, 22100, "CE")
                return [buy(lc)] if lc else ()
            return ()

    data = [
        make_chain(t0, 22000.0, [(22000, "CE", 120.0, 100, 0.5, 0.0, 0.0, 0.0)]),
        make_chain(
            t1,
            22000.0,
            [
                (22000, "CE", 120.0, 100, 0.5, 0.0, 0.0, 0.0),
                (22100, "CE", 50.0, 100, 0.3, 0.0, 0.0, 0.0),
            ],
        ),
        make_chain(
            t2,
            22050.0,
            [
                (22000, "CE", 130.0, 100, 0.6, 0.0, 0.0, 0.0),
                (22100, "CE", 55.0, 100, 0.3, 0.0, 0.0, 0.0),
            ],
        ),
        make_chain(
            t_after,
            22200.0,  # Both legs settle ITM: 22000CE=200 (short), 22100CE=100 (long)
            [(22500, "CE", 10.0, 100, 0.1, 0.0, 0.0, 0.0)],
        ),
    ]
    portfolio = Portfolio(
        initial_capital=INITIAL_CAPITAL,
        lot_size=LOT_SIZE,
        cost_model=model,
        margin_manager=None,
    )
    BacktestEngine(
        data=data,
        strategy=_SpreadWithAdj(),
        portfolio=portfolio,
        risk_rules=RiskRules(expiry_exit_time=None),
        close_open_at_end=False,
    ).run()

    assert len(portfolio.trades) == 1
    trade = portfolio.trades[0]
    assert trade.exit_reason == "EXPIRED"

    c_short, s_short = model.leg_execution(120.0, LOT_SIZE, side=-1)
    c_wing, s_wing = model.leg_execution(55.0, LOT_SIZE, side=+1)
    c_expiry = model.expiry_cost(intrinsic_price=100.0, quantity=LOT_SIZE, side=+1)

    # Gross PnL: short 22000CE (120 -> 200 = -80) + long 22100CE (55 -> 100 = +45) => -35 * 50 = -1750
    assert trade.gross_pnl == pytest.approx(-1750.0)
    assert trade.costs == pytest.approx(c_short + c_wing + c_expiry)
    assert trade.slippage == pytest.approx(s_short + s_wing)  # zero exit slippage on EXPIRED
    assert trade.net_pnl == pytest.approx(trade.gross_pnl - trade.costs - trade.slippage)
    assert portfolio.cash - INITIAL_CAPITAL == pytest.approx(trade.net_pnl)


def test_cost_model_validation_and_repr() -> None:
    default_model = NSECostModel()
    assert default_model.brokerage_per_order == 20.0
    assert default_model.tick_size == 0.05
    assert "NSECostModel(" in repr(default_model)

    custom = NSECostModel(slippage_bps=10.0)
    assert custom.slippage_bps == 10.0
    assert custom.brokerage_per_order == 20.0

    with pytest.raises(ValueError):
        NSECostModel(tick_size=0.0)
    with pytest.raises(ValueError):
        NSECostModel(brokerage_per_order=-1.0)


def test_remove_legs_partial_atomic_roll_and_expired_settlement() -> None:
    model = NSECostModel()
    near_exp = EXPIRY
    far_exp = date(2024, 1, 11)
    t0 = datetime(2024, 1, 2, 9, 30)
    t1 = datetime(2024, 1, 3, 9, 30)
    t2 = datetime(2024, 1, 4, 9, 30)
    t_after_near = datetime(2024, 1, 5, 9, 30)

    def _q(exp: date, strike: int, opt_type: str, ts: datetime, px: float) -> OptionQuote:
        tag = f"{exp:%y%m%d}"
        return OptionQuote(f"NIFTY{tag}{strike}{opt_type}", exp, strike, opt_type, ts, px, volume=100)

    c0 = ChainSnapshot.from_quotes(
        t0,
        22000.0,
        [
            _q(near_exp, 22000, "CE", t0, 120.0),
            _q(near_exp, 22000, "PE", t0, 100.0),
        ],
    )
    c1 = ChainSnapshot.from_quotes(
        t1,
        22050.0,
        [
            _q(near_exp, 22000, "CE", t1, 90.0),
            _q(near_exp, 22000, "PE", t1, 70.0),
        ],
    )
    c2 = ChainSnapshot.from_quotes(
        t2,
        22100.0,
        [
            _q(near_exp, 22000, "CE", t2, 110.0),
            _q(near_exp, 22000, "PE", t2, 40.0),
            _q(far_exp, 22100, "CE", t2, 160.0),
        ],
    )
    c_after = ChainSnapshot.from_quotes(
        t_after_near,
        22200.0,
        [
            _q(far_exp, 22100, "CE", t_after_near, 190.0),
        ],
    )

    port = Portfolio(
        initial_capital=INITIAL_CAPITAL,
        lot_size=LOT_SIZE,
        cost_model=model,
        margin_manager=None,
    )
    ce_entry = c0.quote_by_strike(near_exp, 22000, "CE")
    pe_entry = c0.quote_by_strike(near_exp, 22000, "PE")
    assert ce_entry is not None and pe_entry is not None
    pos = port.open_position(OrderRequest("Straddle", [sell(ce_entry, lots=2), sell(pe_entry, lots=1)]), c0)
    assert pos is not None

    ce_leg, pe_leg = pos.legs
    c_ce_in, s_ce_in = model.leg_execution(120.0, 2 * LOT_SIZE, side=-1)
    c_pe_in, s_pe_in = model.leg_execution(100.0, LOT_SIZE, side=-1)

    # Partial 1-lot removal of the 2-lot short call on c1
    pos.mark_to_market(c1)
    assert port.remove_legs(pos, [(ce_leg, 1)], c1) is True
    assert ce_leg.lots == 1
    assert len(pos.legs) == 2

    c_ce_part, s_ce_part = model.leg_execution(90.0, LOT_SIZE, side=+1)
    gross_part = (120.0 - 90.0) * LOT_SIZE
    settled_part = gross_part - c_ce_part - s_ce_part
    assert pos.realized_pnl == pytest.approx(gross_part)
    assert pos.settled_pnl == pytest.approx(settled_part)
    assert port.cash - INITIAL_CAPITAL == pytest.approx(settled_part)
    assert port.equity - INITIAL_CAPITAL == pytest.approx(pos.net_pnl)
    assert port.unrealized_pnl == pytest.approx(pos.net_pnl - settled_part)

    # Atomic roll of remaining short call to far expiry on c2 (position.expiry remains near_exp due to PE)
    pos.mark_to_market(c2)
    far_ce = c2.quote_by_strike(far_exp, 22100, "CE")
    assert far_ce is not None
    assert port.adjust_legs(pos, c2, add=[sell(far_ce, lots=1)], remove=[ce_leg]) is True
    assert len(pos.legs) == 2
    assert pos.expiry == near_exp

    c_ce_rem, s_ce_rem = model.leg_execution(110.0, LOT_SIZE, side=+1)
    c_far_in, s_far_in = model.leg_execution(160.0, LOT_SIZE, side=-1)
    gross_rem = (120.0 - 110.0) * LOT_SIZE
    settled_rem = gross_rem - c_ce_rem - s_ce_rem
    assert pos.realized_pnl == pytest.approx(gross_part + gross_rem)
    assert pos.settled_pnl == pytest.approx(settled_part + settled_rem)
    assert port.cash - INITIAL_CAPITAL == pytest.approx(pos.settled_pnl)
    assert port.equity - INITIAL_CAPITAL == pytest.approx(pos.net_pnl)

    # Expired near-expiry put removal after near_exp settles intrinsically with zero slippage
    assert port.remove_legs(pos, [pe_leg], c_after) is True
    assert pos.expiry == far_exp
    assert len(pos.legs) == 1
    c_pe_exp = model.expiry_cost(0.0, LOT_SIZE, side=-1)
    gross_pe = (100.0 - 0.0) * LOT_SIZE
    settled_pe = gross_pe - c_pe_exp
    assert pos.realized_pnl == pytest.approx(gross_part + gross_rem + gross_pe)
    assert pos.settled_pnl == pytest.approx(settled_part + settled_rem + settled_pe)

    # Close remaining far leg at c_after marks
    pos.mark_to_market(c_after)
    trade = port.close_position(pos, c_after, "SIGNAL_EXIT")
    c_far_out, s_far_out = model.leg_execution(190.0, LOT_SIZE, side=+1)
    gross_far = (160.0 - 190.0) * LOT_SIZE

    expected_gross = gross_part + gross_rem + gross_pe + gross_far
    expected_costs = c_ce_in + c_pe_in + c_ce_part + c_ce_rem + c_far_in + c_pe_exp + c_far_out
    expected_slippage = s_ce_in + s_pe_in + s_ce_part + s_ce_rem + s_far_in + s_far_out
    assert trade.gross_pnl == pytest.approx(expected_gross)
    assert trade.costs == pytest.approx(expected_costs)
    assert trade.slippage == pytest.approx(expected_slippage)
    assert trade.net_pnl == pytest.approx(expected_gross - expected_costs - expected_slippage)
    assert port.cash - INITIAL_CAPITAL == pytest.approx(trade.net_pnl)
    assert port.unrealized_pnl == pytest.approx(0.0)
    assert port.equity == pytest.approx(port.cash)
