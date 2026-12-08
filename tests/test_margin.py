"""Tests for backtest_options.margin, Fyers API regression anchors, and engine margin checks."""

from datetime import date, datetime, timedelta

import pytest

from backtest_options.costs import NSECostModel
from backtest_options.engine import BacktestEngine
from backtest_options.margin import (
    EWMAVolatilityTracker,
    MarginLeg,
    MarginManager,
    NSEMarginModel,
    nifty_lot_size,
)
from backtest_options.models import ChainSnapshot, Leg, OptionQuote, OrderRequest, buy, sell
from backtest_options.portfolio import Portfolio
from backtest_options.risk import RiskRules
from backtest_options.strategies import Strategy


def test_nifty_lot_size_schedule_and_override() -> None:
    assert nifty_lot_size(date(2021, 7, 28)) == 75
    assert nifty_lot_size(date(2021, 7, 29)) == 50
    assert nifty_lot_size(date(2024, 5, 1)) == 50
    assert nifty_lot_size(date(2024, 5, 2)) == 25
    assert nifty_lot_size(date(2024, 5, 30)) == 50  # May monthly contract stayed 50
    assert nifty_lot_size(date(2024, 12, 30)) == 25
    assert nifty_lot_size(date(2025, 1, 30)) == 25  # Jan monthly contract stayed 25
    assert nifty_lot_size(date(2024, 12, 31)) == 75
    assert nifty_lot_size(date(2025, 12, 31)) == 75
    assert nifty_lot_size(date(2026, 1, 1)) == 65
    assert nifty_lot_size(date(2026, 12, 29)) == 65

    assert nifty_lot_size(date(2026, 1, 1), fixed_lot_size=50) == 50
    with pytest.raises(ValueError):
        nifty_lot_size(date(2026, 1, 1), fixed_lot_size=0)


def test_ewma_volatility_tracker_causal_and_floors() -> None:
    tracker = EWMAVolatilityTracker(decay=0.94, initial_daily_sigma=0.01)
    d1 = date(2026, 1, 2)
    d2 = date(2026, 1, 5)
    d3 = date(2026, 1, 6)

    # Intraday ticks on d1 do not mutate variance or prev_close
    tracker.update(d1, 25_000.0)
    sigma0 = tracker.daily_sigma
    tracker.update(d1, 25_500.0)
    tracker.update(d1, 24_800.0)
    assert tracker.daily_sigma == sigma0
    assert tracker.prev_close is None

    # Moving to d2 records d1 close, still only 1 session close so no return yet
    tracker.update(d2, 25_100.0)
    assert tracker.prev_close == 24_800.0
    assert tracker.daily_sigma == sigma0

    # Intraday spike on d2 is still causal (does not update variance until d3)
    tracker.update(d2, 26_200.0)
    assert tracker.daily_sigma == sigma0

    # Advancing to d3 rolls d2's return into EWMA
    tracker.update(d3, 26_300.0)
    assert tracker.prev_close == 26_200.0
    assert tracker.daily_sigma > sigma0

    # Calm regime uses 9.3% PSR and 4.0% VSR floors; >= 270 DTE uses 17.7%
    calm = EWMAVolatilityTracker(decay=0.94, initial_daily_sigma=0.005)
    assert calm.psr(dte=30) == pytest.approx(0.093)
    assert calm.psr(dte=270) == pytest.approx(0.177)
    assert calm.vsr() == pytest.approx(0.04)

    # Large consecutive +/-4% daily shocks breach the 9.3% PSR and 4% VSR floors
    shock = EWMAVolatilityTracker(decay=0.94, initial_daily_sigma=0.01)
    spot = 25_000.0
    for i in range(15):
        day = date(2026, 2, 1) + timedelta(days=i)
        spot *= 1.04 if i % 2 == 0 else 0.96
        shock.update(day, spot)
    assert shock.psr(dte=30) > 0.093
    assert shock.vsr() > 0.04


def test_exposure_margin_rules() -> None:
    model = NSEMarginModel()
    as_of = date(2026, 12, 5)
    exp_normal = date(2026, 12, 29)
    exp_far = date(2027, 1, 25)
    exp_long_dated = as_of + timedelta(days=270)
    spot = 25_000.0
    qty = 65

    # Standard short CE/PE -> 2%
    ce_atm = MarginLeg(exp_normal, 25_000, "CE", -1, qty, 400.0, 14.5)
    pe_atm = MarginLeg(exp_normal, 25_000, "PE", -1, qty, 350.0, 14.5)
    assert model.portfolio_margin([ce_atm], spot, as_of).exposure == pytest.approx(0.02 * spot * qty)

    # Long option -> 0 exposure & 0 span
    ce_long = MarginLeg(exp_normal, 25_000, "CE", +1, qty, 400.0, 14.5)
    long_bd = model.portfolio_margin([ce_long], spot, as_of)
    assert long_bd.exposure == 0.0
    assert long_bd.span == 0.0
    assert long_bd.total == 0.0

    # Deep OTM (>10% from spot) -> 3%, just inside 10% -> 2%
    ce_inside = MarginLeg(exp_normal, 27_500, "CE", -1, qty, 5.0, 14.5)  # exactly +10%
    ce_deep = MarginLeg(exp_normal, 27_550, "CE", -1, qty, 4.0, 14.5)    # > +10%
    pe_inside = MarginLeg(exp_normal, 22_500, "PE", -1, qty, 5.0, 14.5)  # exactly -10%
    pe_deep = MarginLeg(exp_normal, 22_450, "PE", -1, qty, 4.0, 14.5)    # < -10%
    assert model.portfolio_margin([ce_inside], spot, as_of).exposure == pytest.approx(0.02 * spot * qty)
    assert model.portfolio_margin([ce_deep], spot, as_of).exposure == pytest.approx(0.03 * spot * qty)
    assert model.portfolio_margin([pe_inside], spot, as_of).exposure == pytest.approx(0.02 * spot * qty)
    assert model.portfolio_margin([pe_deep], spot, as_of).exposure == pytest.approx(0.03 * spot * qty)

    # Long-dated (>=270 DTE) -> 5%
    ce_leap = MarginLeg(exp_long_dated, 25_000, "CE", -1, qty, 1500.0, 14.5)
    assert model.portfolio_margin([ce_leap], spot, as_of).exposure == pytest.approx(0.05 * spot * qty)

    # Expiry-day add-on (+2%): 4% regular, 5% deep OTM
    ce_exp_reg = MarginLeg(as_of, 25_000, "CE", -1, qty, 50.0, 14.5)
    ce_exp_deep = MarginLeg(as_of, 28_000, "CE", -1, qty, 1.0, 14.5)
    assert model.portfolio_margin([ce_exp_reg], spot, as_of).exposure == pytest.approx(0.04 * spot * qty)
    assert model.portfolio_margin([ce_exp_deep], spot, as_of).exposure == pytest.approx(0.05 * spot * qty)

    # Zero netting across short straddle, iron fly, and riskless box
    straddle = [ce_atm, pe_atm]
    assert model.portfolio_margin(straddle, spot, as_of).exposure == pytest.approx(0.04 * spot * qty)
    box = [
        MarginLeg(exp_normal, 25_000, "CE", +1, qty, 400.0, 14.5),
        MarginLeg(exp_normal, 25_500, "CE", -1, qty, 180.0, 14.5),
        MarginLeg(exp_normal, 25_500, "PE", +1, qty, 600.0, 14.5),
        MarginLeg(exp_normal, 25_000, "PE", -1, qty, 350.0, 14.5),
    ]
    box_bd = model.portfolio_margin(box, spot, as_of)
    assert box_bd.span == pytest.approx(0.0, abs=1e-6)
    assert box_bd.exposure == pytest.approx(0.04 * spot * qty)

    # Option calendar pays full 2% exposure on short leg
    opt_cal = [
        MarginLeg(exp_normal, 25_000, "CE", -1, qty, 400.0, 14.5),
        MarginLeg(exp_far, 25_000, "CE", +1, qty, 600.0, 14.5),
    ]
    assert model.portfolio_margin(opt_cal, spot, as_of).exposure == pytest.approx(0.02 * spot * qty)


def test_span_nov_calendar_and_expiry_isolation() -> None:
    model = NSEMarginModel()
    as_of = date(2026, 12, 5)
    exp_near = date(2026, 12, 8)
    exp_far = date(2026, 12, 29)
    spot = 25_700.0
    qty = 65

    # Short straddle SPAN ~ max(CE, PE), strictly less than sum(CE, PE), positive benefit
    ce = MarginLeg(exp_far, 25_700, "CE", -1, qty, 447.0, 14.5)
    pe = MarginLeg(exp_far, 25_700, "PE", -1, qty, 321.0, 14.5)
    ce_bd = model.portfolio_margin([ce], spot, as_of)
    pe_bd = model.portfolio_margin([pe], spot, as_of)
    straddle_bd = model.portfolio_margin([ce, pe], spot, as_of, include_benefit=True)
    assert straddle_bd.span < ce_bd.span + pe_bd.span
    assert straddle_bd.span >= max(ce_bd.span, pe_bd.span) * 0.99
    assert straddle_bd.benefit > 0.0

    # 500-pt Iron Fly SPAN ~ 500 * qty because of -NOV
    wings = [
        MarginLeg(exp_far, 26_200, "CE", +1, qty, 208.0, 14.5),
        MarginLeg(exp_far, 25_200, "PE", +1, qty, 146.5, 14.5),
    ]
    fly_bd = model.portfolio_margin([ce, pe, *wings], spot, as_of)
    assert 450.0 * qty <= fly_bd.span <= 510.0 * qty

    # Deep ITM short option SPAN includes full intrinsic liability + PSR move
    deep_itm_pe = MarginLeg(exp_far, 30_000, "PE", -1, qty, 4130.0, 14.5)
    itm_bd = model.portfolio_margin([deep_itm_pe], spot, as_of)
    assert itm_bd.span > (30_000 - spot + 0.093 * spot * 0.8) * qty

    # 2L:1S put ratio spread has zero SPAN (only exposure remains)
    ratio_2l1s = [
        MarginLeg(exp_far, 25_700, "PE", +1, 2 * qty, 321.0, 14.5),
        MarginLeg(exp_far, 25_200, "PE", -1, qty, 146.5, 14.5),
    ]
    ratio_bd = model.portfolio_margin(ratio_2l1s, spot, as_of)
    assert ratio_bd.span == pytest.approx(0.0, abs=1e-6)
    assert ratio_bd.exposure == pytest.approx(0.02 * spot * qty)

    # Multi-lot scaling is exact
    ce_2x = MarginLeg(exp_far, 25_700, "CE", -1, 2 * qty, 447.0, 14.5)
    ce_5x = MarginLeg(exp_far, 25_700, "CE", -1, 5 * qty, 447.0, 14.5)
    bd_1 = model.portfolio_margin([ce], spot, as_of)
    bd_2 = model.portfolio_margin([ce_2x], spot, as_of)
    bd_5 = model.portfolio_margin([ce_5x], spot, as_of)
    assert bd_2.total == pytest.approx(2.0 * bd_1.total)
    assert bd_5.total == pytest.approx(5.0 * bd_1.total)

    # Expiry-day calendar isolation: before expiry, calendar gets offset; on expiry day, offset vanishes
    cal_legs = [
        MarginLeg(exp_near, 25_700, "CE", -1, qty, 90.0, 14.5),
        MarginLeg(exp_far, 25_700, "CE", +1, qty, 447.0, 14.5),
    ]
    cal_before = model.portfolio_margin(cal_legs, spot, as_of)
    short_alone_on_exp = model.portfolio_margin([cal_legs[0]], spot, exp_near)
    cal_on_exp = model.portfolio_margin(cal_legs, spot, exp_near)
    assert cal_before.span < short_alone_on_exp.span
    assert cal_on_exp.span == pytest.approx(short_alone_on_exp.span)


def test_fyers_live_api_regression_anchors() -> None:
    """Verify offline model against 8 live Fyers span_margin API anchors (2026-12-05)."""

    model = NSEMarginModel()
    as_of = date(2026, 12, 5)
    s_span = 25_698.9
    s_live = 27_643.95
    qty = 65
    w1 = date(2026, 12, 8)
    m1 = date(2026, 12, 29)
    m2 = date(2027, 1, 25)

    def opt(exp: date, k: int, t: str, side: int, px: float = 0.0) -> MarginLeg:
        return MarginLeg(exp, k, t, side, qty, px, 14.5)  # type: ignore[arg-type]

    anchors = [
        ("m1_atm_straddle_25700", [opt(m1, 25700, "CE", -1), opt(m1, 25700, "PE", -1)], 71874.27, 230770.67),
        ("w1_atm_straddle_25700", [opt(w1, 25700, "CE", -1), opt(w1, 25700, "PE", -1)], 71874.27, 224634.67),
        (
            "m1_iron_fly_25700_500",
            [opt(m1, 25700, "CE", -1), opt(m1, 25700, "PE", -1), opt(m1, 26200, "CE", +1), opt(m1, 25200, "PE", +1)],
            71874.27,
            104455.27,
        ),
        (
            "m1_iron_condor_25200_26200_500",
            [opt(m1, 26200, "CE", -1), opt(m1, 25200, "PE", -1), opt(m1, 26700, "CE", +1), opt(m1, 24700, "PE", +1)],
            71874.27,
            102098.27,
        ),
        (
            "m1_deep_otm_strangle_29000_22500",
            [opt(m1, 29000, "CE", -1), opt(m1, 22500, "PE", -1)],
            107811.40,
            146692.65,
        ),
        ("cal_25700_CE_short_w1_long_m1", [opt(w1, 25700, "CE", -1), opt(m1, 25700, "CE", +1)], 35937.14, 51060.30),
        ("cal_25700_CE_short_m1_long_m2", [opt(m1, 25700, "CE", -1), opt(m2, 25700, "CE", +1)], 35937.14, 51873.14),
        (
            "m1_box_500",
            [opt(m1, 25700, "CE", +1), opt(m1, 26200, "CE", -1), opt(m1, 26200, "PE", +1), opt(m1, 25700, "PE", -1)],
            71874.27,
            71874.27,
        ),
    ]

    for name, legs, exp_expo, exp_total in anchors:
        bd = model.portfolio_margin(legs, spot=s_live, as_of=as_of, spot_span=s_span)
        assert bd.exposure == pytest.approx(exp_expo, abs=0.05), f"{name} exposure mismatch"
        rel_err = abs(bd.total - exp_total) / exp_total
        assert rel_err <= 0.03, f"{name} total mismatch: got {bd.total:.2f}, expected {exp_total:.2f} ({rel_err:.2%})"


def test_order_margin_execution_sequences() -> None:
    model = NSEMarginModel()
    as_of = date(2026, 12, 5)
    exp = date(2026, 12, 29)
    spot = 25_700.0
    qty = 65

    # Naked long option -> total=0, upfront = buy_premium = price * qty
    long_call = MarginLeg(exp, 25_700, "CE", +1, qty, 447.0, 14.5)
    long_bd = model.order_margin([], [long_call], spot, as_of)
    assert long_bd.total == 0.0
    assert long_bd.buy_premium == pytest.approx(447.0 * qty)
    assert long_bd.upfront == pytest.approx(447.0 * qty)

    # Put credit spread [SELL, BUY]: as_given spikes to naked short; buy_first stays hedged
    short_put = MarginLeg(exp, 25_200, "PE", -1, qty, 146.5, 14.5)
    long_put = MarginLeg(exp, 24_700, "PE", +1, qty, 64.9, 14.5)
    naked_short = model.portfolio_margin([short_put], spot, as_of).total
    spread_sell_first = model.order_margin([], [short_put, long_put], spot, as_of, execution_order="as_given")
    spread_buy_first = model.order_margin([], [short_put, long_put], spot, as_of, execution_order="buy_first")
    spread_sim = model.order_margin([], [short_put, long_put], spot, as_of, execution_order="simultaneous")

    assert spread_sell_first.total == pytest.approx(spread_buy_first.total)
    assert spread_sell_first.upfront == pytest.approx(naked_short)
    assert spread_buy_first.upfront == pytest.approx(spread_buy_first.total + 64.9 * qty)
    assert spread_sim.upfront == pytest.approx(spread_buy_first.upfront)

    # Iron Fly [SELL CE, SELL PE, BUY CE, BUY PE]: as_given spikes to straddle; buy_first stays near hedged
    short_ce = MarginLeg(exp, 25_700, "CE", -1, qty, 447.0, 14.5)
    short_pe = MarginLeg(exp, 25_700, "PE", -1, qty, 321.1, 14.5)
    long_ce = MarginLeg(exp, 26_200, "CE", +1, qty, 208.0, 14.5)
    long_pe = MarginLeg(exp, 25_200, "PE", +1, qty, 146.5, 14.5)
    fly_legs = [short_ce, short_pe, long_ce, long_pe]
    straddle_total = model.portfolio_margin([short_ce, short_pe], spot, as_of).total
    fly_as_given = model.order_margin([], fly_legs, spot, as_of, execution_order="as_given")
    fly_buy_first = model.order_margin([], fly_legs, spot, as_of, execution_order="buy_first")

    assert fly_as_given.upfront == pytest.approx(straddle_total)
    assert fly_buy_first.upfront == pytest.approx(fly_buy_first.total + (208.0 + 146.5) * qty)
    assert fly_buy_first.upfront < fly_as_given.upfront * 0.65


def _quote(
    ts: datetime,
    expiry: date,
    strike: int,
    opt_type: str,
    close: float,
    iv: float = 14.5,
    volume: int = 100,
) -> OptionQuote:
    return OptionQuote(
        symbol=f"NIFTY{expiry:%y%m%d}{strike}{opt_type}",
        expiry=expiry,
        strike=strike,
        option_type=opt_type,  # type: ignore[arg-type]
        timestamp=ts,
        close=close,
        volume=volume,
        iv=iv,
    )


def test_portfolio_historical_lot_sizes_and_capital_caps() -> None:
    # 1. Default lot_size=None follows historical schedule; fixed lot_size overrides
    p_hist = Portfolio(initial_capital=2_000_000.0, cost_model=NSECostModel.zero())
    p_fixed = Portfolio(
        initial_capital=2_000_000.0, lot_size=50, cost_model=NSECostModel.zero()
    )
    samples = [
        (date(2024, 1, 25), 50),
        (date(2024, 6, 27), 25),
        (date(2025, 6, 26), 75),
        (date(2026, 2, 26), 65),
    ]
    for exp, expected_lot in samples:
        ts = datetime.combine(exp - timedelta(days=5), datetime.min.time()).replace(hour=10)
        q = _quote(ts, exp, 25_000, "CE", 200.0)
        chain = ChainSnapshot.from_quotes(ts, 25_000.0, [q])
        pos_h = p_hist.open_position(OrderRequest("T", [sell(q)]), chain)
        pos_f = p_fixed.open_position(OrderRequest("T", [sell(q)]), chain)
        assert pos_h is not None and pos_h.legs[0].lot_size == expected_lot
        assert pos_f is not None and pos_f.legs[0].lot_size == 50

    # 2. Utilization cap & per-trade cap enforcement + max_lots_for_order
    exp = date(2026, 12, 29)
    ts = datetime(2026, 12, 5, 10, 0)
    q_ce = _quote(ts, exp, 25_700, "CE", 447.0)
    q_pe = _quote(ts, exp, 25_700, "PE", 321.1)
    q_ce_wing = _quote(ts, exp, 26_200, "CE", 208.0)
    q_pe_wing = _quote(ts, exp, 25_200, "PE", 146.5)
    chain = ChainSnapshot.from_quotes(ts, 25_700.0, [q_ce, q_pe, q_ce_wing, q_pe_wing])

    model = NSEMarginModel()
    straddle_1lot = model.portfolio_margin(
        [MarginLeg(exp, 25_700, "CE", -1, 65, 447.0, 14.5), MarginLeg(exp, 25_700, "PE", -1, 65, 321.1, 14.5)],
        spot=25_700.0,
        as_of=ts.date(),
    ).total

    # Capital 500k, max_capital_util=0.50 (250k cap) -> 1-lot straddle (~235k) fits, 2-lot (~470k) rejected
    p_cap = Portfolio(
        initial_capital=500_000.0,
        cost_model=NSECostModel.zero(),
        margin_manager=MarginManager(model, max_capital_util=0.50),
    )
    straddle_req = OrderRequest("Straddle", [sell(q_ce), sell(q_pe)])
    assert p_cap.max_lots_for_order(straddle_req.legs, chain) == 1
    assert p_cap.open_position(OrderRequest("Straddle", [sell(q_ce, 2), sell(q_pe, 2)]), chain) is None
    opened = p_cap.open_position(straddle_req, chain)
    assert opened is not None
    assert p_cap.used_margin == pytest.approx(straddle_1lot)
    assert opened.margin == pytest.approx(straddle_1lot)

    # Per-trade cap = 0.25 (250k on 1M) rejects 1-lot straddle (~235k fits; 2-lot rejected)
    # Tighter per-trade cap = 0.20 (200k on 1M) rejects 1-lot straddle but allows 1-lot iron fly (~104k + ~23k wing prem)
    p_per_trade = Portfolio(
        initial_capital=1_000_000.0,
        cost_model=NSECostModel.zero(),
        margin_manager=MarginManager(
            model, max_capital_util=0.80, max_capital_per_trade=0.20
        ),
    )
    assert p_per_trade.max_lots_for_order(straddle_req.legs, chain) == 0
    assert p_per_trade.open_position(straddle_req, chain) is None

    fly_req = OrderRequest("IronFly", [sell(q_ce), sell(q_pe), buy(q_ce_wing), buy(q_pe_wing)])
    assert p_per_trade.max_lots_for_order(fly_req.legs, chain) == 1
    fly_pos = p_per_trade.open_position(fly_req, chain)
    assert fly_pos is not None

    # 3. Cross-position hedging & risk-reducing add_legs when over max_capital_util
    # On p_cap (500k capital, max_capital_util=0.50 -> 250k budget, currently using ~235k):
    # A naked short call (~159k) would breach 250k, so max_lots == 0,
    # while buying protective wings reduces used_margin from ~235k down to ~104k and succeeds even if util > cap!
    assert p_cap.max_lots_for_order([sell(q_ce)], chain) == 0
    # Simulate mild drawdown pushing utilization above 50% cap
    p_cap.cash = 400_000.0
    assert p_cap.margin_utilization > 0.50
    assert p_cap.add_legs(opened, [buy(q_ce_wing), buy(q_pe_wing)], chain) is True
    assert p_cap.used_margin < straddle_1lot * 0.55


def test_engine_intraday_remargin_and_margin_call() -> None:
    exp = date(2026, 12, 29)
    t0 = datetime(2026, 12, 5, 9, 30)
    t1 = datetime(2026, 12, 5, 9, 35)   # entry fills here (used_margin ~230.8k, equity=250k)
    t2 = datetime(2026, 12, 5, 9, 40)   # <15 min -> remargin NOT due; equity > initial used_margin
    t3 = datetime(2026, 12, 5, 9, 50)   # >=15 min -> remargin updates ITM straddle margin (~270k > equity ~244.7k) -> MARGIN_CALL queued
    t4 = datetime(2026, 12, 5, 9, 55)   # forced exit executes here; new entries blocked on t3!

    def snap(ts: datetime, spot: float, ce_px: float, pe_px: float) -> ChainSnapshot:
        return ChainSnapshot.from_quotes(
            ts,
            spot,
            [_quote(ts, exp, 25_700, "CE", ce_px), _quote(ts, exp, 25_700, "PE", pe_px)],
        )

    data = [
        snap(t0, 25_700.0, 447.0, 321.1),
        snap(t1, 25_700.0, 447.0, 321.1),
        snap(t2, 26_100.0, 580.0, 220.0),
        snap(t3, 26_500.0, 750.0, 100.0),
        snap(t4, 26_550.0, 780.0, 90.0),
    ]

    class AlwaysEnterOnT0AndT3(Strategy):
        name = "TestStraddle"

        def on_tick(self, chain: ChainSnapshot, portfolio: Portfolio):
            if chain.timestamp in (t0, t3):
                ce = chain.quote_by_strike(exp, 25_700, "CE")
                pe = chain.quote_by_strike(exp, 25_700, "PE")
                assert ce and pe
                return [OrderRequest(self.name, [sell(ce), sell(pe)])]
            return []

    model = NSEMarginModel()
    # Initial capital 250k -> straddle takes ~235k margin; adverse move on t3 drops equity well below used_margin
    portfolio = Portfolio(
        initial_capital=250_000.0,
        cost_model=NSECostModel.zero(),
        margin_manager=MarginManager(model, max_capital_util=1.0),
    )
    BacktestEngine(
        data=data,
        strategy=AlwaysEnterOnT0AndT3(),
        portfolio=portfolio,
        risk_rules=RiskRules(),
        remargin_interval_minutes=15,
    ).run()

    assert len(portfolio.trades) == 1
    assert portfolio.trades[0].exit_reason == "MARGIN_CALL"
    assert portfolio.trades[0].exit_time == t4
    assert len(portfolio.open_positions) == 0
    assert len(portfolio.equity_curve["used_margin"]) == 5
    assert portfolio.equity_curve["used_margin"][1] > 200_000.0
    assert portfolio.equity_curve["used_margin"][-1] == 0.0
    assert portfolio.equity_curve["margin_utilization"][-1] == 0.0


def test_engine_expiry_day_elm_spike_triggers_margin_call() -> None:
    # Account enters on day before expiry right near 100% margin utilization.
    # Overnight into expiry day, even with flat spot/prices, +2% expiry-day ELM per short leg
    # pushes used_margin above equity -> session-rollover remargin triggers MARGIN_CALL!
    exp = date(2026, 12, 8)
    d_pre0 = datetime(2026, 12, 7, 15, 20)
    d_pre1 = datetime(2026, 12, 7, 15, 25)  # entry fills here
    d_exp0 = datetime(2026, 12, 8, 9, 15)   # expiry day open -> rollover remargin (+4% ELM total)
    d_exp1 = datetime(2026, 12, 8, 9, 20)   # MARGIN_CALL executes here

    def snap(ts: datetime) -> ChainSnapshot:
        return ChainSnapshot.from_quotes(
            ts,
            25_700.0,
            [_quote(ts, exp, 25_700, "CE", 90.0), _quote(ts, exp, 25_700, "PE", 63.0)],
        )

    model = NSEMarginModel()
    pre_margin = model.portfolio_margin(
        [
            MarginLeg(exp, 25_700, "CE", -1, 65, 90.0, 14.5),
            MarginLeg(exp, 25_700, "PE", -1, 65, 63.0, 14.5),
        ],
        spot=25_700.0,
        as_of=date(2026, 12, 7),
    ).total
    exp_margin = model.portfolio_margin(
        [
            MarginLeg(exp, 25_700, "CE", -1, 65, 90.0, 14.5),
            MarginLeg(exp, 25_700, "PE", -1, 65, 63.0, 14.5),
        ],
        spot=25_700.0,
        as_of=exp,
    ).total
    assert exp_margin > pre_margin

    # Capital sits between pre-expiry margin and expiry-day margin
    capital = pre_margin + 5_000.0
    assert capital < exp_margin

    class EnterOnce(Strategy):
        name = "OvernightStraddle"

        def on_tick(self, chain: ChainSnapshot, portfolio: Portfolio):
            if chain.timestamp == d_pre0:
                ce = chain.quote_by_strike(exp, 25_700, "CE")
                pe = chain.quote_by_strike(exp, 25_700, "PE")
                assert ce and pe
                return [OrderRequest(self.name, [sell(ce), sell(pe)])]
            return []

    portfolio = Portfolio(
        initial_capital=capital,
        cost_model=NSECostModel.zero(),
        margin_manager=MarginManager(model, max_capital_util=1.0),
    )
    BacktestEngine(
        data=[snap(d_pre0), snap(d_pre1), snap(d_exp0), snap(d_exp1)],
        strategy=EnterOnce(),
        portfolio=portfolio,
        risk_rules=RiskRules(expiry_exit_time="15:20"),
        remargin_interval_minutes=60,  # even with 60m interval, date rollover triggers remargin at 09:15
    ).run()

    assert len(portfolio.trades) == 1
    assert portfolio.trades[0].exit_reason == "MARGIN_CALL"
    assert portfolio.trades[0].exit_time == d_exp1


def test_margin_manager_validation_and_checks() -> None:
    with pytest.raises(ValueError):
        MarginManager(max_capital_util=0.0)
    with pytest.raises(ValueError):
        MarginManager(max_capital_util=1.2)
    with pytest.raises(ValueError):
        MarginManager(max_capital_per_trade=0.0)
    with pytest.raises(ValueError):
        MarginManager(execution_order="bad")  # type: ignore[arg-type]

    exp = date(2026, 12, 29)
    ts = datetime(2026, 12, 5, 10, 0)
    as_of = ts.date()
    spot = 25_700.0
    mgr = MarginManager(max_capital_util=0.60, max_capital_per_trade=0.40)

    ce_leg = Leg.from_request(sell(_quote(ts, exp, 25_700, "CE", 447.0)), 65)
    pe_leg = Leg.from_request(sell(_quote(ts, exp, 25_700, "PE", 321.1)), 65)
    wing_ce = Leg.from_request(buy(_quote(ts, exp, 26_200, "CE", 208.0)), 65)
    wing_pe = Leg.from_request(buy(_quote(ts, exp, 25_200, "PE", 146.5)), 65)

    # Empty or zero-equity checks reject safely
    assert mgr.check_order([], [ce_leg], spot, as_of, equity=0.0) is None
    assert mgr.check_order([], [], spot, as_of, equity=1_000_000.0) is None
    assert mgr.check_adjustment([], [], spot, as_of, equity=1_000_000.0) is None

    # Standalone straddle (~231k) fits 40% of 1M (400k), fails 40% of 500k (200k)
    assert mgr.check_order([], [ce_leg, pe_leg], spot, as_of, equity=500_000.0) is None
    res = mgr.check_order([], [ce_leg, pe_leg], spot, as_of, equity=1_000_000.0)
    assert res is not None
    bd, trade_m = res
    assert bd.total == pytest.approx(trade_m)

    mgr.commit(bd)
    assert mgr.used_margin == pytest.approx(trade_m)
    assert not mgr.is_margin_call(equity=1_000_000.0, has_open_positions=True)
    assert mgr.is_margin_call(equity=trade_m - 1.0, has_open_positions=True)
    assert not mgr.is_margin_call(equity=trade_m - 1.0, has_open_positions=False)

    # Risk-reducing hedge passes even when equity sits below current util cap
    adj_bd = mgr.check_adjustment(
        [ce_leg, pe_leg], [wing_ce, wing_pe], spot, as_of, equity=trade_m + 50_000.0
    )
    assert adj_bd is not None
    assert adj_bd.total < mgr.used_margin


def test_margin_model_and_manager_validation() -> None:
    model = NSEMarginModel()
    assert model.min_psr_pct == 0.093
    assert repr(model) == "NSEMarginModel()"

    custom_model = NSEMarginModel(min_psr_pct=0.12)
    assert custom_model.min_psr_pct == 0.12
    assert repr(custom_model) == "NSEMarginModel(min_psr_pct=0.12)"

    mgr = MarginManager()
    assert mgr.track_ewma_vol is True
    assert mgr.max_capital_util == 0.80
    assert repr(mgr) == "MarginManager()"

    mgr.update_volatility(date(2026, 12, 4), 25_000.0)
    mgr.update_volatility(date(2026, 12, 5), 25_200.0)
    assert mgr.vol_tracker is not None and mgr.vol_tracker.prev_close == 25_000.0

    mgr_no_vol = MarginManager(max_capital_util=0.6, track_ewma_vol=False)
    assert mgr_no_vol.max_capital_util == 0.6
    assert mgr_no_vol.vol_tracker is None

    with pytest.raises(ValueError):
        MarginManager(max_capital_util=0.0)


def test_vectorized_span_and_fast_max_lots() -> None:
    model = NSEMarginModel()
    as_of = date(2024, 1, 2)
    exp_near = date(2024, 1, 4)
    exp_far = date(2024, 1, 25)
    spot = 22_000.0

    # 1. Verify vectorized _worst_scenario_loss matches scalar Black-Scholes reference
    legs = [
        MarginLeg(exp_near, 22_000, "CE", -1, 50, price=120.0, iv=15.0),
        MarginLeg(exp_near, 22_000, "PE", -1, 50, price=110.0, iv=16.0),
        MarginLeg(exp_far, 22_300, "CE", +1, 50, price=90.0, iv=14.0),
    ]
    priced = model._price_legs(legs, spot, as_of)
    vec_worst = model._worst_scenario_loss(priced, spot, bucket_psr=0.093, vsr=0.04)

    from backtest_options.margin.model import _NSE_SCENARIOS_BASE, _bs_price_delta

    scalar_worst = float("-inf")
    for p_mult, v_dir, weight in (
        *_NSE_SCENARIOS_BASE,
        (model.extreme_mult, 0, model.extreme_weight),
        (-model.extreme_mult, 0, model.extreme_weight),
    ):
        s_shock = max(1e-6, spot * (1.0 + p_mult * 0.093))
        loss = 0.0
        for p in priced:
            v_shock = max(0.01, p.sigma + v_dir * 0.04)
            px_shock, _ = _bs_price_delta(
                s_shock, p.leg.strike, p.years_to_expiry, v_shock, p.leg.option_type == "CE", model.risk_free_rate
            )
            loss += weight * p.leg.side * p.leg.quantity * (p.price_now - px_shock)
        scalar_worst = max(scalar_worst, loss)

    assert vec_worst == pytest.approx(scalar_worst, rel=1e-9, abs=1e-9)

    # 2. Verify max_lots linear jump matches brute-force check_order (empty and non-empty existing)
    mgr = MarginManager(max_capital_util=0.80, max_capital_per_trade=0.50)
    ce_req = sell(
        OptionQuote("NIFTY2410422000CE", exp_near, 22_000, "CE", datetime(2024, 1, 2, 9, 30), 120.0, 100, iv=15.0),
    )
    pe_req = sell(
        OptionQuote("NIFTY2410422000PE", exp_near, 22_000, "PE", datetime(2024, 1, 2, 9, 30), 110.0, 100, iv=15.0),
    )
    build = lambda reqs: [Leg.from_request(r, 50) for r in reqs]
    friction = lambda ls: sum(20.0 + 0.002 * l.entry_price * l.quantity for l in ls)

    for existing in ([], build([ce_req])):
        k_fast = mgr.max_lots(
            existing, [ce_req, pe_req], spot, as_of, equity=2_500_000.0, build_legs=build, friction_for=friction, max_lots=50
        )
        k_brute = 0
        for k in range(1, 51):
            scaled_legs = build([r.with_lots_multiplied(k) for r in (ce_req, pe_req)])
            if mgr.check_order(existing, scaled_legs, spot, as_of, 2_500_000.0, entry_friction=friction(scaled_legs)) is None:
                break
            k_brute = k
        assert k_fast == k_brute and k_fast > 0


def test_remove_legs_and_atomic_roll_margin_checks() -> None:
    model = NSEMarginModel()
    exp = date(2026, 12, 29)
    ts = datetime(2026, 12, 5, 10, 0)
    q_ce = _quote(ts, exp, 25_700, "CE", 447.0)
    q_pe = _quote(ts, exp, 25_700, "PE", 321.1)
    q_ce_wing = _quote(ts, exp, 26_200, "CE", 208.0)
    q_pe_wing = _quote(ts, exp, 25_200, "PE", 146.5)
    q_ce_wing_2 = _quote(ts, exp, 26_300, "CE", 170.0)
    chain = ChainSnapshot.from_quotes(
        ts, 25_700.0, [q_ce, q_pe, q_ce_wing, q_pe_wing, q_ce_wing_2]
    )

    fly_legs = [sell(q_ce), sell(q_pe), buy(q_ce_wing), buy(q_pe_wing)]
    fly_pos_margin = model.portfolio_margin(
        [MarginLeg.from_leg(Leg.from_request(r, 65)) for r in fly_legs],
        chain.spot,
        chain.date,
    ).total
    straddle_margin = model.portfolio_margin(
        [MarginLeg.from_leg(Leg.from_request(r, 65)) for r in [sell(q_ce), sell(q_pe)]],
        chain.spot,
        chain.date,
    ).total
    half_wing_fly_margin = model.portfolio_margin(
        [MarginLeg.from_leg(Leg.from_request(r, 65)) for r in [sell(q_ce), sell(q_pe), buy(q_pe_wing)]],
        chain.spot,
        chain.date,
    ).total
    rolled_fly_margin = model.portfolio_margin(
        [
            MarginLeg.from_leg(Leg.from_request(r, 65))
            for r in [sell(q_ce), sell(q_pe), buy(q_pe_wing), buy(q_ce_wing_2)]
        ],
        chain.spot,
        chain.date,
    ).total

    # Capital cap sits between rolled iron fly and unhedged half-wing fly so dropping a wing
    # alone is rejected while an atomic wing roll fits within the cap.
    cap = 0.80
    capital = ((max(fly_pos_margin, rolled_fly_margin) + 30_000.0) / cap)
    assert rolled_fly_margin + 170.0 * 65 < capital * cap
    assert half_wing_fly_margin > capital * cap

    port = Portfolio(
        initial_capital=capital,
        cost_model=NSECostModel.zero(),
        margin_manager=MarginManager(model, max_capital_util=cap),
    )
    pos = port.open_position(OrderRequest("IronFly", fly_legs), chain)
    assert pos is not None
    ce_wing_leg = pos.legs[2]
    pe_short_leg = pos.legs[1]

    # 1. Dropping the call wing alone raises margin above cap and must fail cleanly
    cash_before = port.cash
    legs_before = list(pos.legs)
    assert port.remove_legs(pos, [ce_wing_leg], chain) is False
    assert pos.legs == legs_before
    assert port.cash == cash_before

    # 2. Atomic roll of the call wing succeeds in one step
    assert port.adjust_legs(pos, chain, add=[buy(q_ce_wing_2)], remove=[ce_wing_leg]) is True
    assert any(leg.strike == 26_300 for leg in pos.legs)
    assert all(leg.strike != 26_200 for leg in pos.legs)

    # 3. Risk-reducing remove_legs on a short leg is allowed even when util > max_capital_util
    port.cash = straddle_margin * 0.50
    assert port.margin_utilization > cap
    assert port.used_margin < port.equity
    assert port.remove_legs(pos, [pe_short_leg], chain) is True
    assert all(leg is not pe_short_leg for leg in pos.legs)
