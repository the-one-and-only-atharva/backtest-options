"""Tests for ChainSnapshot queries, delta selection, and implied forward."""

from datetime import date, datetime

import pytest

from backtest_options.costs import NSECostModel
from backtest_options.models import (
    ChainSnapshot,
    Leg,
    OptionQuote,
    OrderRequest,
    Position,
    is_monthly_symbol,
    sell,
)
from backtest_options.portfolio import Portfolio
from backtest_options.strategies import ShortStraddle, ShortStrangle

from .helpers import EXPIRY, INITIAL_CAPITAL, LOT_SIZE, make_chain


def test_by_delta_and_greeks() -> None:
    ts = datetime(2024, 1, 2, 9, 30)
    chain = make_chain(
        ts,
        22000.0,
        [
            (22200, "CE", 40.0, 100, 0.18, 0.002, -12.0, 8.0),
            (22300, "CE", 0.01, 100, 0.16, 0.001, -5.0, 4.0),  # filtered by min_price
            (22400, "CE", 10.0, 100, float("nan"), 0.0, 0.0, 0.0),  # filtered by isfinite
            (21800, "PE", 35.0, 100, -0.15, 0.002, -10.0, 7.0),
        ],
    )

    ce = chain.quote_by_delta(EXPIRY, "CE", target_delta=0.16)
    pe = chain.quote_by_delta(EXPIRY, "PE", target_delta=-0.16)
    assert ce is not None and ce.strike == 22200
    assert pe is not None and pe.strike == 21800
    assert chain.quote_by_delta(EXPIRY, "CE", target_delta=0.16, min_volume=500) is None

    portfolio = Portfolio(
        initial_capital=INITIAL_CAPITAL,
        lot_size=LOT_SIZE,
        cost_model=NSECostModel.zero(),
        margin_manager=None,
    )
    orders = ShortStrangle(call_delta=0.16, put_delta=-0.16).on_tick(chain, portfolio)
    assert len(orders) == 1
    portfolio.open_position(orders[0], chain)

    g = portfolio.total_greeks
    assert g.delta == pytest.approx(-50 * 0.18 + -50 * -0.15)
    assert g.theta == pytest.approx(-50 * -12.0 + -50 * -10.0)
    assert g.vega == pytest.approx(-50 * 8.0 + -50 * 7.0)


def test_by_delta_tol() -> None:
    chain = make_chain(
        datetime(2024, 1, 2, 9, 30),
        22000.0,
        [
            (22200, "CE", 40.0, 100, 0.25, 0.002, -12.0, 8.0),
            (21800, "PE", 35.0, 100, -0.25, 0.002, -10.0, 7.0),
        ],
    )

    assert chain.quote_by_delta(EXPIRY, "CE", target_delta=0.16, delta_tol=0.10) is not None
    assert chain.quote_by_delta(EXPIRY, "CE", target_delta=0.16, delta_tol=0.05) is None
    assert chain.quote_by_delta(EXPIRY, "PE", target_delta=-0.16, delta_tol=0.10) is not None
    assert chain.quote_by_delta(EXPIRY, "PE", target_delta=0.25) is not None  # unsigned PE delta
    assert chain.quote_by_delta(EXPIRY, "PE", target_delta=-0.16, delta_tol=0.05) is None


def test_quote_by_offset() -> None:
    chain = make_chain(
        datetime(2024, 1, 2, 9, 30),
        22000.0,
        [
            (22000, "CE", 120.0, 20, 0.50, 0.002, -10.0, 8.0),
            (22200, "CE", 40.0, 20, 0.25, 0.002, -8.0, 6.0),
        ],
    )

    q_atm = chain.quote_by_offset(EXPIRY, "CE", min_volume=10)
    assert q_atm is not None and q_atm.strike == 22000
    assert chain.quote_by_offset(EXPIRY, "CE", min_volume=50) is None

    q_anchored = chain.quote_by_offset(EXPIRY, "CE", 200, anchor_strike=22000, min_volume=10)
    assert q_anchored is not None and q_anchored.strike == 22200
    assert chain.quote_by_offset(EXPIRY, "CE", 200, anchor_strike=22000, min_volume=50) is None


def test_implied_forward_and_forward_atm() -> None:
    exp = date(2024, 7, 25)
    ts = datetime(2024, 6, 25, 10, 0)  # 30 DTE relative to 2024-07-25

    def build_snapshot(spot: float, rows: list[tuple[int, str, float, int]]) -> ChainSnapshot:
        quotes = [
            OptionQuote(f"NIFTY{k}{t}", exp, k, t, ts, px, volume=vol)
            for k, t, px, vol in rows
        ]
        return ChainSnapshot.from_quotes(ts, spot, quotes)

    # Spot = 25000, Forward ≈ 25150 (30d carry) -> at K=25150, C == P == 300; bogus 25200 has vol=0
    chain = build_snapshot(
        25000.0,
        [
            (25000, "CE", 390.0, 500),
            (25000, "PE", 240.8, 400),
            (25100, "CE", 330.0, 500),
            (25100, "PE", 280.27, 500),
            (25150, "CE", 300.0, 900),
            (25150, "PE", 300.0, 800),
            (25200, "CE", 999.0, 0),
            (25200, "PE", 999.0, 0),
        ],
    )
    fwd = chain.implied_forward(exp)
    assert fwd == pytest.approx(25150.0, abs=1.0)
    assert chain.atm_strike(exp) == 25150
    assert chain.atm_strike(exp, use_forward=False) == 25000
    assert chain.reference_price(exp) == fwd
    assert chain.reference_price(exp, use_forward=False) == 25000.0

    # Hard min_volume=1 ignores untraded pairs; min_volume=0 recovers forward
    zero_vol_chain = build_snapshot(
        25000.0,
        [
            (25150, "CE", 300.0, 0),
            (25150, "PE", 300.0, 0),
            (25000, "CE", 390.0, 0),
        ],
    )
    assert zero_vol_chain.implied_forward(exp) is None
    assert zero_vol_chain.atm_strike(exp) == 25000
    assert zero_vol_chain.reference_price(exp) == 25000.0
    assert zero_vol_chain.implied_forward(exp, min_volume=0) == 25150.0

    # CE-only chain falls back to spot
    ce_only = build_snapshot(25000.0, [(25000, "CE", 390.0, 500), (25150, "CE", 300.0, 500)])
    assert ce_only.implied_forward(exp) is None
    assert ce_only.atm_strike(exp) == 25000
    assert ce_only.reference_price(exp) == 25000.0

    # ±10% near-spot band ignores corrupted far-OTM pairs that have |C - P| == 0
    band_chain = build_snapshot(
        25000.0,
        [
            (25000, "CE", 390.0, 500),
            (25000, "PE", 240.8, 400),
            (25100, "CE", 330.0, 500),
            (25100, "PE", 280.27, 500),
            (25150, "CE", 300.0, 900),
            (25150, "PE", 300.0, 800),
            (28500, "CE", 1.0, 100),
            (28500, "PE", 1.0, 100),
            (29000, "CE", 1.0, 100),
            (29000, "PE", 1.0, 100),
        ],
    )
    assert band_chain.implied_forward(exp) == pytest.approx(25150.0, abs=1.0)

    # When all paired strikes lie outside ±10%, fall back to using them rather than returning None
    far_only = build_snapshot(25000.0, [(28500, "CE", 100.0, 100), (28500, "PE", 100.0, 100)])
    assert far_only.implied_forward(exp) == 28500.0

    with pytest.raises(ValueError):
        chain.implied_forward(exp, min_volume=-1)

    # ShortStraddle defaults to forward-ATM and supports use_forward=False
    p_fwd = Portfolio(
        initial_capital=INITIAL_CAPITAL,
        lot_size=LOT_SIZE,
        cost_model=NSECostModel.zero(),
        margin_manager=None,
    )
    orders_fwd = ShortStraddle(target_dte=30, min_dte=0, max_dte=45).on_tick(chain, p_fwd)
    assert len(orders_fwd) == 1
    assert all(leg.quote.strike == 25150 for leg in orders_fwd[0].legs)

    p_spot = Portfolio(
        initial_capital=INITIAL_CAPITAL,
        lot_size=LOT_SIZE,
        cost_model=NSECostModel.zero(),
        margin_manager=None,
    )
    orders_spot = ShortStraddle(
        use_forward=False, target_dte=30, min_dte=0, max_dte=45
    ).on_tick(chain, p_spot)
    assert len(orders_spot) == 1
    assert all(leg.quote.strike == 25000 for leg in orders_spot[0].legs)


def test_expiry_cycle_filtering() -> None:
    assert is_monthly_symbol("NSE:NIFTY25DEC24950CE")
    assert is_monthly_symbol("NIFTY24OCT22250PE")
    assert is_monthly_symbol("NIFTY18OCT10000CE")
    assert not is_monthly_symbol("NSE:NIFTY2510223150CE")
    assert not is_monthly_symbol("NSE:NIFTY25O0724100CE")
    assert not is_monthly_symbol("NSE:NIFTY25N0424600CE")
    assert not is_monthly_symbol("NSE:NIFTY25D0225050CE")
    assert not is_monthly_symbol("NIFTY1921410000CE")
    assert not is_monthly_symbol("")

    ts = datetime(2024, 1, 15, 9, 30)
    weekly_exp = date(2024, 1, 18)
    monthly_exp = date(2024, 1, 25)
    weekly_q = OptionQuote(
        "NSE:NIFTY2411822000CE", weekly_exp, 22000, "CE", ts, 100.0, volume=100
    )
    monthly_q = OptionQuote(
        "NSE:NIFTY24JAN22000CE", monthly_exp, 22000, "CE", ts, 180.0, volume=100
    )
    assert not weekly_q.is_monthly
    assert monthly_q.is_monthly

    chain = ChainSnapshot.from_quotes(ts, 22000.0, [weekly_q, monthly_q])
    assert not chain.is_monthly_expiry(weekly_exp)
    assert chain.is_monthly_expiry(monthly_exp)
    assert not chain.is_monthly_expiry(date(2024, 2, 1))

    assert chain.expiries() == [weekly_exp, monthly_exp]
    assert chain.expiries("ANY") == [weekly_exp, monthly_exp]
    assert chain.expiries("monthly") == [monthly_exp]
    assert chain.expiries("WEEKLY") == [weekly_exp]

    assert chain.nearest_expiry(target_dte=5, cycle="WEEKLY") == weekly_exp
    assert chain.nearest_expiry(target_dte=5, cycle="MONTHLY") == monthly_exp
    assert chain.nearest_expiry(target_dte=5, max_dte=5, cycle="MONTHLY") is None

    with pytest.raises(ValueError):
        chain.expiries("QUARTERLY")  # type: ignore[arg-type]


def test_order_request_and_position_metadata_and_peak_pnl_pct() -> None:
    ts0 = datetime(2024, 1, 2, 9, 30)
    q0 = OptionQuote("NIFTY2410422000CE", EXPIRY, 22000, "CE", ts0, 100.0, volume=100)
    req1 = OrderRequest("Test", [sell(q0)])
    req2 = OrderRequest("Test", [sell(q0)], metadata={"regime": "low_vol"})
    assert isinstance(req1.legs, tuple)
    assert req1.metadata == {}
    assert req2.metadata == {"regime": "low_vol"}
    with pytest.raises(TypeError):
        req1.metadata["x"] = 1  # type: ignore[index]
    assert req2.metadata == {"regime": "low_vol"}

    leg = Leg.from_request(sell(q0), lot_size=LOT_SIZE)
    pos = Position(
        pos_id=1,
        strategy_name="Test",
        entry_time=ts0,
        entry_spot=22000.0,
        legs=[leg],
        metadata={"tag": "a"},
    )
    assert pos.peak_pnl_pct == 0.0
    assert pos.metadata == {"tag": "a"}

    # Fresh quote with profit (100 -> 60 => +40%): peak_pnl_pct rises to 40.0
    c1 = make_chain(
        datetime(2024, 1, 2, 10, 0),
        22000.0,
        [(22000, "CE", 60.0, 50, 0.4, 0.0, 0.0, 0.0)],
    )
    pos.mark_to_market(c1, min_volume=1)
    assert not pos.has_stale_legs
    assert pos.pnl_pct == pytest.approx(40.0)
    assert pos.peak_pnl_pct == pytest.approx(40.0)

    # Zero-volume tick makes leg stale; peak_pnl_pct must NOT update even if price jumped favorably
    c_stale = make_chain(
        datetime(2024, 1, 2, 10, 5),
        22000.0,
        [(22000, "CE", 10.0, 0, 0.1, 0.0, 0.0, 0.0)],
    )
    pos.mark_to_market(c_stale, min_volume=1)
    assert pos.has_stale_legs
    assert pos.peak_pnl_pct == pytest.approx(40.0)

    # Fresh quote with pullback (60 -> 80 => +20%): peak_pnl_pct stays at high-water 40.0
    c2 = make_chain(
        datetime(2024, 1, 2, 10, 10),
        22000.0,
        [(22000, "CE", 80.0, 50, 0.45, 0.0, 0.0, 0.0)],
    )
    pos.mark_to_market(c2, min_volume=1)
    assert not pos.has_stale_legs
    assert pos.pnl_pct == pytest.approx(20.0)
    assert pos.peak_pnl_pct == pytest.approx(40.0)
