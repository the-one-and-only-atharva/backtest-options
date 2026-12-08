"""Tests for built-in strategies, composition, SignalSeries hooks, and sizing."""

from datetime import date, datetime

import pandas as pd
import pytest

from backtest_options.costs import NSECostModel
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
from backtest_options.signals import SignalSeries
from backtest_options.strategies import (
    BaseStrategy,
    BearCallSpread,
    BearPutSpread,
    BrokenWingButterfly,
    BullCallSpread,
    BullPutSpread,
    CalendarSpread,
    CallBackspread,
    CallCondor,
    CallCreditSpread,
    CallDebitSpread,
    CallRatioSpread,
    CompositeStrategy,
    DiagonalSpread,
    DoubleCalendar,
    IronButterfly,
    IronCondor,
    JadeLizard,
    LongCall,
    LongCallButterfly,
    LongPut,
    LongPutButterfly,
    LongStraddle,
    LongStrangle,
    PutBackspread,
    PutCondor,
    PutCreditSpread,
    PutDebitSpread,
    PutRatioSpread,
    PutVertical,
    ReverseIronButterfly,
    ReverseIronCondor,
    ReverseJadeLizard,
    RiskReversal,
    ShortCall,
    ShortCallButterfly,
    ShortPut,
    ShortPutButterfly,
    ShortStraddle,
    ShortStrangle,
    Strategy,
    StrategyBook,
    SyntheticLong,
    SyntheticShort,
)

from .helpers import EXPIRY, INITIAL_CAPITAL, LOT_SIZE, make_chain, make_tick, run


def _rich_single_expiry_chain(
    ts: datetime | None = None,
    *,
    spot: float = 22000.0,
    expiry: date = EXPIRY,
    volume: int = 100,
) -> ChainSnapshot:
    """Build a 100-pt grid chain from 21500 to 22500 with sample deltas and prices."""

    ts = ts or datetime(2024, 1, 2, 9, 30)
    rows: list[tuple[int, str, float, int, float, float, float, float]] = []
    call_specs = {
        21500: (560.0, 0.90),
        21600: (470.0, 0.85),
        21700: (380.0, 0.78),
        21800: (300.0, 0.68),
        21900: (225.0, 0.59),
        22000: (150.0, 0.50),
        22100: (95.0, 0.37),
        22200: (55.0, 0.25),
        22300: (30.0, 0.16),
        22400: (16.0, 0.10),
        22500: (8.0, 0.05),
    }
    put_specs = {
        21500: (7.0, -0.05),
        21600: (15.0, -0.10),
        21700: (28.0, -0.16),
        21800: (52.0, -0.25),
        21900: (90.0, -0.37),
        22000: (145.0, -0.50),
        22100: (220.0, -0.59),
        22200: (295.0, -0.68),
        22300: (375.0, -0.78),
        22400: (465.0, -0.85),
        22500: (555.0, -0.90),
    }
    for strike, (px, delta) in call_specs.items():
        rows.append((strike, "CE", px, volume, delta, 0.002, -10.0, 6.0))
    for strike, (px, delta) in put_specs.items():
        rows.append((strike, "PE", px, volume, delta, 0.002, -10.0, 6.0))
    return make_chain(ts, spot, rows, expiry=expiry)


def _multi_expiry_chain(ts: datetime | None = None) -> tuple[ChainSnapshot, date, date]:
    """Build a chain with both a weekly near expiry (7 DTE) and monthly far expiry (30 DTE)."""

    ts = ts or datetime(2024, 1, 2, 9, 30)
    near_exp = date(2024, 1, 9)
    far_exp = date(2024, 2, 1)
    quotes: list[OptionQuote] = []

    strikes_deltas = [
        (21800, 35.0, 0.68, 50.0, -0.25),
        (21900, 220.0, 0.59, 85.0, -0.37),
        (22000, 140.0, 0.50, 135.0, -0.50),
        (22100, 85.0, 0.37, 210.0, -0.59),
        (22200, 48.0, 0.25, 290.0, -0.68),
    ]
    for exp, prefix, mult in ((near_exp, "NIFTY24109", 1.0), (far_exp, "NIFTY24FEB", 1.8)):
        for strike, c_px, c_delta, p_px, p_delta in strikes_deltas:
            quotes.append(
                OptionQuote(
                    f"NSE:{prefix}{strike}CE",
                    exp,
                    strike,
                    "CE",
                    ts,
                    c_px * mult,
                    volume=100,
                    delta=c_delta,
                )
            )
            quotes.append(
                OptionQuote(
                    f"NSE:{prefix}{strike}PE",
                    exp,
                    strike,
                    "PE",
                    ts,
                    p_px * mult,
                    volume=100,
                    delta=p_delta,
                )
            )
    return ChainSnapshot.from_quotes(ts, 22000.0, quotes), near_exp, far_exp


def _zero_portfolio() -> Portfolio:
    return Portfolio(
        initial_capital=INITIAL_CAPITAL,
        lot_size=LOT_SIZE,
        cost_model=NSECostModel.zero(),
        margin_manager=None,
    )


def _legs_key(order: OrderRequest) -> list[tuple[int, str, int, int]]:
    return [(leg.side, leg.quote.option_type, leg.quote.strike, leg.lots) for leg in order.legs]


def test_short_strangle() -> None:
    data = [
        make_chain(
            datetime(2024, 1, 2, 9, 25),
            22000.0,
            [
                (22200, "CE", 40.0, 100, 0.17, 0.002, -12.0, 8.0),
                (21800, "PE", 35.0, 100, -0.15, 0.002, -10.0, 7.0),
            ],
        ),
        make_chain(
            datetime(2024, 1, 2, 9, 30),
            22000.0,
            [
                (22200, "CE", 40.0, 100, 0.17, 0.002, -12.0, 8.0),
                (21800, "PE", 35.0, 100, -0.15, 0.002, -10.0, 7.0),
            ],
        ),
        make_chain(
            datetime(2024, 1, 3, 9, 30),
            22000.0,
            [
                (22200, "CE", 20.0, 100, 0.10, 0.001, -8.0, 5.0),
                (21800, "PE", 15.0, 100, -0.08, 0.001, -6.0, 4.0),
            ],
        ),
    ]
    portfolio = run(
        data,
        RiskRules(expiry_exit_time=None),
        strategy=ShortStrangle(call_delta=0.16, put_delta=-0.16, target_dte=7),
    )

    assert len(portfolio.trades) == 1
    assert portfolio.trades[0].legs_summary == "-1x22200CE -1x21800PE"
    assert portfolio.trades[0].gross_pnl == 2000.0
    assert portfolio.equity_curve["delta"][1] == pytest.approx(-1.0)
    assert portfolio.equity_curve["theta"][1] == pytest.approx(1100.0)


def test_put_vertical_delta_and_wing_width() -> None:
    data = [
        make_chain(
            datetime(2024, 1, 2, 9, 25),
            22000.0,
            [
                (21900, "PE", 60.0, 100, -0.26, 0.002, -12.0, 8.0),
                (21700, "PE", 25.0, 100, -0.11, 0.001, -7.0, 5.0),
                (21600, "PE", 15.0, 100, -0.06, 0.001, -5.0, 3.0),
            ],
        ),
        make_chain(
            datetime(2024, 1, 2, 9, 30),
            22000.0,
            [
                (21900, "PE", 60.0, 100, -0.26, 0.002, -12.0, 8.0),
                (21700, "PE", 25.0, 100, -0.11, 0.001, -7.0, 5.0),
                (21600, "PE", 15.0, 100, -0.06, 0.001, -5.0, 3.0),
            ],
        ),
        make_chain(
            datetime(2024, 1, 3, 9, 30),
            22050.0,
            [
                (21900, "PE", 30.0, 100, -0.18, 0.002, -9.0, 6.0),
                (21700, "PE", 10.0, 100, -0.06, 0.001, -4.0, 3.0),
                (21600, "PE", 5.0, 100, -0.03, 0.001, -2.0, 2.0),
            ],
        ),
    ]

    p_delta = run(
        data,
        RiskRules(expiry_exit_time=None),
        strategy=PutVertical(short_delta=-0.25, long_delta=-0.10, target_dte=7),
    )
    assert len(p_delta.trades) == 1
    assert p_delta.trades[0].legs_summary == "-1x21900PE +1x21700PE"
    assert p_delta.trades[0].gross_pnl == 750.0

    p_wing = run(
        data,
        RiskRules(expiry_exit_time=None),
        strategy=PutVertical(short_delta=-0.25, wing_width=300, target_dte=7),
    )
    assert len(p_wing.trades) == 1
    assert p_wing.trades[0].legs_summary == "-1x21900PE +1x21600PE"
    assert p_wing.trades[0].gross_pnl == 1000.0


def test_min_credit_and_debit_strategy() -> None:
    class _DebitCall(BaseStrategy):
        name = "DebitCall"

        def select_legs(self, chain: ChainSnapshot, expiry: date):
            call = chain.quote_by_strike(expiry=expiry, strike=22000, option_type="CE")
            return [buy(call)] if call is not None else ()

    chain = make_tick(datetime(2024, 1, 2, 9, 30), 22000.0, 100.0, 80.0)
    portfolio = _zero_portfolio()

    assert len(ShortStraddle(min_credit=200.0).on_tick(chain, portfolio)) == 0
    assert len(ShortStraddle(min_credit=150.0).on_tick(chain, portfolio)) == 1
    assert len(_DebitCall(min_credit=None).on_tick(chain, portfolio)) == 1
    assert len(_DebitCall(min_credit=0.0).on_tick(chain, portfolio)) == 0
    assert len(_DebitCall(max_debit=90.0).on_tick(chain, portfolio)) == 0
    assert len(_DebitCall(max_debit=100.0).on_tick(chain, portfolio)) == 1


def test_dynamic_adjust_position() -> None:
    t0 = datetime(2024, 1, 2, 9, 25)
    t1 = datetime(2024, 1, 2, 9, 30)
    t2 = datetime(2024, 1, 2, 10, 0)
    t3 = datetime(2024, 1, 2, 11, 0)

    class _StraddleToButterfly(Strategy):
        name = "StraddleToButterfly"

        def on_tick(self, chain: ChainSnapshot, portfolio: Portfolio):
            if portfolio.open_positions or portfolio.trades:
                return ()
            ce = chain.quote_by_strike(EXPIRY, 22000, "CE")
            pe = chain.quote_by_strike(EXPIRY, 22000, "PE")
            return [OrderRequest(self.name, [sell(ce), sell(pe)])] if ce and pe else ()

        def adjust_position(self, position, chain: ChainSnapshot, portfolio: Portfolio):
            if len(position.legs) == 2:
                lc = chain.quote_by_strike(EXPIRY, 22300, "CE")
                lp = chain.quote_by_strike(EXPIRY, 21700, "PE")
                return [buy(lc), buy(lp)] if lc and lp else ()
            return ()

    data = [
        make_chain(
            t0,
            22000.0,
            [
                (22000, "CE", 150.0, 100, 0.50, 0.0, 0.0, 0.0),
                (22000, "PE", 140.0, 100, -0.50, 0.0, 0.0, 0.0),
                (22300, "CE", 35.0, 100, 0.15, 0.0, 0.0, 0.0),
                (21700, "PE", 30.0, 100, -0.15, 0.0, 0.0, 0.0),
            ],
        ),
        make_chain(
            t1,
            22000.0,
            [
                (22000, "CE", 150.0, 100, 0.50, 0.0, 0.0, 0.0),
                (22000, "PE", 140.0, 100, -0.50, 0.0, 0.0, 0.0),
                (22300, "CE", 35.0, 100, 0.15, 0.0, 0.0, 0.0),
                (21700, "PE", 30.0, 100, -0.15, 0.0, 0.0, 0.0),
            ],
        ),
        make_chain(
            t2,
            22050.0,
            [
                (22000, "CE", 170.0, 100, 0.55, 0.0, 0.0, 0.0),
                (22000, "PE", 110.0, 100, -0.45, 0.0, 0.0, 0.0),
                (22300, "CE", 40.0, 100, 0.18, 0.0, 0.0, 0.0),
                (21700, "PE", 20.0, 100, -0.10, 0.0, 0.0, 0.0),
            ],
        ),
        make_chain(
            t3,
            22000.0,
            [
                (22000, "CE", 120.0, 100, 0.45, 0.0, 0.0, 0.0),
                (22000, "PE", 110.0, 100, -0.45, 0.0, 0.0, 0.0),
                (22300, "CE", 30.0, 100, 0.12, 0.0, 0.0, 0.0),
                (21700, "PE", 15.0, 100, -0.08, 0.0, 0.0, 0.0),
            ],
        ),
    ]
    portfolio = run(data, RiskRules(expiry_exit_time=None), strategy=_StraddleToButterfly())

    assert len(portfolio.trades) == 1
    trade = portfolio.trades[0]
    assert "+1x22300CE" in trade.legs_summary
    assert "+1x21700PE" in trade.legs_summary
    assert trade.gross_pnl == 2250.0
    assert portfolio.cash - INITIAL_CAPITAL == trade.net_pnl


def test_base_strategy_expiry_cycle_filtering() -> None:
    ts = datetime(2024, 1, 15, 9, 30)
    weekly_exp = date(2024, 1, 18)
    monthly_exp = date(2024, 1, 25)
    chain = ChainSnapshot.from_quotes(
        ts,
        22000.0,
        [
            OptionQuote("NSE:NIFTY2411822000CE", weekly_exp, 22000, "CE", ts, 100.0, volume=100),
            OptionQuote("NSE:NIFTY2411822000PE", weekly_exp, 22000, "PE", ts, 95.0, volume=100),
            OptionQuote("NSE:NIFTY24JAN22000CE", monthly_exp, 22000, "CE", ts, 180.0, volume=100),
            OptionQuote("NSE:NIFTY24JAN22000PE", monthly_exp, 22000, "PE", ts, 170.0, volume=100),
        ],
    )
    portfolio = _zero_portfolio()

    weekly_orders = ShortStraddle(
        target_dte=5, min_dte=0, max_dte=30, expiry_cycle="WEEKLY"
    ).on_tick(chain, portfolio)
    assert len(weekly_orders) == 1
    assert all(leg.quote.expiry == weekly_exp for leg in weekly_orders[0].legs)

    monthly_orders = ShortStraddle(
        target_dte=5, min_dte=0, max_dte=30, expiry_cycle="MONTHLY"
    ).on_tick(chain, portfolio)
    assert len(monthly_orders) == 1
    assert all(leg.quote.expiry == monthly_exp for leg in monthly_orders[0].legs)

    with pytest.raises(ValueError):
        ShortStraddle(expiry_cycle="QUARTERLY")  # type: ignore[arg-type]


def test_single_leg_primitives() -> None:
    chain = _rich_single_expiry_chain()
    p = _zero_portfolio()

    lc = LongCall(delta=0.25, lots=2).on_tick(chain, p)
    sc = ShortCall(strike_offset=200, leg_lots=3).on_tick(chain, p)
    lp = LongPut(delta=-0.25).on_tick(chain, p)
    sp = ShortPut(strike_offset=-200).on_tick(chain, p)

    assert _legs_key(lc[0]) == [(+1, "CE", 22200, 2)]
    assert _legs_key(sc[0]) == [(-1, "CE", 22200, 3)]
    assert _legs_key(lp[0]) == [(+1, "PE", 21800, 1)]
    assert _legs_key(sp[0]) == [(-1, "PE", 21800, 1)]


def test_vertical_spreads_and_aliases() -> None:
    chain = _rich_single_expiry_chain()
    p = _zero_portfolio()

    assert CallDebitSpread is BullCallSpread
    assert CallCreditSpread is BearCallSpread
    assert PutCreditSpread is BullPutSpread
    assert PutVertical is BullPutSpread
    assert PutDebitSpread is BearPutSpread

    bcs = BullCallSpread(long_delta=0.50, short_delta=0.25).on_tick(chain, p)
    assert _legs_key(bcs[0]) == [(+1, "CE", 22000, 1), (-1, "CE", 22200, 1)]
    # Debit = 150 - 55 = 95 -> max_debit=90 blocks, max_debit=100 allows
    assert len(CallDebitSpread(max_debit=90.0).on_tick(chain, p)) == 0
    assert len(CallDebitSpread(max_debit=100.0).on_tick(chain, p)) == 1

    bear_cs = BearCallSpread(short_delta=0.25, wing_width=200).on_tick(chain, p)
    assert _legs_key(bear_cs[0]) == [(-1, "CE", 22200, 1), (+1, "CE", 22400, 1)]

    bull_ps = BullPutSpread(short_delta=-0.25, long_delta=-0.10).on_tick(chain, p)
    assert _legs_key(bull_ps[0]) == [(-1, "PE", 21800, 1), (+1, "PE", 21600, 1)]

    bear_ps = BearPutSpread(long_delta=-0.50, wing_width=200).on_tick(chain, p)
    assert _legs_key(bear_ps[0]) == [(+1, "PE", 22000, 1), (-1, "PE", 21800, 1)]


def test_synthetics_and_risk_reversal() -> None:
    chain = _rich_single_expiry_chain()
    p = _zero_portfolio()

    syn_long = SyntheticLong().on_tick(chain, p)
    syn_short = SyntheticShort(strike_offset=100).on_tick(chain, p)
    rr_bull = RiskReversal(direction="bullish", call_delta=0.25, put_delta=-0.25).on_tick(chain, p)
    rr_bear = RiskReversal(direction="bearish", call_delta=0.25, put_delta=-0.25).on_tick(chain, p)

    assert _legs_key(syn_long[0]) == [(+1, "CE", 22000, 1), (-1, "PE", 22000, 1)]
    assert _legs_key(syn_short[0]) == [(-1, "CE", 22100, 1), (+1, "PE", 22100, 1)]
    assert _legs_key(rr_bull[0]) == [(+1, "CE", 22200, 1), (-1, "PE", 21800, 1)]
    assert _legs_key(rr_bear[0]) == [(-1, "CE", 22200, 1), (+1, "PE", 21800, 1)]


def test_volatility_strategies() -> None:
    chain = _rich_single_expiry_chain()
    p = _zero_portfolio()

    assert _legs_key(LongStraddle().on_tick(chain, p)[0]) == [
        (+1, "CE", 22000, 1),
        (+1, "PE", 22000, 1),
    ]
    assert _legs_key(LongStrangle(call_delta=0.16, put_delta=-0.16).on_tick(chain, p)[0]) == [
        (+1, "CE", 22300, 1),
        (+1, "PE", 21700, 1),
    ]

    ic = IronCondor(put_delta=-0.16, call_delta=0.16, wing_width=200).on_tick(chain, p)
    assert _legs_key(ic[0]) == [
        (-1, "PE", 21700, 1),
        (+1, "PE", 21500, 1),
        (-1, "CE", 22300, 1),
        (+1, "CE", 22500, 1),
    ]

    ric = ReverseIronCondor(
        put_delta=-0.25, call_delta=0.25, put_wing_delta=-0.10, call_wing_delta=0.10
    ).on_tick(chain, p)
    assert _legs_key(ric[0]) == [
        (+1, "PE", 21800, 1),
        (-1, "PE", 21600, 1),
        (+1, "CE", 22200, 1),
        (-1, "CE", 22400, 1),
    ]

    ib_width = IronButterfly(wing_width=300).on_tick(chain, p)
    assert _legs_key(ib_width[0]) == [
        (-1, "CE", 22000, 1),
        (-1, "PE", 22000, 1),
        (+1, "CE", 22300, 1),
        (+1, "PE", 21700, 1),
    ]
    ib_delta = IronButterfly(wing_delta=0.10).on_tick(chain, p)
    assert _legs_key(ib_delta[0]) == [
        (-1, "CE", 22000, 1),
        (-1, "PE", 22000, 1),
        (+1, "CE", 22400, 1),
        (+1, "PE", 21600, 1),
    ]

    rib = ReverseIronButterfly(wing_width=200).on_tick(chain, p)
    assert _legs_key(rib[0]) == [
        (+1, "CE", 22000, 1),
        (+1, "PE", 22000, 1),
        (-1, "CE", 22200, 1),
        (-1, "PE", 21800, 1),
    ]

    jl = JadeLizard(put_delta=-0.25, call_delta=0.25, call_wing_delta=0.10).on_tick(chain, p)
    rjl = ReverseJadeLizard(call_delta=0.25, put_delta=-0.25, put_wing_delta=-0.10).on_tick(
        chain, p
    )
    assert _legs_key(jl[0]) == [
        (-1, "PE", 21800, 1),
        (-1, "CE", 22200, 1),
        (+1, "CE", 22400, 1),
    ]
    assert _legs_key(rjl[0]) == [
        (+1, "CE", 22200, 1) if False else (-1, "CE", 22200, 1),
        (-1, "PE", 21800, 1),
        (+1, "PE", 21600, 1),
    ]


def test_butterflies_condors_and_ratios() -> None:
    chain = _rich_single_expiry_chain()
    p = _zero_portfolio()

    assert _legs_key(LongCallButterfly(wing_width=200).on_tick(chain, p)[0]) == [
        (+1, "CE", 21800, 1),
        (-1, "CE", 22000, 2),
        (+1, "CE", 22200, 1),
    ]
    assert _legs_key(
        ShortCallButterfly(lower_width=100, upper_width=300).on_tick(chain, p)[0]
    ) == [
        (-1, "CE", 21900, 1),
        (+1, "CE", 22000, 2),
        (-1, "CE", 22300, 1),
    ]
    assert _legs_key(LongPutButterfly(wing_width=200).on_tick(chain, p)[0]) == [
        (+1, "PE", 21800, 1),
        (-1, "PE", 22000, 2),
        (+1, "PE", 22200, 1),
    ]
    assert _legs_key(ShortPutButterfly(wing_width=200).on_tick(chain, p)[0]) == [
        (-1, "PE", 21800, 1),
        (+1, "PE", 22000, 2),
        (-1, "PE", 22200, 1),
    ]

    # Put BWB: wide lower wing (200), narrow upper wing (100)
    bwb_pe = BrokenWingButterfly(
        option_type="PE", direction="long", narrow_width=100, wide_width=200
    ).on_tick(chain, p)
    assert _legs_key(bwb_pe[0]) == [
        (+1, "PE", 21800, 1),
        (-1, "PE", 22000, 2),
        (+1, "PE", 22100, 1),
    ]

    # Call BWB: narrow lower wing (100), wide upper wing (200)
    bwb_ce = BrokenWingButterfly(
        option_type="CE", direction="long", narrow_width=100, wide_width=200
    ).on_tick(chain, p)
    assert _legs_key(bwb_ce[0]) == [
        (+1, "CE", 21900, 1),
        (-1, "CE", 22000, 2),
        (+1, "CE", 22200, 1),
    ]

    assert _legs_key(
        CallCondor(direction="long", inner_offset=100, wing_width=200).on_tick(chain, p)[0]
    ) == [
        (+1, "CE", 21700, 1),
        (-1, "CE", 21900, 1),
        (-1, "CE", 22100, 1),
        (+1, "CE", 22300, 1),
    ]
    assert _legs_key(
        PutCondor(direction="short", inner_offset=100, wing_width=200).on_tick(chain, p)[0]
    ) == [
        (-1, "PE", 21700, 1),
        (+1, "PE", 21900, 1),
        (+1, "PE", 22100, 1),
        (-1, "PE", 22300, 1),
    ]

    assert _legs_key(
        CallRatioSpread(long_delta=0.50, short_delta=0.25, long_lots=1, short_lots=2).on_tick(
            chain, p
        )[0]
    ) == [(+1, "CE", 22000, 1), (-1, "CE", 22200, 2)]

    assert _legs_key(
        PutRatioSpread(long_delta=-0.50, short_delta=-0.25, long_lots=1, short_lots=3).on_tick(
            chain, p
        )[0]
    ) == [(+1, "PE", 22000, 1), (-1, "PE", 21800, 3)]

    assert _legs_key(
        CallBackspread(short_delta=0.50, long_delta=0.25).on_tick(chain, p)[0]
    ) == [(-1, "CE", 22000, 1), (+1, "CE", 22200, 2)]

    assert _legs_key(
        PutBackspread(short_delta=-0.50, long_delta=-0.25).on_tick(chain, p)[0]
    ) == [(-1, "PE", 22000, 1), (+1, "PE", 21800, 2)]


def test_calendar_diagonal_and_double_calendar() -> None:
    chain, near_exp, far_exp = _multi_expiry_chain()
    p = _zero_portfolio()

    cal = CalendarSpread(
        option_type="CE",
        direction="long",
        near_target_dte=7,
        far_target_dte=30,
        near_cycle="WEEKLY",
        far_cycle="MONTHLY",
    ).on_tick(chain, p)
    assert len(cal) == 1
    assert [(l.side, l.quote.expiry, l.quote.strike, l.quote.option_type) for l in cal[0].legs] == [
        (-1, near_exp, 22000, "CE"),
        (+1, far_exp, 22000, "CE"),
    ]

    diag = DiagonalSpread(
        option_type="CE",
        direction="long",
        near_target_dte=7,
        far_target_dte=30,
        near_delta=0.25,
        far_delta=0.50,
    ).on_tick(chain, p)
    assert len(diag) == 1
    assert [(l.side, l.quote.expiry, l.quote.strike, l.quote.option_type) for l in diag[0].legs] == [
        (-1, near_exp, 22200, "CE"),
        (+1, far_exp, 22000, "CE"),
    ]

    dbl = DoubleCalendar(
        direction="long",
        near_target_dte=7,
        far_target_dte=30,
        put_offset=-200,
        call_offset=200,
    ).on_tick(chain, p)
    assert len(dbl) == 1
    assert [(l.side, l.quote.expiry, l.quote.strike, l.quote.option_type) for l in dbl[0].legs] == [
        (-1, near_exp, 21800, "PE"),
        (+1, far_exp, 21800, "PE"),
        (-1, near_exp, 22200, "CE"),
        (+1, far_exp, 22200, "CE"),
    ]


def test_composite_strategy_plus_operator() -> None:
    chain = _rich_single_expiry_chain()
    p = _zero_portfolio()

    combo = ShortCall(delta=0.16, target_dte=7) + ShortPut(delta=-0.16, target_dte=7)
    assert isinstance(combo, CompositeStrategy)
    assert combo.name == "ShortCall+ShortPut"
    orders = combo.on_tick(chain, p)
    assert len(orders) == 1
    assert _legs_key(orders[0]) == [(-1, "CE", 22300, 1), (-1, "PE", 21700, 1)]

    # Chaining flattens nested CompositeStrategy components
    chained = combo + LongCall(delta=0.05, target_dte=7)
    assert len(chained.components) == 3
    assert chained.name == "ShortCall+ShortPut+LongCall"
    assert len(chained.on_tick(chain, p)[0].legs) == 3

    # Missing component legs aborts the entire composite order
    broken = ShortCall(delta=0.16) + LongCall(strike_offset=9900)
    assert broken.on_tick(chain, p) == ()


def test_signal_series_entry_and_exit_with_live_adjust() -> None:
    t0 = datetime(2024, 1, 2, 9, 25)
    t1 = datetime(2024, 1, 2, 9, 30)
    t2 = datetime(2024, 1, 2, 10, 0)
    t3 = datetime(2024, 1, 2, 10, 5)
    t4 = datetime(2024, 1, 2, 10, 10)

    entry_series = SignalSeries(
        {date(2024, 1, 1): False, date(2024, 1, 2): True},
    )
    exit_series = SignalSeries(
        pd.Series(
            {
                datetime(2024, 1, 2, 9, 30): False,
                datetime(2024, 1, 2, 10, 0): "REGIME_FLIP",
            }
        )
    )

    strat = ShortStraddle(
        entry_signal=entry_series,
        exit_signal=exit_series,
    )

    data = [
        _rich_single_expiry_chain(t0),
        _rich_single_expiry_chain(t1),
        _rich_single_expiry_chain(t2),
        _rich_single_expiry_chain(t3),
        _rich_single_expiry_chain(t4),
    ]
    portfolio = run(data, RiskRules(expiry_exit_time=None), strategy=strat, close_open_at_end=False)
    assert len(portfolio.trades) == 1
    assert portfolio.trades[0].exit_reason == "REGIME_FLIP"

    # Boolean exit_signal emits "SIGNAL_EXIT" alongside live adjust_fn
    strat_fn = ShortStraddle(
        entry_signal=entry_series,
        exit_signal=SignalSeries({t3: True}),
        adjust_fn=lambda pos, ch, _pf: (
            [buy(ch.quote_by_strike(EXPIRY, 21700, "PE"))]  # type: ignore[arg-type]
            if len(pos.legs) == 2 and ch.quote_by_strike(EXPIRY, 21700, "PE") is not None
            else ()
        ),
    )
    pf_fn = run(data, RiskRules(expiry_exit_time=None), strategy=strat_fn, close_open_at_end=False)
    assert len(pf_fn.trades) == 1
    assert pf_fn.trades[0].exit_reason == "SIGNAL_EXIT"
    assert "+1x21700PE" in pf_fn.trades[0].legs_summary

    # Signals must be explicit SignalSeries (not raw dict / lambda / pd.Series)
    with pytest.raises(TypeError, match="SignalSeries"):
        ShortStraddle(entry_signal={t1: True})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="SignalSeries"):
        ShortStraddle(entry_signal=lambda c: True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="SignalSeries"):
        ShortStraddle(exit_signal=pd.Series({t2: True}))  # type: ignore[arg-type]


def test_auto_sizing_size_fn_and_min_days_between_entries() -> None:
    future_exp = date(2024, 1, 11)
    c_day1 = _rich_single_expiry_chain(datetime(2024, 1, 2, 9, 30), expiry=future_exp)
    c_day2 = _rich_single_expiry_chain(datetime(2024, 1, 3, 9, 30), expiry=future_exp)
    c_day4 = _rich_single_expiry_chain(datetime(2024, 1, 5, 9, 30), expiry=future_exp)

    # lots="auto" sizes within margin caps and max_lots bounds the multiplier
    realistic_pf = Portfolio(initial_capital=1_000_000.0, lot_size=LOT_SIZE)
    auto_orders = ShortStraddle(lots="auto", max_lots=2).on_tick(c_day1, realistic_pf)
    assert len(auto_orders) == 1
    assert all(leg.lots == 2 for leg in auto_orders[0].legs)

    tiny_pf = Portfolio(initial_capital=1_000.0, lot_size=LOT_SIZE)
    assert ShortStraddle(lots="auto").on_tick(c_day1, tiny_pf) == ()

    # Custom size_fn
    sized = ShortCall(size_fn=lambda _c, _pf, _legs: 4).on_tick(c_day1, _zero_portfolio())
    assert len(sized) == 1 and sized[0].legs[0].lots == 4
    assert ShortCall(size_fn=lambda _c, _pf, _legs: 0).on_tick(c_day1, _zero_portfolio()) == ()

    # min_days_between_entries enforced against closed trades & open positions
    pf = _zero_portfolio()
    strat = ShortStraddle(min_days_between_entries=3)
    o1 = strat.on_tick(c_day1, pf)
    assert len(o1) == 1
    pos = pf.open_position(o1[0], c_day1)
    assert pos is not None
    pf.close_position(pos, c_day2, "MANUAL")

    assert strat.on_tick(c_day2, pf) == ()
    assert len(strat.on_tick(c_day4, pf)) == 1


def test_strategy_repr_formatting() -> None:
    s = ShortStrangle(call_delta=0.20, put_delta=-0.16, target_dte=14)
    assert repr(ShortStrangle()) == "ShortStrangle()"
    assert "call_delta=0.2" in repr(s)
    assert "target_dte=14" in repr(s)
    assert "put_delta" not in repr(s)  # equals default -0.16

    combo = ShortCall(delta=0.16) + ShortPut(delta=-0.16)
    assert combo.name == "ShortCall+ShortPut"
    assert "ShortCall(delta=0.16)" in repr(combo)

    for cal_cls in (CalendarSpread, DiagonalSpread, DoubleCalendar):
        cal = cal_cls()
        assert repr(cal) == f"{cal_cls.__name__}()"
        cal_custom = cal_cls(near_target_dte=14, far_target_dte=45, lots=2)
        assert cal_custom.near_target_dte == 14
        assert cal_custom.target_dte == 14
        assert cal_custom.far_target_dte == 45
        assert cal_custom.lots == 2
        assert repr(cal_custom).startswith(
            f"{cal_cls.__name__}(near_target_dte=14, far_target_dte=45"
        )
        assert ", target_dte=" not in repr(cal_custom)

    all_built_ins = [
        LongCall(),
        ShortCall(),
        LongPut(),
        ShortPut(),
        BullCallSpread(),
        BearCallSpread(),
        BullPutSpread(),
        BearPutSpread(),
        SyntheticLong(),
        SyntheticShort(),
        RiskReversal(),
        LongStraddle(),
        ShortStraddle(),
        LongStrangle(),
        ShortStrangle(),
        IronCondor(),
        ReverseIronCondor(),
        IronButterfly(),
        ReverseIronButterfly(),
        JadeLizard(),
        ReverseJadeLizard(),
        LongCallButterfly(),
        ShortCallButterfly(),
        LongPutButterfly(),
        ShortPutButterfly(),
        BrokenWingButterfly(),
        CallCondor(),
        PutCondor(),
        CallRatioSpread(),
        PutRatioSpread(),
        CallBackspread(),
        PutBackspread(),
        CalendarSpread(),
        DiagonalSpread(),
        DoubleCalendar(),
    ]
    for inst in all_built_ins:
        assert repr(inst) == f"{type(inst).__name__}()"


def test_min_volume_default_and_strategy_book() -> None:
    assert ShortStraddle().min_volume == 1

    # Incompatible multi-expiry or conflicting entry_signal + raises ValueError
    with pytest.raises(ValueError, match="StrategyBook"):
        _ = IronCondor() + CalendarSpread()
    with pytest.raises(ValueError, match="conflicting entry_signal"):
        _ = ShortCall(entry_signal=SignalSeries({"2024-01-02 09:15": True})) + ShortPut(
            entry_signal=SignalSeries({"2024-01-02 09:15": False})
        )

    # StrategyBook runs independent strategies under shared capital with scoped hooks
    t0 = datetime(2024, 1, 2, 9, 25)
    t1 = datetime(2024, 1, 2, 9, 30)
    t2 = datetime(2024, 1, 2, 9, 35)
    t3 = datetime(2024, 1, 2, 9, 40)
    near_exp = date(2024, 1, 4)
    far_exp = date(2024, 1, 11)

    def _book_snap(ts: datetime) -> ChainSnapshot:
        quotes = [
            OptionQuote("NIFTY2410421800PE", near_exp, 21800, "PE", ts, 40.0, 100, delta=-0.16),
            OptionQuote("NIFTY2410421600PE", near_exp, 21600, "PE", ts, 15.0, 100, delta=-0.06),
            OptionQuote("NIFTY2410422000CE", near_exp, 22000, "CE", ts, 120.0, 100, delta=0.50),
            OptionQuote("NIFTY2410422000PE", near_exp, 22000, "PE", ts, 110.0, 100, delta=-0.50),
            OptionQuote("NIFTY2410422200CE", near_exp, 22200, "CE", ts, 40.0, 100, delta=0.16),
            OptionQuote("NIFTY2410422400CE", near_exp, 22400, "CE", ts, 15.0, 100, delta=0.06),
            OptionQuote("NIFTY2411122000CE", far_exp, 22000, "CE", ts, 180.0, 100, delta=0.52),
        ]
        return ChainSnapshot.from_quotes(ts, 22000.0, quotes)

    ic = IronCondor(
        target_dte=2,
        min_dte=0,
        max_dte=10,
        wing_width=200,
        exit_signal=SignalSeries({t2: "IC_EXIT"}),
    )
    cal = CalendarSpread(
        option_type="CE",
        near_target_dte=2,
        far_target_dte=9,
        adjust_fn=lambda pos, ch, _acc: (
            [buy(ch.quote_by_strike(near_exp, 22200, "CE"))]  # type: ignore[arg-type]
            if len(pos.legs) == 2 and ch.quote_by_strike(near_exp, 22200, "CE") is not None
            else ()
        ),
    )
    book = StrategyBook([ic, cal])
    pf = run(
        [_book_snap(t0), _book_snap(t1), _book_snap(t2), _book_snap(t3)],
        RiskRules(expiry_exit_time=None),
        strategy=book,
        close_open_at_end=True,
    )
    reasons_by_strat = {t.strategy_name: t.exit_reason for t in pf.trades}
    assert reasons_by_strat == {
        "IronCondor": "IC_EXIT",
        "CalendarSpread": ExitReason.END_OF_BACKTEST,
    }
    cal_trade = next(t for t in pf.trades if t.strategy_name == "CalendarSpread")
    assert "+1x22200CE" in cal_trade.legs_summary

    with pytest.raises(ValueError, match="Duplicate"):
        StrategyBook([ShortStraddle(), ShortStraddle()])


def test_strategy_name_add_propagation_live_mutation_and_book_autosizing() -> None:
    # 1. BaseStrategy(name=...) enables multiple sleeves of the same class in StrategyBook
    s_weekly = ShortStrangle(target_dte=7, name="weekly")
    s_monthly = ShortStrangle(target_dte=25, name="monthly")
    assert s_weekly.name == "weekly"
    assert repr(s_weekly) == "ShortStrangle(name='weekly')"
    assert repr(ShortStrangle()) == "ShortStrangle()"
    book_named = StrategyBook([s_weekly, s_monthly])
    assert book_named.name == "StrategyBook(weekly, monthly)"

    # 2. + propagates single-side non-defaults and rejects conflicting non-defaults
    sig = SignalSeries({"2024-01-02 09:15": True})
    combo = ShortCall(delta=0.16, target_dte=14, entry_signal=sig) + ShortPut(delta=-0.16)
    assert combo.target_dte == 14
    assert combo.entry_signal is sig
    with pytest.raises(ValueError, match="conflicting target_dte"):
        _ = ShortCall(target_dte=14) + ShortPut(target_dte=21)

    # 3. Live attribute mutations immediately affect leg selection across strategies
    ts = datetime(2024, 1, 2, 9, 30)
    near_exp = date(2024, 1, 4)
    far_exp = date(2024, 1, 11)
    quotes = [
        OptionQuote("NIFTY2410421800PE", near_exp, 21800, "PE", ts, 40.0, volume=10, delta=-0.16),
        OptionQuote("NIFTY2410421900PE", near_exp, 21900, "PE", ts, 70.0, volume=100, delta=-0.25),
        OptionQuote("NIFTY2410422000CE", near_exp, 22000, "CE", ts, 120.0, volume=100, delta=0.50),
        OptionQuote("NIFTY2410422000PE", near_exp, 22000, "PE", ts, 110.0, volume=100, delta=-0.50),
        OptionQuote("NIFTY2410422100CE", near_exp, 22100, "CE", ts, 70.0, volume=100, delta=0.25),
        OptionQuote("NIFTY2410422200CE", near_exp, 22200, "CE", ts, 40.0, volume=10, delta=0.16),
        OptionQuote("NIFTY2410422400CE", near_exp, 22400, "CE", ts, 15.0, volume=100, delta=0.05),
        OptionQuote("NIFTY2410421600PE", near_exp, 21600, "PE", ts, 15.0, volume=100, delta=-0.05),
        OptionQuote("NIFTY2411122000CE", far_exp, 22000, "CE", ts, 180.0, volume=100, delta=0.52),
    ]
    chain = ChainSnapshot.from_quotes(ts, 22000.0, quotes)

    strangle = ShortStrangle(min_volume=1)
    assert {l.quote.strike for l in strangle.select_legs(chain, near_exp)} == {21800, 22200}
    strangle.min_volume = 50
    assert {l.quote.strike for l in strangle.select_legs(chain, near_exp)} == {21900, 22100}
    strangle.min_volume = 1
    strangle.call_delta = 0.25
    assert any(l.quote.strike == 22100 for l in strangle.select_legs(chain, near_exp))

    spread = BullCallSpread(long_delta=0.50, short_delta=0.16, min_volume=1)
    assert spread.select_legs(chain, near_exp)[1].quote.strike == 22200
    spread.min_volume = 50
    assert spread.select_legs(chain, near_exp)[1].quote.strike == 22100

    ic = IronCondor(wing_width=200, min_volume=1)
    assert len(ic.select_legs(chain, near_exp)) == 4
    ic.min_volume = 50
    assert ic.select_legs(chain, near_exp) == ()

    cal = CalendarSpread(min_volume=1)
    assert len(cal.select_calendar_legs(chain, near_exp, far_exp)) == 2
    cal.min_volume = 200
    assert cal.select_calendar_legs(chain, near_exp, far_exp) == ()

    # 4. Concurrent StrategyBook lots='auto' accounts for earlier queued orders on the same bar
    from backtest_options.costs import NSECostModel
    from backtest_options.margin import MarginManager

    sleeve_a = ShortStraddle(target_dte=2, max_dte=10, lots="auto", name="SleeveA")
    sleeve_b = ShortStraddle(target_dte=2, max_dte=10, lots="auto", name="SleeveB")
    book_auto = StrategyBook([sleeve_a, sleeve_b])
    port = Portfolio(
        initial_capital=400_000.0,
        lot_size=50,
        cost_model=NSECostModel.zero(),
        margin_manager=MarginManager(max_capital_util=0.80),
    )
    orders = book_auto.on_tick(chain, port.scoped("book"))
    assert len(orders) >= 1
    total_margin = port.margin_manager._order_margin(  # type: ignore[union-attr]
        [],
        port._build_legs([leg for o in orders for leg in o.legs]),
        chain.spot,
        chain.date,
    ).upfront
    assert total_margin <= 400_000.0 * 0.80 + 1e-6


def test_composite_strategy_merges_adjustment_requests() -> None:
    ts = datetime(2024, 1, 2, 9, 30)
    chain = make_chain(
        ts,
        22000.0,
        [
            (22000, "CE", 120.0, 100, 0.50, 0.0, 0.0, 0.0),
            (22000, "PE", 110.0, 100, -0.50, 0.0, 0.0, 0.0),
            (22300, "CE", 35.0, 100, 0.15, 0.0, 0.0, 0.0),
            (21700, "PE", 30.0, 100, -0.15, 0.0, 0.0, 0.0),
        ],
    )
    sc = chain.quote_by_strike(EXPIRY, 22000, "CE")
    sp = chain.quote_by_strike(EXPIRY, 22000, "PE")
    lc = chain.quote_by_strike(EXPIRY, 22300, "CE")
    lp = chain.quote_by_strike(EXPIRY, 21700, "PE")
    assert sc and sp and lc and lp

    port = Portfolio(lot_size=LOT_SIZE, cost_model=NSECostModel.zero(), margin_manager=None)
    pos = port.open_position(OrderRequest("Combo", [sell(sc), sell(sp)]), chain)
    assert pos is not None

    class _CallAdj(ShortCall):
        def adjust_position(self, position, chain: ChainSnapshot, portfolio):
            return AdjustmentRequest(add=[buy(lc)], remove=[position.legs[0]])

    class _PutAdj(ShortPut):
        def adjust_position(self, position, chain: ChainSnapshot, portfolio):
            return [buy(lp)]

    combo = _CallAdj() + _PutAdj()
    res = combo.adjust_position(pos, chain, port.scoped(combo.name))
    assert isinstance(res, AdjustmentRequest)
    assert len(res.add) == 2
    assert len(res.remove) == 1
    assert res.remove[0] is pos.legs[0]
