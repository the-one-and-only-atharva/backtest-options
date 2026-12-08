# backtest-options

[![PyPI version](https://img.shields.io/pypi/v/backtest-options)](https://pypi.org/project/backtest-options/)
[![Python versions](https://img.shields.io/pypi/pyversions/backtest-options)](https://pypi.org/project/backtest-options/)
[![License: MIT](https://img.shields.io/github/license/the-one-and-only-atharva/backtest-options)](https://github.com/the-one-and-only-atharva/backtest-options/blob/main/LICENSE)

A backtesting library built for researchers. Put the focus back on backtesting.

*Currently only supports backtests for options strategies on Nifty Index Options (India)*

## Quickstart

Install from [PyPI](https://pypi.org/project/backtest-options/) (requires Python 3.11+):

```bash
pip install backtest-options
```

For local development from a clone of the repo:

```bash
pip install -e ".[dev]"  # includes pytest
```

Point `NiftyParquetData` at a `data/` directory containing `spot/` and `options/` Parquet files and run a strategy:

```python
import backtest_options as bt

data = bt.NiftyParquetData(
    "data", start_date="2024-01-01", end_date="2024-06-30", freq="5min"
)
strategy = bt.ShortStrangle(target_dte=7, call_delta=0.16, put_delta=-0.16)

result = bt.run_backtest(strategy, data, profit_target_pct=50.0, stop_loss_pct=100.0)
print(result.summary())
result.plot()
```

In Jupyter, `result` displays a `great_tables` summary card and `result.plot()` draws an interactive Plotly chart.

## Ease of use

`backtest-options` is built to speed up strategy ideation so researchers don't have to spend much time thinking about realism, market object definitions and simulating risk management:

- Realistic execution: tick-rounded slippage, 1-bar fill delay, built in liquidity checks, historical Nifty lot sizes, synthetic forward based strike selection, and SPAN+ELM margin models. Pass `cost_model=bt.NSECostModel.zero()` and `margin_manager=None` when you want gross, unmargined runs.

- Built-in strategies take plain keyword arguments. You can also merge compatible legs on the same expiry with `+`, or run separate strategies together under shared capital and margin in `StrategyBook`.

- Pass simple exits like `profit_target_pct` or `stop_loss_pct` straight to `run_backtest`, or drop in a `RiskRules` object when you need trailing stops, breach exits, or a macro event calendar.

- Lookahead prevention: `SignalSeries.from_daily(..., lag=1)` shifts daily close series by one session, and `india_nifty_calendar()` includes only pre-scheduled events.

- Check results with `BacktestResult`: `.summary()`, `.plot()`, `.period_breakdown()`, `.sharpe_ci()`, and `.save()`.

## Common workflows

### Signal-driven entries, exits, and live adjustments

Pull daily series via `data.spot_series(...)`, wrap them in `SignalSeries.from_daily`, and pass `adjust_fn` (or override `adjust_position`) when you want to hedge or add legs on an open trade:

```python
import numpy as np
import backtest_options as bt

data = bt.NiftyParquetData(
    "data", start_date="2024-01-01", end_date="2024-03-31", freq="5min"
)
daily_spot = data.spot_series(freq="1D", lookback_days=30)

rv_10d = np.log(daily_spot / daily_spot.shift(1)).rolling(10).std() * np.sqrt(252) * 100
calm_entry = bt.SignalSeries.from_daily(rv_10d < 14.0, lag=1)
spike_exit = bt.SignalSeries.from_daily(
    rv_10d.map(lambda v: "VOL_SPIKE" if v >= 18.0 else False), lag=1
)


def delta_wing_hedge(position, chain, account):
    if (
        len(position.legs) != 2
        or abs(position.greeks.delta) < 0.25 * position.legs[0].quantity
    ):
        return ()
    lots = position.legs[0].lots
    ce = chain.quote_by_delta(position.expiry, "CE", 0.12, min_volume=1)
    pe = chain.quote_by_delta(position.expiry, "PE", -0.12, min_volume=1)
    return [bt.buy(ce, lots=lots), bt.buy(pe, lots=lots)] if ce and pe else ()


straddle = bt.ShortStraddle(
    target_dte=7,
    lots="auto",
    entry_signal=calm_entry,
    exit_signal=spike_exit,
    adjust_fn=delta_wing_hedge,
)

result = bt.run_backtest(
    straddle,
    data,
    risk_rules=bt.RiskRules(
        trailing_profit_arm_pct=30.0,
        trailing_profit_drawback_pct=10.0,
        stop_loss_pct=100.0,
    ),
)
```

### Combining legs with `+` and `StrategyBook`

`+` merges strategies that share an expiry and entry rules into one multi-leg order, while `StrategyBook` runs independent strategies side by side under shared margin (set distinct `name` values if you run two instances of the same class):

```python
book = bt.StrategyBook([bt.IronCondor(target_dte=7, lots=1), bt.CalendarSpread(lots=1)])
result = bt.run_backtest(book, start_date="2024-01-01", end_date="2024-03-31")
```

### Side-by-side comparison and validation

`compare_strategies` runs a dict or list of strategies over the same snapshots in one call, returning Sharpe, `psr`, `dsr`, `mae_pct`/`mfe_pct`, and friction drag. When doing out-of-sample splits, `walk_forward_splits` leaves an embargo gap so open positions don't cross train/test boundaries:

```python
data = bt.NiftyParquetData(
    "data", start_date="2024-01-01", end_date="2024-03-31", freq="5min"
)
candidates = {
    "Straddle": bt.ShortStraddle(target_dte=7),
    "Strangle": bt.ShortStrangle(target_dte=7),
    **{
        f"IronCondor_{w}": bt.IronCondor(target_dte=7, wing_width=w)
        for w in (150, 250, 350)
    },
}
table = bt.compare_strategies(
    candidates,
    data,
    profit_target_pct=50.0,
    stop_loss_pct=100.0,
)
bt.format_table(table, title="Q1 2024 Strategy Comparison")
```

## Example notebooks

- [01_data_and_option_chains.ipynb](https://github.com/the-one-and-only-atharva/backtest-options/blob/main/examples/01_data_and_option_chains.ipynb): loading Parquet chains, weekly vs. monthly expiries, strike/delta lookups, historical lot sizes, and spot series
- [02_first_backtest_and_results.ipynb](https://github.com/the-one-and-only-atharva/backtest-options/blob/main/examples/02_first_backtest_and_results.ipynb): running a `ShortStrangle` with NSE defaults, reading `BacktestResult` tables and Plotly charts, and comparing realistic vs. frictionless runs
- [03_strategies_and_composition.ipynb](https://github.com/the-one-and-only-atharva/backtest-options/blob/main/examples/03_strategies_and_composition.ipynb): single-leg primitives, `+` leg composition, `CalendarSpread`, `StrategyBook`, and `compare_strategies`
- [04_signals_and_regime_filtering.ipynb](https://github.com/the-one-and-only-atharva/backtest-options/blob/main/examples/04_signals_and_regime_filtering.ipynb): lagged daily regime gates and exits, combined volatility/trend filters, and intraday signals
- [05_risk_management_sizing_and_custom_strategies.ipynb](https://github.com/the-one-and-only-atharva/backtest-options/blob/main/examples/05_risk_management_sizing_and_custom_strategies.ipynb): trailing profit locks, `india_nifty_calendar` event pauses, `lots="auto"` SPAN+ELM sizing, `size_fn`, custom `BaseStrategy` subclasses, and delta-drift adjustments
- [06_validation_and_avoiding_overfitting.ipynb](https://github.com/the-one-and-only-atharva/backtest-options/blob/main/examples/06_validation_and_avoiding_overfitting.ipynb): `sharpe_ci`, `psr`, multiple-testing `dsr`, `walk_forward_splits`, and CSV exports

## Built in strategies

| Category | Strategy | Construction |
|---|---|---|
| Base & Composition | `Strategy`, `BaseStrategy`, `CompositeStrategy`, `StrategyBook` | Tick interface, signal hooks, `adjust_position`, `+` composition, and shared-margin books |
| Single-Leg Primitives | `SingleLegStrategy`, `LongCall`, `ShortCall`, `LongPut`, `ShortPut` | Single option leg by strike offset or target delta |
| Verticals & Synthetics | `BullCallSpread` (`CallDebitSpread`) | `LongCall` + higher-strike `ShortCall` |
| Verticals & Synthetics | `BearCallSpread` (`CallCreditSpread`) | `ShortCall` + higher-strike `LongCall` |
| Verticals & Synthetics | `BullPutSpread` (`PutVertical`, `PutCreditSpread`) | `ShortPut` + lower-strike `LongPut` |
| Verticals & Synthetics | `BearPutSpread` (`PutDebitSpread`) | `LongPut` + lower-strike `ShortPut` |
| Verticals & Synthetics | `SyntheticLong`, `SyntheticShort`, `RiskReversal` | Paired call/put at ATM or OTM deltas |
| Volatility & Income | `LongStraddle`, `ShortStraddle` | ATM call and put at the same strike |
| Volatility & Income | `LongStrangle`, `ShortStrangle` | OTM delta-selected call and put |
| Volatility & Income | `IronCondor`, `ReverseIronCondor` | `BearCallSpread` + `BullPutSpread` (or reversed wings) |
| Volatility & Income | `IronButterfly`, `ReverseIronButterfly` | ATM straddle + symmetric OTM wings |
| Volatility & Income | `JadeLizard`, `ReverseJadeLizard` | `ShortPut` + `BearCallSpread` (or `ShortCall` + `BullPutSpread`) |
| Butterflies, Condors & Ratios | `LongCallButterfly`, `ShortCallButterfly`, `LongPutButterfly`, `ShortPutButterfly` | 1:2:1 call or put butterfly |
| Butterflies, Condors & Ratios | `BrokenWingButterfly` | Asymmetric-wing 1:2:1 butterfly |
| Butterflies, Condors & Ratios | `CallCondor`, `PutCondor` | 4-strike 1:1:1:1 call or put condor |
| Butterflies, Condors & Ratios | `CallRatioSpread`, `PutRatioSpread`, `CallBackspread`, `PutBackspread` | Unequal-lot call or put ratio spreads |
| Calendar & Diagonal | `CalendarSpread`, `DiagonalSpread`, `DoubleCalendar` | Near-expiry leg(s) paired with far-expiry leg(s) |

## Project layout

| Path | Responsibility |
|---|---|
| `src/backtest_options/data.py` | `NiftyParquetData` Parquet loader, `spot_series()`, and resampling |
| `src/backtest_options/models/` | Chain snapshots, option quotes, legs, positions, and trade records |
| `src/backtest_options/signals.py` | `SignalSeries` and lagged daily signal lookups |
| `src/backtest_options/calendar.py` & `events.json` | Scheduled macro event calendar (`MarketCalendar`, `india_nifty_calendar`) |
| `src/backtest_options/costs.py` | `NSECostModel` brokerage, taxes, and adverse tick slippage |
| `src/backtest_options/margin/` | `NSEMarginModel` (SPAN+NOV+ELM), `EWMAVolatilityTracker`, `MarginManager`, and `nifty_lot_size` |
| `src/backtest_options/portfolio.py` | Cash, position accounting, `ReadOnlyAccountView`, and equity snapshots |
| `src/backtest_options/risk.py` | `RiskRules` exits, liquidity checks, and event guards |
| `src/backtest_options/strategies/` | `BaseStrategy`, `CompositeStrategy`, `StrategyBook`, and built-in option strategies |
| `src/backtest_options/engine.py` | Tick-by-tick `BacktestEngine` with 1-bar fill delay and remargining |
| `src/backtest_options/analytics.py` | Performance metrics, `psr`, `dsr`, `bootstrap_sharpe_ci`, and `walk_forward_splits` |
| `src/backtest_options/plotting.py` | Plotly equity, drawdown, and trade PnL dashboard (`plot_results`) |
| `src/backtest_options/runner.py` | `run_backtest`, `BacktestResult`, and `compare_strategies` |
| `src/backtest_options/protocols.py` | `MarketData`, `CostModel`, and `AccountView` protocols |
| `src/backtest_options/utils/` | IST time parsing, Pydantic field validators, and `great_tables`/text formatting |
| `tests/` | `pytest` suite (`pytest`) |
| `examples/` | example notebooks showing how to use `backtest-options` |
