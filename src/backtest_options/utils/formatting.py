"""Text formatting, tabulate/great_tables rendering, and compact object repr helpers."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import pandas as pd
from tabulate import tabulate

GT_THEME_CSS = (
    ".gt_table { background-color: transparent !important; color: inherit !important; "
    "border-color: rgba(127,127,127,0.25) !important; font-variant-numeric: tabular-nums; }\n"
    ".gt_heading, .gt_col_headings, .gt_col_heading, .gt_group_heading, "
    ".gt_stub, .gt_row, .gt_sourcenotes, .gt_sourcenote { "
    "background-color: transparent !important; color: inherit !important; "
    "border-color: rgba(127,127,127,0.20) !important; }\n"
    ".gt_group_heading { font-weight: 700 !important; opacity: 0.78; "
    "background-color: rgba(127,127,127,0.06) !important; }\n"
)


def fmt_inr(value: float, *, signed: bool = False) -> str:
    """Format a rupee amount, handling non-finite values."""

    if not math.isfinite(value):
        return "∞" if value > 0 else "-∞"
    fmt = f"{value:+,.2f}" if signed else f"{value:,.2f}"
    return f"Rs {fmt}"


def fmt_pct(value: float, *, signed: bool = False) -> str:
    """Format a percentage, handling non-finite values."""

    if not math.isfinite(value):
        return "∞" if value > 0 else "-∞"
    return f"{value:+.2f}%" if signed else f"{value:.2f}%"


def fmt_ratio(value: float) -> str:
    """Format a scalar ratio, rendering infinity as ``inf``."""

    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    if math.isnan(value):
        return "nan"
    return f"{value:.2f}"


def values_equal(value: Any, default: Any) -> bool:
    """Compare an attribute against its default without bool or NaN pitfalls."""

    if value is default:
        return True
    if type(value) is bool or type(default) is bool:
        return type(value) is type(default) and value == default
    if (
        isinstance(value, float)
        and isinstance(default, float)
        and math.isnan(value)
        and math.isnan(default)
    ):
        return True
    try:
        return bool(value == default)
    except (TypeError, ValueError):
        return False


def compact_repr(
    obj: Any,
    *,
    base_cls: type | None = None,
    exclude: frozenset[str] = frozenset(),
    prefix_parts: list[str] | None = None,
) -> str:
    """Build ``ClassName(param=val, ...)`` showing only non-default parameters."""

    cls = type(obj)
    cls_excluded = getattr(cls, "_EXCLUDED_BASE_PARAMS", frozenset())
    parts = list(prefix_parts) if prefix_parts else []

    all_fields = [f for f in dataclasses.fields(cls) if f.init]
    if (
        base_cls is not None
        and cls is not base_cls
        and dataclasses.is_dataclass(base_cls)
    ):
        base_names = {f.name for f in dataclasses.fields(base_cls)}
        ordered = [f for f in all_fields if f.name not in base_names] + [
            f for f in all_fields if f.name in base_names and f.name not in cls_excluded
        ]
    else:
        ordered = all_fields

    for f in ordered:
        if f.name in exclude:
            continue
        val = getattr(obj, f.name)
        if f.default is not dataclasses.MISSING:
            is_default = values_equal(val, f.default)
        elif f.default_factory is not dataclasses.MISSING:
            is_default = values_equal(val, f.default_factory())
        else:
            is_default = False
        if not is_default:
            parts.append(f"{f.name}={val!r}")
    return f"{cls.__name__}({', '.join(parts)})"


def _summary_rows(
    metrics: dict[str, Any],
) -> tuple[list[tuple[str, str, str, str]], str, list[int], list[int]]:
    """Build shared KPI rows, exit summary string, and positive/negative row indices."""

    def _f(key: str) -> float:
        return float(metrics.get(key, 0.0))

    def _i(key: str) -> int:
        return int(metrics.get(key, 0))

    net_pnl = _f("net_pnl")
    total_return_pct = _f("total_return_pct")
    cagr_pct = _f("cagr_pct")
    rom_pct = _f("return_on_avg_margin_pct")
    max_dd_pct = _f("max_drawdown_pct")
    margin_calls = _i("margin_calls")
    initial_capital = _f("initial_capital")
    avg_margin_inr = _f("avg_margin_inr")
    avg_margin_pct = (
        (avg_margin_inr / initial_capital) * 100.0 if initial_capital > 0.0 else 0.0
    )
    exit_reasons = metrics.get("exit_reasons") or {}
    exits_str = (
        ", ".join(f"{k}: {int(v)}" for k, v in exit_reasons.items())
        if exit_reasons
        else "None"
    )

    rows = [
        (
            "Returns",
            "Net PnL",
            fmt_inr(net_pnl, signed=True),
            f"Gross: {fmt_inr(_f('gross_pnl'), signed=True)}",
        ),
        (
            "Returns",
            "Total Return",
            fmt_pct(total_return_pct, signed=True),
            f"Equity: {fmt_inr(_f('final_equity'))}",
        ),
        (
            "Returns",
            "CAGR",
            fmt_pct(cagr_pct, signed=True),
            f"Ann Vol: {fmt_pct(_f('ann_vol_pct'))}",
        ),
        (
            "Returns",
            "Return on Margin",
            fmt_pct(rom_pct, signed=True),
            f"Avg: {fmt_inr(avg_margin_inr)}",
        ),
        (
            "Ratios",
            "Sharpe",
            fmt_ratio(_f("sharpe")),
            f"Sharpe t-stat: {fmt_ratio(_f('sharpe_t_stat'))} | PSR: {_f('psr') * 100.0:.1f}%",
        ),
        ("Ratios", "Sortino", fmt_ratio(_f("sortino")), ""),
        ("Ratios", "Calmar", fmt_ratio(_f("calmar")), "CAGR / Max DD"),
        (
            "Ratios",
            "Profit Factor",
            fmt_ratio(_f("profit_factor")),
            f"Payoff: {fmt_ratio(_f('payoff_ratio'))} | Exp: {fmt_inr(_f('expectancy_inr'), signed=True)}",
        ),
        (
            "Risk, Margin & Trades",
            "Max Drawdown",
            fmt_pct(max_dd_pct),
            f"{fmt_inr(_f('max_drawdown_inr'))} | Max Streak: {_i('max_losing_streak')}",
        ),
        (
            "Risk, Margin & Trades",
            "Avg / Peak Margin",
            f"{fmt_pct(avg_margin_pct)} / {fmt_pct(_f('peak_margin_pct'))}",
            f"Margin Calls: {margin_calls}",
        ),
        (
            "Risk, Margin & Trades",
            "Friction Drag",
            fmt_pct(_f("friction_drag_pct")),
            f"Costs: {fmt_inr(_f('total_costs_inr'))} | Slip: {fmt_inr(_f('total_slippage_inr'))}",
        ),
        (
            "Risk, Margin & Trades",
            "Win Rate",
            fmt_pct(_f("win_rate_pct")),
            f"{_i('total_trades')} trades | Hold: {_f('avg_hold_days'):.2f}d",
        ),
    ]
    pos_rows = [
        idx
        for idx, val in [
            (0, net_pnl),
            (1, total_return_pct),
            (2, cagr_pct),
            (3, rom_pct),
        ]
        if val > 0.0
    ]
    neg_rows = [
        idx
        for idx, val in [
            (0, net_pnl),
            (1, total_return_pct),
            (2, cagr_pct),
            (3, rom_pct),
        ]
        if val < 0.0
    ]
    if max_dd_pct < 0.0:
        neg_rows.append(8)
    if margin_calls > 0:
        neg_rows.append(9)
    return rows, exits_str, pos_rows, neg_rows


def format_summary(metrics: dict[str, Any]) -> str:
    """Return a plain-text performance summary rendered with ``tabulate``."""

    if "final_equity" not in metrics:
        return "No backtest data recorded."

    rows, exits_str, _, _ = _summary_rows(metrics)
    header = f"Backtest Summary  ({metrics['start_date']} -> {metrics['end_date']})"
    table = tabulate(
        [(m, v, d) for _, m, v, d in rows],
        headers=["Metric", "Value", "Details"],
        tablefmt="simple",
    )
    return f"{header}\n{table}\nExits: {exits_str}"


def format_table(
    df: pd.DataFrame,
    *,
    title: str | None = None,
    subtitle: str | None = None,
):
    """Render a DataFrame as a styled ``great_tables.GT`` table."""

    from great_tables import GT

    working = df.copy()
    rowname_col: str | None = None
    if working.index.name is not None or not isinstance(working.index, pd.RangeIndex):
        rowname_col = str(working.index.name or "item")
        working = working.reset_index()
        if working.columns[0] != rowname_col:
            working = working.rename(columns={working.columns[0]: rowname_col})

    table = GT(working, rowname_col=rowname_col)
    if title or subtitle:
        table = table.tab_header(title=title or "", subtitle=subtitle)

    pct_cols = [c for c in working.columns if c.endswith("_pct")]
    inr_cols = [
        c
        for c in working.columns
        if c.endswith("_inr")
        or c in {"net_pnl", "gross_pnl", "start_equity", "end_equity"}
    ]
    ratio_cols = [
        c
        for c in working.columns
        if c in {"sharpe", "psr", "dsr", "sortino", "calmar", "profit_factor"}
    ]
    if pct_cols:
        table = table.fmt_number(columns=pct_cols, decimals=2, pattern="{x}%")
    if inr_cols:
        table = table.fmt_number(columns=inr_cols, decimals=2, use_seps=True)
    if ratio_cols:
        table = table.fmt_number(columns=ratio_cols, decimals=2)

    return table.opt_css(GT_THEME_CSS)


def format_summary_html(
    metrics: dict[str, Any],
    *,
    title: str = "Backtest Result",
    strategy_repr: str | None = None,
) -> str:
    """Render an HTML summary table with ``great_tables``."""

    from great_tables import GT, loc, style

    if "final_equity" not in metrics:
        empty_df = pd.DataFrame({"Status": ["No backtest data recorded."]})
        return (
            GT(empty_df)
            .tab_header(title=str(title), subtitle=strategy_repr)
            .opt_css(GT_THEME_CSS)
            .as_raw_html()
        )

    period_text = f"{metrics.get('start_date', '')} -> {metrics.get('end_date', '')}"
    subtitle = f"{period_text}  |  {strategy_repr}" if strategy_repr else period_text
    rows, exits_str, pos_rows, neg_rows = _summary_rows(metrics)
    df = pd.DataFrame(rows, columns=["section", "metric", "value", "detail"])

    table = (
        GT(df, rowname_col="metric", groupname_col="section")
        .tab_header(title=str(title), subtitle=subtitle)
        .cols_label(value="Value", detail="Details")
        .cols_align(align="right", columns=["value"])
        .tab_source_note(f"Exit Reasons: {exits_str}")
        .opt_css(GT_THEME_CSS)
    )
    if pos_rows:
        table = table.tab_style(
            style=style.text(color="#16a34a", weight="bold"),
            locations=loc.body(columns="value", rows=pos_rows),
        )
    if neg_rows:
        table = table.tab_style(
            style=style.text(color="#dc2626", weight="bold"),
            locations=loc.body(columns="value", rows=neg_rows),
        )
    return table.as_raw_html()
