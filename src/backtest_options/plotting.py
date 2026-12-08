"""Plotly charts for backtest equity, drawdown, and trade PnL."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from tsdownsample import MinMaxDownsampler

from .analytics import drawdown_pct, sorted_equity


def _downsample_equity(equity: pd.DataFrame, max_points: int = 5_000) -> pd.DataFrame:
    """Downsample large equity curves while preserving every bucket's min and max."""

    if len(equity) <= max_points or max_points < 8:
        return equity

    n_out = max_points - (max_points % 2)
    idx = MinMaxDownsampler().downsample(equity["equity"].to_numpy(dtype=np.float64), n_out=n_out)
    return equity.iloc[idx]


def plot_results(
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    *,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
):
    """Plot equity curve with spot overlay, drawdown %, and per-trade PnL using Plotly.

    Returns ``None`` when ``show=True`` to prevent duplicate rendering in notebooks,
    and returns the Plotly ``Figure`` when ``show=False``.
    """

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    if equity_df.empty:
        raise ValueError("Cannot plot: equity_df is empty.")

    equity = sorted_equity(equity_df)
    drawdown = drawdown_pct(equity["equity"])
    sampled = _downsample_equity(equity.assign(_dd_pct=drawdown))

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=False,
        vertical_spacing=0.07,
        row_heights=[0.48, 0.24, 0.28],
        specs=[[{"secondary_y": True}], [{}], [{}]],
        subplot_titles=("", "Drawdown (%)", "Per-Trade Net PnL"),
    )

    fig.add_trace(
        go.Scatter(
            x=sampled["timestamp"],
            y=sampled["equity"],
            name="Equity (Rs)",
            line={"color": "#1f77b4", "width": 2.0},
            hovertemplate="Equity: Rs %{y:,.2f}<extra></extra>",
        ),
        row=1,
        col=1,
        secondary_y=False,
    )
    if "spot" in sampled.columns:
        fig.add_trace(
            go.Scatter(
                x=sampled["timestamp"],
                y=sampled["spot"],
                name="Nifty Spot",
                line={"color": "rgba(148,163,184,0.8)", "width": 1.2, "dash": "dot"},
                hovertemplate="Spot: %{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
            secondary_y=True,
        )

    fig.add_trace(
        go.Scatter(
            x=sampled["timestamp"],
            y=sampled["_dd_pct"],
            name="Drawdown (%)",
            fill="tozeroy",
            fillcolor="rgba(220,38,38,0.22)",
            line={"color": "#dc2626", "width": 1.2},
            hovertemplate="Drawdown: %{y:.2f}%<extra></extra>",
        ),
        row=2,
        col=1,
    )

    if not trades_df.empty:
        pnls = trades_df["net_pnl"].to_numpy(dtype=np.float64)
        colors = ["#16a34a" if val > 0.0 else "#dc2626" for val in pnls]
        customdata = np.column_stack(
            [
                trades_df["strategy_name"].astype(str) if "strategy_name" in trades_df.columns else np.full(len(trades_df), ""),
                trades_df["legs_summary"].astype(str) if "legs_summary" in trades_df.columns else np.full(len(trades_df), ""),
                trades_df["exit_reason"].astype(str) if "exit_reason" in trades_df.columns else np.full(len(trades_df), ""),
                trades_df["costs"].to_numpy(dtype=np.float64) if "costs" in trades_df.columns else np.zeros(len(trades_df)),
                trades_df["slippage"].to_numpy(dtype=np.float64) if "slippage" in trades_df.columns else np.zeros(len(trades_df)),
                trades_df["mae_pct"].to_numpy(dtype=np.float64) if "mae_pct" in trades_df.columns else np.zeros(len(trades_df)),
                trades_df["mfe_pct"].to_numpy(dtype=np.float64) if "mfe_pct" in trades_df.columns else np.zeros(len(trades_df)),
            ]
        )
        fig.add_trace(
            go.Bar(
                x=np.arange(1, len(pnls) + 1),
                y=pnls,
                name="Trade PnL",
                marker_color=colors,
                customdata=customdata,
                hovertemplate=(
                    "Trade #%{x} (%{customdata[0]})<br>"
                    "%{customdata[1]}<br>"
                    "Exit: %{customdata[2]}<br>"
                    "Net PnL: Rs %{y:+,.2f}<br>"
                    "Costs: Rs %{customdata[3]:,.2f} | Slip: Rs %{customdata[4]:,.2f}<br>"
                    "MAE: %{customdata[5]:.2f}% | MFE: %{customdata[6]:.2f}%<extra></extra>"
                ),
            ),
            row=3,
            col=1,
        )
    else:
        fig.add_annotation(
            text="No closed trades",
            xref="x3 domain",
            yref="y3 domain",
            x=0.5,
            y=0.5,
            showarrow=False,
        )

    fig.update_layout(
        title=title or "Backtest Performance",
        height=760,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
    )
    fig.update_yaxes(title_text="Equity (Rs)", row=1, col=1, secondary_y=False, gridcolor="rgba(127,127,127,0.18)")
    fig.update_yaxes(title_text="Spot", row=1, col=1, secondary_y=True, showgrid=False)
    fig.update_yaxes(title_text="DD (%)", row=2, col=1, gridcolor="rgba(127,127,127,0.18)")
    fig.update_yaxes(title_text="PnL (Rs)", row=3, col=1, gridcolor="rgba(127,127,127,0.18)")
    fig.update_xaxes(title_text="Trade #", row=3, col=1)

    if save_path is not None:
        out = Path(save_path)
        if out.suffix.lower() in (".html", ".htm"):
            fig.write_html(out)
        else:
            fig.write_image(out)
    if show:
        fig.show()
        return None
    return fig
