"""Plotly charts. Palette: dataviz reference slots 1-3 (validated all-pairs for colour-vision deficiency, in light
mode on #ffffff and in dark mode on #191919); status colours are reserved for good/bad thresholds and always paired
with a text label. Every chart reads the current mode when it is built, so the Dark mode toggle restyles it."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

LIGHT = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "good": "#0aac23", "critical": "#dc3c3d",
         "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2", "gray": "#9c9c9c",
         "surface": "#ffffff", "seq": [[0, "#eef5fd"], [0.5, "#7fb3ee"], [1, "#0b4fa1"]]}
# dark steps of the same hues (not an automatic flip); low values recede toward the dark surface
DARK = {"blue": "#338ced", "orange": "#e76624", "aqua": "#00a888", "good": "#0aac23", "critical": "#dc3c3d",
        "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030", "axis": "#474747", "gray": "#6b6b6b",
        "surface": "#191919", "seq": [[0, "#1d2a3a"], [0.5, "#2370cd"], [1, "#9dc8f7"]]}
CONFIG = {"displayModeBar": False, "responsive": True}


def pal() -> dict:
    return DARK if st.session_state.get("dark_mode") else LIGHT


def _layout(fig: go.Figure, title: str, height: int = 320, xtitle: str = "", ytitle: str = "") -> go.Figure:
    p = pal()
    fig.update_layout(title={"text": title, "font": {"size": 15, "color": p["ink"]}}, height=height,
                      paper_bgcolor=p["surface"], plot_bgcolor=p["surface"], font={"color": p["ink"], "size": 13},
                      margin={"l": 10, "r": 10, "t": 50, "b": 10},
                      hoverlabel={"bgcolor": p["surface"], "font": {"color": p["ink"]}},
                      legend={"orientation": "h", "y": -0.18, "font": {"color": p["ink2"]}}, bargap=0.25)
    for axis in (fig.update_xaxes, fig.update_yaxes):
        axis(gridcolor=p["grid"], linecolor=p["axis"], zerolinecolor=p["axis"], title_font_color=p["ink2"],
             tickfont_color=p["ink2"], automargin=True)
    fig.update_xaxes(title=xtitle)
    fig.update_yaxes(title=ytitle)
    return fig


def profit_histogram(samples, title: str = "Simulated profit of this plan") -> go.Figure:
    p = pal()
    v = np.asarray(samples, float)
    fig = go.Figure(go.Histogram(x=v, nbinsx=40, marker={"color": p["blue"], "line": {"color": p["surface"], "width": 2}},
                                 hovertemplate="profit %{x}<br>%{y} of " + f"{len(v):,} futures<extra></extra>",
                                 name="simulated futures"))
    p05, mean = float(np.quantile(v, 0.05)), float(v.mean())
    # labels sit above the plot so they never cover bars; p05 is right-anchored, average left-anchored
    for x, text, color, dash, anchor, y in ((0, "break-even", p["critical"], "dash", "center", 1.12),
                                            (p05, f"bad case (5%) ${p05:,.0f}", p["ink2"], "dot", "right", 1.02),
                                            (mean, f"average ${mean:,.0f}", p["ink"], "solid", "left", 1.02)):
        fig.add_vline(x=x, line={"color": color, "width": 1 if dash == "dot" else 2, "dash": dash})
        fig.add_annotation(x=x, y=y, yref="paper", yanchor="bottom", xanchor=anchor, showarrow=False, text=text,
                           font={"color": p["ink"] if color == p["critical"] else color, "size": 12})
    _layout(fig, title, xtitle="profit over the planning window ($)", ytitle="number of simulated futures")
    return fig.update_layout(margin={"t": 90})


def compare_bars(rows: list[tuple[str, float, bool]], title: str) -> go.Figure:
    """rows: (label, value, highlight). Single measure, so one hue; highlight is the recommended plan."""
    p = pal()
    labels = [r[0] for r in rows]
    vals = [r[1] if r[1] == r[1] else 0 for r in rows]
    colors = [p["blue"] if r[2] else p["gray"] for r in rows]
    text = [f"${v:,.0f}" if r[1] == r[1] else "not possible" for v, r in zip(vals, rows)]
    fig = go.Figure(go.Bar(y=labels, x=vals, orientation="h", marker={"color": colors}, text=text,
                           textposition="outside", textfont={"color": p["ink"]}, cliponaxis=False,
                           hovertemplate="%{y}: %{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[min(0, min(vals)) * 1.25, max(max(vals), 1) * 1.25])  # room for outside labels
    return _layout(fig, title, height=90 + 46 * len(rows), xtitle="expected profit ($)")


def cost_ranges(rows: list[dict], title: str = "Job cost: owner's estimate vs Lylith prediction") -> go.Figure:
    """rows: name, estimate, mean, q05, q95."""
    p = pal()
    names = [r["name"] for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[r["mean"] for r in rows], y=names, mode="markers", name="Lylith prediction (90% range)",
        marker={"color": p["blue"], "size": 10, "line": {"color": p["surface"], "width": 2}},
        error_x={"type": "data", "symmetric": False, "color": p["blue"], "thickness": 2,
                 "array": [r["q95"] - r["mean"] for r in rows], "arrayminus": [r["mean"] - r["q05"] for r in rows]},
        hovertemplate="%{y}<br>predicted $%{x:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=[r["estimate"] for r in rows], y=names, mode="markers", name="owner's estimate",
        marker={"color": p["orange"], "size": 10, "symbol": "diamond", "line": {"color": p["surface"], "width": 2}},
        hovertemplate="%{y}<br>owner estimate $%{x:,.0f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, title, height=110 + 34 * len(rows), xtitle="cost of doing the job ($)")


def tornado(rows: list[dict], base: float, title: str = "What moves the result most") -> go.Figure:
    p = pal()
    names = {"cost_multiplier": "job costs", "shared_cost_multiplier": "trip / kitchen costs",
             "demand_multiplier": "walk-in demand", "cancel_prob_add": "cancellations"}
    ys = [f"{names.get(r['lever'], r['lever'])} ({r['low']} → {r['high']})" for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=ys, x=[r["value_at_low"] - base for r in rows], base=base, orientation="h",
                         name="lever at its low end", marker={"color": p["orange"]},
                         hovertemplate="%{y}<br>low end: $%{x:,.0f} change<extra></extra>"))
    fig.add_trace(go.Bar(y=ys, x=[r["value_at_high"] - base for r in rows], base=base, orientation="h",
                         name="lever at its high end", marker={"color": p["blue"]},
                         hovertemplate="%{y}<br>high end: $%{x:,.0f} change<extra></extra>"))
    fig.add_vline(x=base, line={"color": p["ink"], "width": 1},
                  annotation={"text": f"now ${base:,.0f}", "font": {"color": p["ink"]}})
    fig.update_layout(barmode="overlay")
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, title, height=120 + 50 * len(rows), xtitle="expected profit ($)")


def win_rates(channels: dict, title: str = "Quote win rate by inquiry channel") -> go.Figure:
    p = pal()
    names = [c.replace("_", " ") for c in channels]
    v = list(channels.values())
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[c["rate"] for c in v], y=names, mode="markers", name="Lylith estimate (90% range)",
        marker={"color": p["blue"], "size": 10, "line": {"color": p["surface"], "width": 2}},
        error_x={"type": "data", "symmetric": False, "color": p["blue"], "thickness": 2,
                 "array": [c["upper"] - c["rate"] for c in v], "arrayminus": [c["rate"] - c["lower"] for c in v]},
        hovertemplate="%{y}: %{x:.0%}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=[c["raw"] if c["raw"] is not None else np.nan for c in v], y=names, mode="markers",
        name="raw share (spreadsheet)", marker={"color": p["orange"], "size": 10, "symbol": "diamond",
                                                "line": {"color": p["surface"], "width": 2}},
        hovertemplate="%{y}: raw %{x:.0%}<extra></extra>"))
    fig.update_xaxes(tickformat=".0%", range=[0, 1])
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, title, height=110 + 38 * len(names), xtitle="share of quotes accepted")


def capacity_heatmap(z, resources: list[str], days: list[str], title: str = "Capacity used by the plan") -> go.Figure:
    """Sequential single hue (near-surface -> strong blue) = share of capacity in use; text shows the number."""
    p = pal()
    z = np.asarray(z, float)
    text = [[f"{x:.0%}" for x in row] for row in z]
    fig = go.Figure(go.Heatmap(z=z, x=days, y=resources, zmin=0, zmax=1, text=text, texttemplate="%{text}",
                               colorscale=p["seq"], xgap=2, ygap=2,
                               colorbar={"title": {"text": "used", "font": {"color": p["ink2"]}}, "tickformat": ".0%",
                                         "tickfont": {"color": p["ink2"]}},
                               hovertemplate="%{y}, %{x}: %{text} used<extra></extra>"))
    return _layout(fig, title, height=120 + 44 * len(resources))
