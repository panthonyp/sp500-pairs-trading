"""Verification step 1: draw every stock's price history so it can be inspected by eye.

For each asset with Yahoo prices (586), one chart:
  top    Adj Close (blue while in the S&P 500, gray outside; light blue band = membership) and
         split-only Close (thin dashed), log scale with plain dollar ticks ($10, $20, $50)
         markers, each labelled on the chart: orange triangle = real split, purple diamond = fractional
         "split" (spinoff booking), red X = anomaly flag with its hand-checked verdict
  bottom daily volume (200M style ticks)
Plus "contact sheets": 48 small charts per page, used to scan all 586 quickly.

Outputs: phase0/verification/results/stocks/<asset>.png, phase0/verification/results/contact_sheets/page_NN.png

  venv/bin/python phase0/verification/code/1_plot_every_stock.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))  # phase0/code, for config.py
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))          # project root, for shared/
from config import EVENTS, PANEL, PRICES, UNIVERSE, VERIFY  # noqa: E402
from shared.plot import compact, dollars, no_sci  # noqa: E402
OUT = VERIFY
(OUT / "stocks").mkdir(parents=True, exist_ok=True)
(OUT / "contact_sheets").mkdir(parents=True, exist_ok=True)

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, PURPLE, RED = "#2a78d6", "#eb6834", "#7a5bd6", "#c83a3a"
BAND, OUT_GRAY = "#eaf2fc", "#a3a198"      # membership band, line colour outside the index
SPLIT_RATIOS = [1.25, 1.5, 2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 50]
FLAG_TEXT = {"big_move": "{v:+.0%} in one day", "split_day_move": "{v:+.0%} on a split day",
             "split_like_move": "{v:+.0%} split-like move", "volume_gap": "{v:.0f}-day volume gap",
             "price_gap": "{v:.0f}-day price gap", "stale_price": "stale price"}
VERDICT_TEXT = {"real": "real move", "corporate_action": "corporate action", "artifact": "data artifact",
                "data_error": "data error"}


def is_real_split(r):
    return any(abs(r - k) < 1e-3 or abs(r - 1 / k) < 1e-3 for k in SPLIT_RATIOS)


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def load():
    adj = pd.read_parquet(PANEL / "adj_close.parquet")
    close = pd.read_parquet(PANEL / "close.parquet")
    vol = pd.read_parquet(PANEL / "volume.parquet")
    mem = pd.read_parquet(PANEL / "in_index.parquet")
    rv = pd.read_csv(UNIVERSE / "identity_review.csv")
    sym = rv[rv.status.isin(["OK", "PARTIAL"])].groupby("asset_id").yahoo_symbol.first()
    names = rv.sort_values("start").groupby("asset_id").wiki_name.last()
    fl = pd.read_csv(EVENTS / "flags_reviewed.csv", parse_dates=["date"])
    fl = fl[fl.in_index]
    assets = [a for a in adj.columns if adj[a].notna().any()]
    return adj, close, vol, mem, sym, names, fl, assets


def splits_for(symbol, idx):
    s = pd.read_parquet(PRICES / f"{symbol}.parquet", columns=["Stock Splits"])["Stock Splits"]
    s = s[(s > 0) & s.index.isin(idx)]
    return s


def member_spans(m):
    """Runs of consecutive days in the index -> [(first day, last day), ...]."""
    spans, start, prev = [], None, None
    for d, inside in zip(m.index, m.values):
        if inside and start is None:
            start = d
        elif not inside and start is not None:
            spans.append((start, prev))
            start = None
        prev = d
    if start is not None:
        spans.append((start, prev))
    return spans


def split_label(r):
    if is_real_split(r):
        return f"{r:g}-for-1 split" if r >= 1 else f"1-for-{1 / r:g} reverse split"
    return f"spinoff booking ×{r:.3f}"


def flag_label(r):
    what = FLAG_TEXT.get(r.check, r.check.replace("_", " "))
    try:
        what = what.format(v=float(r.value))
    except (TypeError, ValueError):
        what = r.check.replace("_", " ")
    verdict = r.verdict if isinstance(r.verdict, str) else ""
    return what + (f" · checked: {VERDICT_TEXT.get(verdict, verdict.replace('_', ' '))}" if verdict else "")


def one_chart(a, adj, close, vol, mem, sym, names, fl):
    s, c, v, m = adj[a], close[a], vol[a], mem[a]
    sp = splits_for(sym[a], s.index)
    fig = plt.figure(figsize=(10, 5.6), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 1, height_ratios=[3.3, 1], hspace=0.07, left=0.085, right=0.985, top=0.80, bottom=0.075)
    ax = fig.add_subplot(gs[0])
    axv = fig.add_subplot(gs[1], sharex=ax)
    style(ax), style(axv)
    for lo, hi in member_spans(m):
        for x in (ax, axv):
            x.axvspan(lo, hi, color=BAND, lw=0, zorder=0)
    ax.plot(c.index, c, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=2)
    ax.plot(s.index, s.where(~m), color=OUT_GRAY, lw=1.2, zorder=3)
    ax.plot(s.index, s.where(m), color=BLUE, lw=1.5, zorder=4)
    if (s > 0).any():
        ax.set_yscale("log")
    kinds, notes = set(), []
    for d, r in sp.items():
        y = s.get(d, np.nan)
        if np.isnan(y):
            continue
        real = is_real_split(r)
        kinds.add("split" if real else "spinoff")
        ax.scatter([d], [y], marker="^" if real else "D", s=44, color=ORANGE if real else PURPLE, zorder=6,
                   edgecolor=SURFACE, linewidth=1)
        notes.append((d, y, split_label(r), ORANGE if real else PURPLE))
    for r in fl[fl.asset_id.astype(str).str.split(",").map(lambda x: a in x)].itertuples():
        d = r.date
        if d in s.index and not np.isnan(s[d]):
            kinds.add("flag")
            ax.scatter([d], [s[d]], marker="X", s=50, color=RED, zorder=7, edgecolor=SURFACE, linewidth=0.8)
            notes.append((d, s[d], flag_label(r), RED))
    # labels of events less than ~8 months apart are stacked upwards so they never overlap;
    # labels near the left/right edge are aligned inwards so they are never cut off
    t0, span = s.index[0], (s.index[-1] - s.index[0]).days
    level, top, last = 0, 0, None
    for d, y, text, col in sorted(notes, key=lambda n: n[0]):
        level = level + 1 if last is not None and (d - last).days < 240 else 0
        top, last = max(top, level), d
        frac = (d - t0).days / span
        ha = "right" if frac > 0.82 else ("left" if frac < 0.15 else "center")
        ax.annotate(text, (d, y), textcoords="offset points", xytext=(0, 11 + 13 * level), ha=ha,
                    fontsize=7.5, color=col, zorder=8,
                    bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.9),
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.6) if level else None)
    if notes and ax.get_yscale() == "log":           # headroom so stacked labels stay inside the chart
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi * (hi / lo) ** (0.12 + 0.06 * min(top, 4)))
    no_sci(ax, "y", fmt=dollars)
    ax.set_ylabel("Price (USD, log scale)", color=INK2, fontsize=8.5)
    ax.tick_params(labelbottom=False)
    axv.bar(v.index, v.fillna(0), width=1.0, color=AXIS, zorder=2)
    axv.yaxis.set_major_locator(MaxNLocator(3))
    axv.yaxis.set_major_formatter(FuncFormatter(compact))
    axv.set_ylabel("Volume", color=INK2, fontsize=8.5)
    axv.set_xlim(s.index[0], s.index[-1])

    name = names.get(a, "")
    name = name if isinstance(name, str) else ""
    fig.text(0.085, 0.965, f"{a}  ·  {name}" if name else a, fontsize=13, fontweight="bold", color=INK,
             ha="left", va="top")
    fig.text(0.085, 0.912, f"Yahoo symbol {sym[a]}  ·  in the S&P 500 on {int(m.sum()):,} of {len(m):,} "
             f"trading days (light blue band)  ·  daily, Aug 2016 – Jul 2026", fontsize=8.5, color=INK2,
             ha="left", va="top")
    handles = [Line2D([], [], color=BLUE, lw=1.6, label="Adj Close, in the S&P 500"),
               Line2D([], [], color=OUT_GRAY, lw=1.3, label="Adj Close, outside"),
               Line2D([], [], color=MUTED, lw=0.9, ls=(0, (3, 2)), label="Close, split-adjusted only")]
    if "split" in kinds:
        handles.append(Line2D([], [], color=ORANGE, marker="^", ls="none", markersize=6.5, label="split"))
    if "spinoff" in kinds:
        handles.append(Line2D([], [], color=PURPLE, marker="D", ls="none", markersize=5.5, label="spinoff booking"))
    if "flag" in kinds:
        handles.append(Line2D([], [], color=RED, marker="X", ls="none", markersize=6.5, label="anomaly flag"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.08, 0.875), ncol=len(handles), frameon=False,
               fontsize=7.8, labelcolor=INK2, handlelength=1.8, columnspacing=1.3)
    fig.savefig(OUT / "stocks" / f"{a}.png", dpi=100, facecolor=SURFACE)
    plt.close(fig)
    return sp


def contact_sheets(adj, mem, sym, assets, split_marks, per_page=48, cols=6):
    pages = [assets[i:i + per_page] for i in range(0, len(assets), per_page)]
    for p, chunk in enumerate(pages, 1):
        rows = int(np.ceil(len(chunk) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 1.55), facecolor=SURFACE)
        for ax in np.ravel(axes):
            ax.set_visible(False)
        for ax, a in zip(np.ravel(axes), chunk):
            ax.set_visible(True)
            s, m = adj[a], mem[a]
            ax.set_facecolor(SURFACE)
            ax.plot(s.index, s.where(~m), color=MUTED, lw=0.7)
            ax.plot(s.index, s.where(m), color=BLUE, lw=0.8)
            if (s > 0).any():
                ax.set_yscale("log")
            for d, r in split_marks.get(a, {}).items():
                if d in s.index and not np.isnan(s[d]):
                    ax.axvline(d, color=ORANGE if is_real_split(r) else PURPLE, lw=0.6, alpha=0.8)
            ax.set_title(a, fontsize=7.5, color=INK, loc="left", pad=2)
            ax.set_xticks([]), ax.set_yticks([]), ax.minorticks_off()
            for sp_ in ax.spines.values():
                sp_.set_color(GRID)
        fig.suptitle(f"Adj Close, Aug 2016 – Jul 2026, log scale · blue = in S&P 500 · orange line = split, "
                     f"purple = spinoff booking · page {p}/{len(pages)}", color=INK, fontsize=10, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(OUT / "contact_sheets" / f"page_{p:02d}.png", dpi=100, facecolor=SURFACE)
        plt.close(fig)
    return len(pages)


def main():
    adj, close, vol, mem, sym, names, fl, assets = load()
    only = sys.argv[1:]
    marks = {}
    for i, a in enumerate(assets):
        if only and a not in only:
            continue
        marks[a] = one_chart(a, adj, close, vol, mem, sym, names, fl).to_dict()
    if not only:
        n = contact_sheets(adj, mem, sym, assets, marks)
        print(f"{len(assets)} stock charts -> {OUT / 'stocks'}; {n} contact sheets -> {OUT / 'contact_sheets'}")


if __name__ == "__main__":
    main()
