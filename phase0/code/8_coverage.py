"""Step 5: build the price panel, measure coverage, and draw the coverage charts.

Panel (phase0/data/final_panel/, one column per asset, one row per trading day):
  adj_close.parquet, close.parquet, volume.parquet   prices aligned on the NYSE calendar
  in_index.parquet                                   True on days the asset was a member
  spinoff_day.parquet                                True on a parent's spinoff ex-date: drop that
                                                     day's return (even a correct adjustment is only
                                                     good to a few %) and end pairs there (PDF rule)
Yahoo's adjustment is corrected where verification found it wrong (phase0/hand_checked/price_corrections.csv:
two missed spinoffs, one too-small factor, one double booking); phase0/data/yahoo_prices/ stays as downloaded.
Gaps of up to 3 trading days *inside* a series are forward-filled (the PDF's rule);
nothing is filled before a stock's first price or after its last one, and nothing
is filled for a series that came from the wrong company.

Coverage:
  phase0/data/universe/tradability.csv   per asset: member days, days with a price, share
                                  missing, tradable flag (>= 95% of member days priced)
  phase0/figures/coverage_heatmap.png    missing-data heatmap, asset x month
  phase0/figures/coverage_over_time.png  members vs members with prices, by month
  phase0/figures/flagged_series/*.png    price plots of the assets with in-index flags, each flag
                                         labelled with its move and the hand-checked verdict

  venv/bin/python phase0/code/8_coverage.py
  venv/bin/python phase0/code/8_coverage.py --plots-only   # redraw flagged_series/ from final_panel/, writes no data
"""
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

from config import PANEL, DATA, END, EVENTS, FIGURES, PRICES, HAND, START, UNIVERSE

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # project root, for shared/
from shared.plot import dollars, no_sci  # noqa: E402

W0, W1 = pd.Timestamp(START), pd.Timestamp(END)
PANEL.mkdir(exist_ok=True)
FILL_LIMIT = 3
TRADABLE = 0.95

# chart tokens (reference palette, light mode)
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
SEQ = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
       "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def build_panel():
    rv = pd.read_csv(UNIVERSE / "identity_review.csv", parse_dates=["start", "end"])
    cal = pd.read_parquet(PRICES / "AAPL.parquet", columns=["Close"]).index
    cal = cal[(cal >= W0) & (cal < W1)]
    assets = rv.groupby("asset_id")
    usable = rv[rv.status.isin(["OK", "PARTIAL"])]

    member = pd.DataFrame(False, index=cal, columns=sorted(rv.asset_id.unique()))
    for r in rv.itertuples():
        member.loc[(cal >= r.start) & ((cal < r.end) if pd.notna(r.end) else True), r.asset_id] = True

    # When two assets share one Yahoo series (DD: E.I. du Pont until 2017-09-01, then
    # DowDuPont/DuPont), each asset only gets the part of the series that is its own
    # company, so the panel never holds two identical columns (a fake perfect pair).
    span = rv.groupby("asset_id").agg(first=("start", "min"), last=("end", "max"))
    valid = {}
    for sym, g in usable.groupby("yahoo_symbol"):
        owners = span.loc[g.asset_id.unique()].sort_values("first")
        for k, a in enumerate(owners.index):
            lo = owners["first"].iloc[k] if k > 0 else pd.Timestamp.min
            hi = owners["first"].iloc[k + 1] if k + 1 < len(owners) else pd.Timestamp.max
            valid[a] = (lo, hi)

    fixes = pd.read_csv(HAND / "price_corrections.csv", comment="#", parse_dates=["date"])
    cols = {"Adj Close": {}, "Close": {}, "Volume": {}}
    for asset, g in usable.groupby("asset_id"):
        sym = g.yahoo_symbol.iloc[0]
        df = pd.read_parquet(PRICES / f"{sym}.parquet").reindex(cal)
        for fx in fixes[fixes.yahoo_symbol == sym].itertuples():
            df.loc[df.index < fx.date, fx.columns.split("|")] /= fx.divide_history_by
        lo, hi = valid[asset]
        df.loc[(df.index < lo) | (df.index >= hi)] = np.nan
        for c in cols:
            cols[c][asset] = df[c]
    raw = {c: pd.DataFrame(v, index=cal).reindex(columns=member.columns) for c, v in cols.items()}
    return rv, cal, member, raw


def main():
    rv, cal, member, raw = build_panel()
    adj_raw = raw["Adj Close"]

    filled = {c: (df.ffill(limit=FILL_LIMIT, limit_area="inside") if c != "Volume" else df)
              for c, df in raw.items()}
    filled["Adj Close"].to_parquet(PANEL / "adj_close.parquet")
    filled["Close"].to_parquet(PANEL / "close.parquet")
    filled["Volume"].to_parquet(PANEL / "volume.parquet")
    member.to_parquet(PANEL / "in_index.parquet")

    # spinoff ex-dates of each parent (first trading day on or after the date); exchange offers
    # have no ex-date and no price drop, so they are not marked
    so = pd.read_csv(EVENTS / "spinoffs.csv", parse_dates=["date"])
    so = so[(so.kind == "spinoff") & so.parent_asset.isin(member.columns)]
    spin = pd.DataFrame(False, index=cal, columns=member.columns)
    for r in so.itertuples():
        i = cal.searchsorted(r.date)
        if i < len(cal):
            spin.iloc[i, spin.columns.get_loc(r.parent_asset)] = True
    spin.to_parquet(PANEL / "spinoff_day.parquet")

    # ---- tradability (on raw, unfilled prices)
    have = adj_raw.notna() & member
    filled_have = filled["Adj Close"].notna() & member
    first_name = rv.sort_values("start").groupby("asset_id").agg(
        tickers=("ticker", lambda s: "/".join(dict.fromkeys(s))), name=("wiki_name", "last"),
        status=("status", lambda s: ",".join(sorted(set(s)))))
    tr = pd.DataFrame({"member_days": member.sum(), "priced_days": have.sum(),
                       "priced_days_after_fill": filled_have.sum()})
    tr["missing_share"] = (1 - tr.priced_days / tr.member_days).round(4)
    tr["tradable"] = (tr.priced_days_after_fill / tr.member_days) >= TRADABLE
    tr = first_name.join(tr)
    tr.to_csv(UNIVERSE / "tradability.csv")

    # ---- heatmap: share of member days with no price, per asset per month
    months = cal.to_period("M")
    md = member.groupby(months).sum()
    hd = have.groupby(months).sum()
    miss = (1 - hd / md).where(md > 0)                       # NaN = not a member that month
    order = member.idxmax().sort_values().index              # by first membership date
    miss = miss[order].T

    fig, ax = plt.subplots(figsize=(11, 13), facecolor=SURFACE)
    cmap = ListedColormap(SEQ)
    cmap.set_bad(SURFACE)
    im = ax.imshow(np.ma.masked_invalid(miss.values.astype(float)), aspect="auto",
                   cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    xt = [i for i, p in enumerate(miss.columns) if p.month == 1]
    ax.set_xticks(xt, [str(miss.columns[i].year) for i in xt])
    ax.set_yticks([])
    ax.set_ylabel(f"{len(miss)} assets, ordered by when they joined the index", color=INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=MUTED, labelcolor=INK2)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Share of member days with no price", color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, labelcolor=INK2)
    n_bad = int((tr.missing_share > 1 - TRADABLE).sum())
    ax.set_title(f"S&P 500 price coverage, Aug 2016 – Jul 2026 · {n_bad} of {len(tr)} assets miss "
                 f">{1 - TRADABLE:.0%} of member days · blank = not in the index", color=INK, loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "coverage_heatmap.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

    # ---- members vs members with a price, by month (average over the month's days)
    n_mem = member.sum(axis=1).groupby(months).mean()
    n_have = have.sum(axis=1).groupby(months).mean()
    x = n_mem.index.to_timestamp()
    fig, ax = plt.subplots(figsize=(10, 4.2), facecolor=SURFACE)
    style(ax)
    ax.plot(x, n_mem.values, color=BLUE, lw=2)
    ax.plot(x, n_have.values, color=ORANGE, lw=2)
    ax.text(x[-1], n_mem.values[-1] + 4, " Members", color=INK2, fontsize=9, ha="right", va="bottom")
    ax.text(x[0], n_have.values[0] - 6, f"Members with Yahoo prices ({n_have.values[0]:.0f} in Aug 2016)",
            color=INK2, fontsize=9, ha="left", va="top")
    ax.set_ylim(min(n_have.min(), 380) - 10, 515)
    ax.set_ylabel("Companies", color=INK2)
    ax.set_title("Yahoo is missing the companies that left the index; the gap is widest in early years",
                 color=INK, loc="left", fontsize=11)
    ax.legend(["Members", "Members with Yahoo prices"], frameon=False, loc="lower right", labelcolor=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "coverage_over_time.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    pd.DataFrame({"members": n_mem, "members_with_prices": n_have}).round(1).to_csv(UNIVERSE / "coverage_by_month.csv")

    # ---- price plots for assets with flags while in the index
    out = plot_flagged(filled["Adj Close"], member, rv)

    print(f"panel: {len(cal)} days x {member.shape[1]} assets -> {PANEL}")
    print(f"spinoff days marked: {int(spin.values.sum())} (on {int(spin.any().sum())} assets)")
    print(f"assets with any price: {(have.sum() > 0).sum()}  tradable (>= {TRADABLE:.0%} of member days priced): {int(tr.tradable.sum())}")
    print(f"member-days priced: {have.values.sum() / member.values.sum():.1%}")
    print(f"members with prices, Aug 2016: {n_have.iloc[0]:.0f}/{n_mem.iloc[0]:.0f}   "
          f"Jul 2026: {n_have.iloc[-1]:.0f}/{n_mem.iloc[-1]:.0f}")
    print(f"flag plots: {len(list(out.glob('*.png')))} in {out}")


FLAG_TEXT = {"big_move": "{v:+.0%} in one day", "split_day_move": "{v:+.0%} on a split day",
             "split_like_move": "{v:+.0%} split-like move", "volume_gap": "volume missing for {v:.0f} days",
             "price_gap": "prices missing for {v:.0f} days", "stale_price": "stale price"}
VERDICT_TEXT = {"real": "Checked by hand: a real move", "corporate_action": "Checked by hand: a corporate action",
                "artifact": "Checked by hand: a data artifact", "data_error": "Checked by hand: a data error"}
BAND, OUT_GRAY = "#eaf2fc", "#a3a198"


def _spans(m):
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


def _short(text, width=78, lines=2):
    """Wrap a hand-written explanation to at most `lines` lines of `width` characters."""
    out = textwrap.wrap(str(text) if isinstance(text, str) else "", width)
    if len(out) > lines:
        out = out[:lines]
        out[-1] = out[-1][:width - 1].rsplit(" ", 1)[0] + "…"
    return "\n".join(out)


def plot_flagged(adj, member, rv):
    """One price chart per asset that was flagged while in the index (phase0/figures/flagged_series/)."""
    fl_path = EVENTS / "flags_reviewed.csv" if (EVENTS / "flags_reviewed.csv").exists() else EVENTS / "flags.csv"
    fl = pd.read_csv(fl_path, parse_dates=["date"])
    fl = fl[fl.in_index & fl.check.isin(["big_move", "split_not_adjusted", "split_like_move", "split_day_move",
                                          "volume_gap", "price_gap", "adj_factor_jump", "stale_price"])]
    names = rv.sort_values("start").groupby("asset_id").wiki_name.last()
    out = FIGURES / "flagged_series"
    out.mkdir(exist_ok=True)
    for asset, g in fl.groupby("asset_id"):
        if asset not in adj:
            continue
        s, m = adj[asset], member[asset]
        fig, ax = plt.subplots(figsize=(10, 4.4), facecolor=SURFACE)
        fig.subplots_adjust(left=0.08, right=0.985, top=0.74, bottom=0.09)
        style(ax)
        for lo, hi in _spans(m):
            ax.axvspan(lo, hi, color=BAND, lw=0, zorder=0)
        ax.plot(s.index, s.where(~m), color=OUT_GRAY, lw=1.2, zorder=3)
        ax.plot(s.index, s.where(m), color=BLUE, lw=1.6, zorder=4)
        if (s > 0).any():
            ax.set_yscale("log")
        for r in g.itertuples():
            ax.axvline(r.date, color=ORANGE, lw=1, ls=(0, (4, 3)), zorder=2)
            y = s.get(r.date, np.nan)
            if not np.isnan(y):
                ax.scatter([r.date], [y], s=46, color=ORANGE, edgecolor=SURFACE, linewidth=1.2, zorder=6)
            what = FLAG_TEXT.get(r.check, r.check.replace("_", " "))
            try:
                what = what.format(v=float(r.value))
            except (TypeError, ValueError):
                pass
            verdict = VERDICT_TEXT.get(r.verdict, "") if isinstance(r.verdict, str) else ""
            right = r.date > s.index[len(s) // 2]
            note = f"{r.date:%d %b %Y}: {what}" + (f"\n{verdict}:\n{_short(r.explanation)}" if verdict else "")
            ax.annotate(note,
                        xy=(r.date, 0.97), xycoords=("data", "axes fraction"), xytext=(-8 if right else 8, 0),
                        textcoords="offset points", ha="right" if right else "left", va="top", fontsize=8,
                        color=INK, linespacing=1.4, zorder=8,
                        bbox=dict(boxstyle="round,pad=0.45", fc="white", ec=ORANGE, lw=0.8))
        lo, hi = ax.get_ylim()                       # headroom above the prices for the note box
        ax.set_ylim(lo, hi * (hi / lo) ** 0.5 if ax.get_yscale() == "log" else hi + 0.5 * (hi - lo))
        no_sci(ax, "y", fmt=dollars)
        ax.set_ylabel("Adjusted close (USD, log scale)", color=INK2, fontsize=8.5)
        ax.set_xlim(s.index[0], s.index[-1])
        name = names.get(asset, "")
        name = name if isinstance(name, str) else ""
        fig.text(0.08, 0.965, f"{asset}  ·  {name}" if name else asset, fontsize=13, fontweight="bold",
                 color=INK, ha="left", va="top")
        fig.text(0.08, 0.905, "Flagged while in the S&P 500 and checked by hand  ·  daily, Aug 2016 – Jul 2026",
                 fontsize=8.5, color=INK2, ha="left", va="top")
        handles = [Line2D([], [], color=BLUE, lw=1.7, label="Adjusted close, in the S&P 500 (light blue band)"),
                   Line2D([], [], color=OUT_GRAY, lw=1.3, label="outside the index"),
                   Line2D([], [], color=ORANGE, lw=1, ls=(0, (4, 3)), marker="o", markersize=5, label="flagged day")]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.075, 0.865), ncol=3, frameon=False,
                   fontsize=8, labelcolor=INK2, handlelength=2.2, columnspacing=1.6)
        fig.savefig(out / f"{asset}.png", dpi=120, facecolor=SURFACE)
        plt.close(fig)
    return out


def plots_only():
    """Redraw flagged_series/ from the saved panel without rebuilding (or rewriting) any data."""
    adj = pd.read_parquet(PANEL / "adj_close.parquet")
    member = pd.read_parquet(PANEL / "in_index.parquet")
    rv = pd.read_csv(UNIVERSE / "identity_review.csv", parse_dates=["start", "end"])
    out = plot_flagged(adj, member, rv)
    print(f"flag plots: {len(list(out.glob('*.png')))} in {out}")


if __name__ == "__main__":
    plots_only() if "--plots-only" in sys.argv else main()
