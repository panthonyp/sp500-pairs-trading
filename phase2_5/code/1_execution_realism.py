"""Phase 2.5: execution realism and turnover control (spec Phase 2.5). Added one step at a time to see the effect of each.

A  Phase 2 basic version: 2 bp per unit traded, no borrow fee, open at |Z|>=2, close on crossing 0, all pairs
B  + four-fill cost model: open = buy A, sell B; close = sell A, buy B; 8 bp per round trip in total (4 bp per unit traded)
   + borrow fee: 0.5% a year on the short leg (S&P 500 stocks are easy to borrow), charged daily
C  + Ornstein-Uhlenbeck half-life filter: keep only pairs whose formation-period spread half-life is 2 to 45 trading days
   (< 2 days is mostly noise; > 45 days ties up capital too long)
D  + asymmetric thresholds: open at |Z|>=2.0, close once back to |Z|<=0.5 (a "dead band" that avoids trading in and out around the mean)
   + cooldown: a pair cannot reopen within 5 trading days of closing
D is the final Phase 2.5 configuration; Phase 3 tunes on top of it. Costs and borrow fees are fixed and never tuned (spec Phase 3).

Outputs: phase2_5/results/comparison.csv, yearly_D.csv, trades_D.csv, daily_returns.csv, half_life_filter.csv
      phase2_5/figures/equity_curves.png, half_life_hist.png

  venv/bin/python phase2_5/code/1_execution_realism.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.data import phase_dirs  # noqa: E402
from shared.engine import Rules, metrics, walk_forward, yearly  # noqa: E402
from shared.plot import BLUE, GRAY, GREEN, ORANGE, PURPLE, style  # noqa: E402

RES, FIG = phase_dirs("phase2_5")
SEL = Path(__file__).resolve().parents[2] / "phase1" / "results" / "pairs_selected.csv"

COST_BPS = 4.0          # 4 bp per unit traded -> about 8 bp per round trip (open + close): the spec's 7-8 bp
BORROW = 0.005          # borrow fee 0.5% a year
HL_MIN, HL_MAX = 2, 45  # half-life filter (trading days)

A = Rules(entry=2.0, exit=0.0, lookback=60, cost_bps=2.0, label="A  Phase 2 basic")
B = A.but(cost_bps=COST_BPS, borrow_annual=BORROW, label="B  + 8 bp round trip + 0.5% borrow")
D_RULES = B.but(exit=0.5, cooldown=5, label="D  + exit band 0.5 + 5-day cooldown")
FINAL = D_RULES     # final Phase 2.5 rules (used by Phases 3/4)


def hl_filter(pairs):
    return pairs[(pairs.half_life >= HL_MIN) & (pairs.half_life <= HL_MAX)]


def main():
    pairs = pd.read_csv(SEL)
    kept = hl_filter(pairs)
    runs = [(A, pairs), (B, pairs), (B.but(label="C  + half-life 2-45 days"), kept), (D_RULES, kept)]
    rows, curves = [], {}
    for r, p in runs:
        out = walk_forward(p, r)
        m = metrics(out["daily"], out["trades"])
        per = out["periods"]
        # per.cost / per.borrow are already in portfolio-return units (weighted sum over pairs); adding them gives the total % paid over 9 years
        m.update(version=r.label, pairs_per_period=round(per.pairs.mean(), 1),
                 cost_paid_pct=round(100 * per.cost.sum(), 2), borrow_paid_pct=round(100 * per.borrow.sum(), 2))
        rows.append(m)
        curves[r.label] = out["daily"]
        if r is D_RULES:
            out["daily"].rename("ret").to_csv(RES / "daily_returns.csv")
            out["trades"].to_csv(RES / "trades_D.csv", index=False)
            yearly(out["daily"]).to_csv(RES / "yearly_D.csv")
            per.to_csv(RES / "periods_D.csv", index=False)
    comp = pd.DataFrame(rows).set_index("version")
    comp.to_csv(RES / "comparison.csv")
    print(comp.to_string())

    hl = pairs.half_life.replace(np.inf, np.nan)
    filt = pd.DataFrame([dict(selected_pairs=len(pairs), kept_2_to_45=len(kept),
                              removed_under_2=int((pairs.half_life < HL_MIN).sum()),
                              removed_over_45=int((pairs.half_life > HL_MAX).sum()),
                              median_half_life=round(hl.median(), 1))])
    filt.to_csv(RES / "half_life_filter.csv", index=False)
    print(filt.to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 4), facecolor="white")
    style(ax)
    ax.hist(hl.clip(upper=120).dropna(), bins=60, color=BLUE)
    for v in (HL_MIN, HL_MAX):
        ax.axvline(v, color=ORANGE, ls="--", lw=1.5)
    ax.set_xlabel("half-life of the formation-window spread (trading days; >120 shown at 120)")
    ax.set_title(f"Half-lives of all {len(pairs):,} selected pairs; the filter keeps {len(kept):,} between the dashed lines",
                 loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "half_life_hist.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.5), facecolor="white")
    style(ax)
    # When the half-life filter removes no pairs, C and B are identical and C would hide B completely.
    # So B is drawn as a thick translucent orange line underneath and C as a thin dashed line on top, so both are visible.
    line_styles = [dict(color=GRAY, lw=1.1), dict(color=ORANGE, lw=3.4, alpha=0.5),
                   dict(color=PURPLE, lw=1.1, ls=(0, (4, 2))), dict(color=BLUE, lw=1.6)]
    for k, ((lab, d), st) in enumerate(zip(curves.items(), line_styles)):
        if k == 2 and len(kept) == len(pairs):
            lab += "  (removes no pairs, so identical to B)"
        ax.plot(d.index, (1 + d).cumprod(), label=lab, **st)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Growth of $1, walk-forward, each step of Phase 2.5 added in turn", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "equity_curves.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
