"""Phase 2 step 2: walk-forward (rolling-window) backtest with the basic rules.

Each window: trade the pairs (with their alpha, beta) selected in the 1-year formation period for the next 3 months; then roll forward 3 months.
The universe and GICS groups use information as of the end of formation (point-in-time).
Basic rules (spec Phase 2): 60-day Z look-back, open at |Z|>=2, close when Z crosses 0, 2 bp per unit traded, no borrow fee.
Portfolio: each period splits capital equally across all selected pairs (committed capital).
Corporate events: spinoff, index removal, delisting -> forced exit at the previous day's close (see shared/engine.py), each logged in the trade records.

Outputs: phase2/results/
  daily_returns.csv   daily portfolio returns
  trades.csv          every trade (entry/exit dates, direction, entry Z, exit reason, return)
  periods.csv         per trading period: pairs, trades, return, costs
  metrics.csv         overall metrics; yearly.csv per year
  forced_exits.csv    forced exits counted by reason
figures/equity_curve.png

  venv/bin/python phase2/code/2_walk_forward.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.data import phase_dirs  # noqa: E402
from shared.engine import Rules, metrics, walk_forward, yearly  # noqa: E402
from shared.plot import BLUE, style  # noqa: E402

RES, FIG = phase_dirs("phase2")
SEL = Path(__file__).resolve().parents[2] / "phase1" / "results" / "pairs_selected.csv"
BASIC = Rules(entry=2.0, exit=0.0, lookback=60, cost_bps=2.0, borrow_annual=0.0, label="Phase 2 basic")


def main():
    pairs = pd.read_csv(SEL)
    out = walk_forward(pairs, BASIC)
    again = walk_forward(pairs, BASIC)
    same = out["daily"].equals(again["daily"])
    d, tr, per = out["daily"], out["trades"], out["periods"]
    m = metrics(d, tr)
    m.update(label=BASIC.label, avg_pairs_per_period=round(per.pairs.mean(), 1), rerun_identical=same)
    print(m)
    d.rename("ret").to_csv(RES / "daily_returns.csv")
    tr.to_csv(RES / "trades.csv", index=False)
    per.to_csv(RES / "periods.csv", index=False)
    pd.DataFrame([m]).to_csv(RES / "metrics.csv", index=False)
    y = yearly(d)
    y.to_csv(RES / "yearly.csv")
    fe = tr.reason.value_counts().rename_axis("reason").reset_index(name="trades")
    fe.to_csv(RES / "forced_exits.csv", index=False)
    print(y.to_string())
    print(fe.to_string(index=False))

    fig, ax = plt.subplots(figsize=(11, 4.2), facecolor="white")
    style(ax)
    ax.plot(d.index, (1 + d).cumprod(), color=BLUE, lw=1.5)
    ax.set_title(f"Phase 2 basic walk-forward: growth of $1 (Sharpe {m['sharpe']:.2f}, "
                 f"{m['ann_return_pct']:.1f}%/yr, max drawdown {m['max_drawdown_pct']:.1f}%)", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "equity_curve.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
