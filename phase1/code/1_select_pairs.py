"""Phase 1 step 1: in each formation period, select pairs using GICS groups + Engle-Granger cointegration.

For each rolling window (252-day formation, then 63 days of trading):
  1. Universe: in the S&P 500 on the last formation day, priced on >=95% of formation days, no spinoff during formation
  2. Group by GICS4 (industry group) as of the end of formation, and pair only within a group (spec: reduces false positives)
  3. Drop different share classes of the same company (same SEC CIK, e.g. GOOG/GOOGL)
  4. Run a two-way Engle-Granger test on every pair (statsmodels.coint, MacKinnon critical values)
  5. Pass rule (fixed, never tuned): p < 0.05 in both directions and hedge ratio beta > 0

Outputs (phase1/results/):
  all_tests.parquet     test results for every candidate pair in every window (used for the false-positive rate)
  pairs_selected.csv    pairs that pass: leg1, leg2, alpha, beta (spread = log P1 - alpha - beta * log P2)
  windows.csv           per window: dates, number of stocks, candidates, passes, pass rate

  venv/bin/python phase1/code/1_select_pairs.py
"""
import sys
import time
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.data import cik_map, eligible, gics_on, load_panel, phase_dirs, windows  # noqa: E402
from shared.stats import P_CUTOFF, engle_granger  # noqa: E402

RES, FIG = phase_dirs("phase1")


def candidates(w):
    """All (a, b, gics4) to test in one window."""
    stocks = eligible(w)
    g4 = gics_on(w["form_end"], "gics4").reindex(stocks).dropna()
    cik = cik_map()
    out = []
    for grp, members in g4.groupby(g4):
        for a, b in combinations(sorted(members.index), 2):
            if a in cik.index and b in cik.index and cik[a] == cik[b]:
                continue                                  # two share classes of the same company
            out.append((a, b, grp))
    return stocks, out


def run_window(w):
    P = load_panel()
    lp = P["logp"].iloc[w["f0"]:w["f1"] + 1]
    stocks, cands = candidates(w)
    rows = []
    for a, b, grp in cands:
        xy = lp[[a, b]].dropna()
        r = engle_granger(xy[a].values, xy[b].values)
        leg1, leg2 = (b, a) if r["flipped"] else (a, b)
        rows.append(dict(k=w["k"], a=a, b=b, gics4=grp, leg1=leg1, leg2=leg2, n_days=len(xy), **r))
    return w, len(stocks), pd.DataFrame(rows)


def main():
    ws = windows()
    t = time.time()
    with Pool(10) as pool:
        out = pool.map(run_window, ws)
    tests = pd.concat([df for _, _, df in out], ignore_index=True)
    tests["passed"] = (tests.p_max < P_CUTOFF) & (tests.beta > 0)
    tests.to_parquet(RES / "all_tests.parquet")

    win = []
    for w, n_stocks, df in out:
        win.append(dict(**{k: w[k] for k in ["k", "form_start", "form_end", "trade_start", "trade_end"]},
                        stocks=n_stocks, groups=df.gics4.nunique() if len(df) else 0, candidates=len(df),
                        pass_one_direction=int((df[["p_ab", "p_ba"]].min(axis=1) < P_CUTOFF).sum()),
                        passed=int(((df.p_max < P_CUTOFF) & (df.beta > 0)).sum())))
    win = pd.DataFrame(win)
    win["pass_rate_pct"] = (100 * win.passed / win.candidates).round(2)
    win.to_csv(RES / "windows.csv", index=False)

    sel = tests[tests.passed].drop(columns=["passed"])
    sel.to_csv(RES / "pairs_selected.csv", index=False)
    print(f"{len(ws)} windows, {len(tests):,} pair tests in {time.time() - t:.0f}s")
    print(win[["k", "form_end", "stocks", "groups", "candidates", "pass_one_direction", "passed", "pass_rate_pct"]]
          .to_string(index=False))
    print(f"overall pass rate {100 * len(sel) / len(tests):.2f}% (both directions p<{P_CUTOFF}, beta>0)")


if __name__ == "__main__":
    main()
