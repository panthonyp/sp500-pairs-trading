"""Phase 1 step 2: the pair-selection checks from the spec's "independent validation checklist".

A. False-positive rate: of 1,000 pairs of independent random walks (not cointegrated by construction), how many "pass"?
   Also simulate 200 truly cointegrated pairs and check that they are caught.
B. statsmodels defaults: print the full coint() output for 5 pairs (statistic, critical values, lag order),
   and compare how many selected pairs agree when the lag order is chosen by AIC vs BIC.
C. Hedge-ratio stability: for 20 random pairs, re-estimate beta on a rolling 252 days and plot it.
D. Look-ahead bias: changing "future" prices must leave earlier Z-scores completely unchanged.
E. Example plots: log prices, spread and Z-score for a few pairs.
F. Pass rate in each window vs the 5% expected from pure luck.

Outputs: phase1/results/checks_*.csv, phase1/figures/*.png

  venv/bin/python phase1/code/2_checks.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, coint

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.data import load_panel, phase_dirs, windows  # noqa: E402
from shared.plot import BLUE, GRAY, ORANGE, style  # noqa: E402
from shared.stats import P_CUTOFF, engle_granger, ols, rolling_z  # noqa: E402

RES, FIG = phase_dirs("phase1")
rng = np.random.default_rng(42)


def a_false_positives():
    rows = []
    for _ in range(1000):
        x = np.cumsum(rng.normal(0, 0.015, 252))
        y = np.cumsum(rng.normal(0, 0.015, 252))
        r = engle_granger(y, x)
        rows.append(dict(kind="independent random walks", one_direction=min(r["p_ab"], r["p_ba"]) < P_CUTOFF,
                         both_directions=r["p_max"] < P_CUTOFF))
    for _ in range(200):
        x = np.cumsum(rng.normal(0, 0.015, 252))
        e = np.zeros(252)
        for t in range(1, 252):
            e[t] = 0.9 * e[t - 1] + rng.normal(0, 0.01)     # half-life about 6.6 days
        y = 0.2 + 1.1 * x + e
        r = engle_granger(y, x)
        rows.append(dict(kind="truly cointegrated (half-life 6.6d)", one_direction=min(r["p_ab"], r["p_ba"]) < P_CUTOFF,
                         both_directions=r["p_max"] < P_CUTOFF))
    t = pd.DataFrame(rows).groupby("kind").mean().mul(100).round(1)
    t.columns = ["pass_pct_one_direction", "pass_pct_both_directions"]
    t.to_csv(RES / "checks_A_false_positives.csv")
    print("A. pass rates (%)\n", t.to_string())


def b_statsmodels_defaults(sel, tests):
    P = load_panel()
    ws = {w["k"]: w for w in windows()}
    rows = []
    for r in sel.sort_values("p_max").head(5).itertuples():
        w = ws[r.k]
        xy = P["logp"][[r.leg1, r.leg2]].iloc[w["f0"]:w["f1"] + 1].dropna()
        y, x = xy[r.leg1].values, xy[r.leg2].values
        for lag in ["aic", "bic"]:
            t, p, crit = coint(y, x, trend="c", autolag=lag)
            a, b = ols(y, x)
            used = adfuller(y - a - b * x, autolag=lag.upper(), regression="n")[2]
            rows.append(dict(k=r.k, leg1=r.leg1, leg2=r.leg2, autolag=lag, t_stat=round(t, 3), p_value=round(p, 5),
                             crit_1pct=round(crit[0], 3), crit_5pct=round(crit[1], 3), crit_10pct=round(crit[2], 3),
                             lags_used=used, nobs=len(y)))
    out = pd.DataFrame(rows)
    out.to_csv(RES / "checks_B_coint_output.csv", index=False)
    print("\nB. full coint() output for 5 pairs\n", out.to_string(index=False))
    # AIC vs BIC: in windows 0 and 20, re-test every candidate using BIC
    agree = []
    for k in [0, 20]:
        w = ws[k]
        cand = tests[tests.k == k]
        lp = P["logp"].iloc[w["f0"]:w["f1"] + 1]
        bic = []
        for r in cand.itertuples():
            xy = lp[[r.a, r.b]].dropna()
            p1 = coint(xy[r.a].values, xy[r.b].values, trend="c", autolag="bic")[1]
            p2 = coint(xy[r.b].values, xy[r.a].values, trend="c", autolag="bic")[1]
            bic.append(max(p1, p2) < P_CUTOFF)
        aic = cand.passed.values
        bic = np.array(bic)
        agree.append(dict(k=k, candidates=len(cand), pass_aic=int(aic.sum()), pass_bic=int(bic.sum()),
                          pass_both=int((aic & bic).sum()), jaccard_pct=round(100 * (aic & bic).sum() / max((aic | bic).sum(), 1), 1)))
    agree = pd.DataFrame(agree)
    agree.to_csv(RES / "checks_B_aic_vs_bic.csv", index=False)
    print("\nB. AIC vs BIC lag selection\n", agree.to_string(index=False))


def c_hedge_ratio_stability(sel):
    P = load_panel()
    pick = sel[sel.k == 12].sample(20, random_state=1)
    fig, axes = plt.subplots(4, 5, figsize=(16, 10), facecolor="white", sharex=True)
    rows = []
    for ax, r in zip(axes.ravel(), pick.itertuples()):
        xy = P["logp"][[r.leg1, r.leg2]].dropna()
        betas = {}
        for end in range(252, len(xy), 5):
            seg = xy.iloc[end - 252:end]
            betas[xy.index[end - 1]] = ols(seg[r.leg1].values, seg[r.leg2].values)[1]
        b = pd.Series(betas)
        style(ax)
        ax.plot(b.index, b.values, color=BLUE, lw=1)
        ax.axhline(r.beta, color=ORANGE, lw=1, ls="--")
        ax.set_title(f"{r.leg1} / {r.leg2}", fontsize=9, loc="left")
        rows.append(dict(leg1=r.leg1, leg2=r.leg2, beta_formation=round(r.beta, 3), beta_min=round(b.min(), 3),
                         beta_max=round(b.max(), 3), beta_std=round(b.std(), 3)))
    fig.suptitle("Rolling 252-day hedge ratio (blue) vs the ratio fitted in formation window 12 (dashed)",
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "hedge_ratio_stability.png", dpi=110)
    plt.close(fig)
    t = pd.DataFrame(rows)
    t.to_csv(RES / "checks_C_hedge_ratio_stability.csv", index=False)
    print("\nC. hedge ratio over the whole sample\n", t.to_string(index=False))


def d_lookahead():
    s = pd.Series(np.cumsum(rng.normal(size=300)))
    z = rolling_z(s, 60)
    s2 = s.copy()
    s2.iloc[200:] += 50                               # change the "future" from day 200 on
    z2 = rolling_z(s2, 60)
    same = np.allclose(z.iloc[:200].dropna(), z2.iloc[:200].dropna())
    bad = (s - s.rolling(60).mean()) / s.rolling(60).std()        # version without the shift
    bad2 = (s2 - s2.rolling(60).mean()) / s2.rolling(60).std()
    print(f"\nD. lookahead: Z before day 200 unchanged after editing the future: {same}; "
          f"today's value inside today's mean without shift(1) changes Z on day 200 by "
          f"{abs(bad.iloc[200] - z.iloc[200]):.3f} (that is why we shift)")
    assert same
    pd.DataFrame([dict(test="edit prices after day 200, compare Z before day 200", unchanged=same)]).to_csv(
        RES / "checks_D_lookahead.csv", index=False)


def e_examples(sel):
    P = load_panel()
    ws = {w["k"]: w for w in windows()}
    pick = sel[sel.k == 12].sort_values("p_max").head(4)
    fig, axes = plt.subplots(4, 3, figsize=(16, 12), facecolor="white")
    for row, r in zip(axes, pick.itertuples()):
        w = ws[r.k]
        lp = P["logp"][[r.leg1, r.leg2]].iloc[w["f0"]:w["t1"] + 1]
        s = lp[r.leg1] - r.alpha - r.beta * lp[r.leg2]
        z = rolling_z(s, 60)
        split = P["dates"][w["t0"]]
        for ax in row:
            style(ax)
            ax.axvline(split, color=GRAY, lw=1)
        row[0].plot(lp.index, lp[r.leg1] - lp[r.leg1].iloc[0], color=BLUE, lw=1.2, label=r.leg1)
        row[0].plot(lp.index, lp[r.leg2] - lp[r.leg2].iloc[0], color=ORANGE, lw=1.2, label=r.leg2)
        row[0].legend(frameon=False, fontsize=8)
        row[0].set_title(f"log price (from 0)  p={r.p_max:.4f}  beta={r.beta:.2f}  HL={r.half_life:.0f}d", fontsize=9, loc="left")
        row[1].plot(s.index, s, color=BLUE, lw=1)
        for k_ in (-2, 0, 2):
            row[1].axhline(r.spread_mean + k_ * r.spread_std, color=ORANGE if k_ else GRAY, lw=1, ls="--")
        row[1].set_title("spread = log P1 - alpha - beta log P2, formation mean +-2 sd", fontsize=9, loc="left")
        row[2].plot(z.index, z, color=BLUE, lw=1)
        for k_ in (-2, 0, 2):
            row[2].axhline(k_, color=ORANGE if k_ else GRAY, lw=1, ls="--")
        row[2].set_title("rolling 60-day Z-score (gray line = start of trading period)", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "example_pairs.png", dpi=110)
    plt.close(fig)


def f_pass_rates():
    win = pd.read_csv(RES / "windows.csv", parse_dates=["form_end"])
    fig, ax = plt.subplots(figsize=(10, 4), facecolor="white")
    style(ax)
    ax.bar(win.form_end, win.pass_rate_pct, width=60, color=BLUE, label="passed (both directions p<0.05, beta>0)")
    ax.axhline(5, color=ORANGE, ls="--", lw=1.5, label="5% = what pure luck gives one direction")
    ax.set_ylabel("% of candidate pairs")
    ax.set_title("Share of same-industry-group candidates that pass Engle-Granger, by formation window", loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "pass_rate_by_window.png", dpi=120)
    plt.close(fig)


def main():
    tests = pd.read_parquet(RES / "all_tests.parquet")
    sel = pd.read_csv(RES / "pairs_selected.csv")
    a_false_positives()
    b_statsmodels_defaults(sel, tests)
    c_hedge_ratio_stability(sel)
    d_lookahead()
    e_examples(sel)
    f_pass_rates()
    g = tests.groupby("gics4").agg(candidates=("passed", "size"), passed=("passed", "sum"))
    g["pass_rate_pct"] = (100 * g.passed / g.candidates).round(2)
    g.sort_values("pass_rate_pct", ascending=False).to_csv(RES / "pass_rate_by_gics4.csv")
    print("\nF. pass rate by industry group (all windows)\n", g.sort_values("pass_rate_pct", ascending=False).to_string())


if __name__ == "__main__":
    main()
