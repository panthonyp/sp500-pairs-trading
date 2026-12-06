"""Phase 3 step 1: grid search (6-18-month look-backs, evaluated on the stitched 2017-2026 walk-forward).

Look-backs of 20-60 days are too short to estimate a spread's normal level, so 6-18 months are used; performance is judged on the stitched
"1-year formation + 3-month trading, rolled forward" walk-forward from 2017-08 to 2026-07, with no in-sample / out-of-sample split.

Tuned:
  lookback  126, 189, 252, 315, 378 trading days (= 6, 9, 12, 15, 18 months)
  entry     1.5, 2.0, 2.5
  exit      0.0, 0.25, 0.5
  stop      3.5, 4.0, 4.5, none
  5 x 3 x 3 x 4 = 180 sets in total.
Never tuned (fixed, from Phase 2.5): cointegration p-value 0.05, costs 8 bp per round trip, borrow 0.5% a year, 5-day cooldown, 1-day execution lag.

Both pair sets are run:
  A  all pairs selected in Phase 1 (161 per period on average)
  B  only pairs that pass a false discovery rate (FDR) correction (fdr_within_groups in shared/stats.py, q = 0.05, fixed)
     Why: see phase3/README.md. About half of the Phase 1 pairs are statistical "luck"; B keeps only the strongest evidence.
Parameter choice: among B's 180 sets, the one with the highest 2017-2026 Sharpe = the final Phase 3 strategy (used by Phase 4).

Because it is the best of many, the best set's Sharpe is biased upward (luck). So a "luck test" is run as well:
  for each set, subtract the mean from its returns on days with an open position (= true Sharpe of 0; days with no position stay 0),
  resample in 63-day blocks 2,000 times, and see how high "the best set" gets from luck alone. Done twice:
    a. only the 180 sets at q = 0.05;
    b. every set we looked at: all pairs + 6 FDR levels (q = 0.01-0.30), 7 x 180 = 1,260 sets.
       Since q = 0.05 was also chosen after seeing results, b is the more honest number.

Outputs: phase3/results/
  grid_all_pairs.csv, grid_fdr.csv   180 sets x 2 pair sets: full / 2017-21 / 2022-26 Sharpe, return, volatility, drawdown, trades
  pairs_fdr.csv                      pair set B (per window); fdr_counts.csv: number of A and B pairs per window
  chosen.csv / chosen.json           final parameters and performance (Phase 4 reads chosen.json)
  fdr_level_sensitivity.csv          results with FDR level q from 0.01 to 0.30 (checks whether 0.05 is a fluke)
  luck_test.csv                      luck tests (a and b)
  grid_fdr_all_levels.csv            results of the 180 sets at each of 6 FDR levels (for luck test b)
  daily_returns.csv, trades.csv, periods.csv, yearly.csv   final strategy (plus daily returns of the same rules on all pairs)
figures/
  grid_by_lookback.png, heatmap.png, equity.png, yearly.png, luck_test.png

  venv/bin/python phase3/code/1_grid_search.py      # about 4 minutes
"""
import json
import sys
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from shared.data import phase_dirs  # noqa: E402
from shared.engine import Rules, metrics, walk_forward, yearly  # noqa: E402
from shared.plot import BLUE, GRAY, GREEN, INK2, MUTED, ORANGE, RED, no_sci, plain, style  # noqa: E402
from shared.stats import fdr_within_groups  # noqa: E402

RES, FIG = phase_dirs("phase3")
LOOKBACKS = [126, 189, 252, 315, 378]
MONTHS = {126: 6, 189: 9, 252: 12, 315: 15, 378: 18}
GRID = dict(lookback=LOOKBACKS, entry=[1.5, 2.0, 2.5], exit=[0.0, 0.25, 0.5], stop=[3.5, 4.0, 4.5, None])
FIXED = Rules(cooldown=5, cost_bps=4.0, borrow_annual=0.005)       # Phase 2.5 costs and cooldown
FDR_Q = 0.05
SPLIT = pd.Timestamp("2022-01-01")
SEED = 7


def sharpe(r):
    r = r.fillna(0)
    return float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else np.nan


def label(r):
    return f"L{r.lookback}/e{r.entry}/x{r.exit}/s{r.stop if r.stop is not None else 'none'}"


def load_pairs():
    pairs = pd.read_csv(ROOT / "phase1" / "results" / "pairs_selected.csv")
    tests = pd.read_parquet(ROOT / "phase1" / "results" / "all_tests.parquet")
    tests["fdr"] = fdr_within_groups(tests, FDR_Q)
    key = tests.set_index(["k", "leg1", "leg2"])
    for q in [0.01, 0.025, 0.05, 0.10, 0.20, 0.30]:
        f = fdr_within_groups(tests, q)
        k2 = pd.Series(f.to_numpy(), index=key.index)
        pairs[f"fdr_{q}"] = [bool(k2.get((r.k, r.leg1, r.leg2), False)) for r in pairs.itertuples()]
    return pairs


def run_grid(pairs, preps):
    rows, daily = [], {}
    for L, e, x, s in product(*GRID.values()):
        r = FIXED.but(lookback=L, entry=e, exit=x, stop=s)
        out = walk_forward(pairs, r, lookbacks=tuple(LOOKBACKS), preps=preps)
        d = out["daily"]
        m = metrics(d, out["trades"])
        daily[label(r)] = d
        rows.append(dict(lookback_days=L, lookback_months=MONTHS[L], entry=e, exit=x, stop="none" if s is None else s,
                         sharpe=m["sharpe"], sharpe_2017_2021=round(sharpe(d[d.index < SPLIT]), 3),
                         sharpe_2022_2026=round(sharpe(d[d.index >= SPLIT]), 3), ann_return_pct=m["ann_return_pct"],
                         ann_vol_pct=m["ann_vol_pct"], max_drawdown_pct=m["max_drawdown_pct"],
                         trades=m.get("trades", 0), avg_trade_pnl_bps=m.get("avg_trade_pnl_bps", np.nan)))
    return pd.DataFrame(rows), pd.DataFrame(daily)


def luck_test(D, observed_best, n_boot=2000, block=63):
    """How high "the best of this many sets" gets when every true Sharpe is 0.
    For each set: days with an open position (non-zero daily return) have their mean subtracted; days with no position stay 0;
    then all sets are resampled with the same 63-day blocks (moving block bootstrap), keeping correlations across sets and across days."""
    X = D.fillna(0).to_numpy().copy()
    active = X != 0
    mu = np.where(active.any(axis=0), (X * active).sum(axis=0) / np.maximum(active.sum(axis=0), 1), 0.0)
    X = np.where(active, X - mu, 0.0)
    T = len(X)
    rng = np.random.default_rng(SEED)
    nb = int(np.ceil(T / block))
    best = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, T - block + 1, nb)
        idx = (starts[:, None] + np.arange(block)).ravel()[:T]
        Y = X[idx]
        sd = Y.std(axis=0)
        best[b] = np.nanmax(np.where(sd > 0, Y.mean(axis=0) / np.where(sd > 0, sd, 1), -np.inf)) * np.sqrt(252)
    return best, float((best >= observed_best).mean())


def main():
    pairs = load_pairs()
    fdr_pairs = pairs[pairs[f"fdr_{FDR_Q}"]]
    fdr_pairs.to_csv(RES / "pairs_fdr.csv", index=False)
    counts = pd.DataFrame({"all_pairs": pairs.groupby("k").size(),
                           "fdr_pairs": fdr_pairs.groupby("k").size()}).fillna(0).astype(int)
    counts.to_csv(RES / "fdr_counts.csv")
    print(f"pairs per window: all {counts.all_pairs.mean():.1f}, FDR {counts.fdr_pairs.mean():.1f} "
          f"(windows with no FDR pair: {(counts.fdr_pairs == 0).sum()})")

    preps_all, preps_fdr = {}, {}
    grid_all, D_all = run_grid(pairs, preps_all)
    grid_fdr, D_fdr = run_grid(fdr_pairs, preps_fdr)
    grid_all.to_csv(RES / "grid_all_pairs.csv", index=False)
    grid_fdr.to_csv(RES / "grid_fdr.csv", index=False)
    for nm, g in [("all pairs", grid_all), ("FDR pairs", grid_fdr)]:
        print(f"\n{nm}: Sharpe over 180 cells: median {g.sharpe.median():.3f}, quartiles "
              f"{g.sharpe.quantile(.25):.3f} / {g.sharpe.quantile(.75):.3f}, best {g.sharpe.max():.3f}, "
              f"share > 0 {100 * (g.sharpe > 0).mean():.0f}%, share > 0.3 {100 * (g.sharpe > 0.3).mean():.0f}%")
        print(g.groupby("lookback_months")[["sharpe", "sharpe_2017_2021", "sharpe_2022_2026"]].median().round(3).to_string())

    # ---- final parameters: the set with the highest Sharpe in the FDR grid
    b = grid_fdr.sort_values("sharpe", ascending=False).iloc[0]
    stop = None if b.stop == "none" else float(b.stop)
    rules = FIXED.but(lookback=int(b.lookback_days), entry=float(b.entry), exit=float(b.exit), stop=stop,
                      label=f"Phase 3: FDR pairs, lookback {int(b.lookback_months)} months, entry {b.entry}, exit {b.exit}, "
                            f"stop {b.stop}")
    lab = label(rules)
    nb = grid_fdr[(grid_fdr.lookback_days.isin([rules.lookback - 63, rules.lookback, rules.lookback + 63]))
                  & (grid_fdr.entry.between(rules.entry - 0.5, rules.entry + 0.5))]
    out = walk_forward(fdr_pairs, rules, lookbacks=tuple(LOOKBACKS), preps=preps_fdr)
    same_all = walk_forward(pairs, rules, lookbacks=tuple(LOOKBACKS), preps=preps_all)
    d, tr = out["daily"], out["trades"]
    m = metrics(d, tr)
    # luck test b needs the grids at the other FDR levels
    D_levels, g_levels = {FDR_Q: D_fdr}, [grid_fdr.assign(fdr_q=FDR_Q)]
    for q in [0.01, 0.025, 0.10, 0.20, 0.30]:
        g_q, D_q = run_grid(pairs[pairs[f"fdr_{q}"]], {})
        D_levels[q] = D_q
        g_levels.append(g_q.assign(fdr_q=q))
    pd.concat(g_levels, ignore_index=True).to_csv(RES / "grid_fdr_all_levels.csv", index=False)
    D_every = pd.concat([D_all.add_prefix("all|")] + [D_levels[q].add_prefix(f"q{q}|") for q in D_levels], axis=1)
    best_seen = float(max(D_every.apply(sharpe)))
    best_null, p_luck = luck_test(D_fdr, m["sharpe"])
    best_null_all, p_luck_all = luck_test(D_every, best_seen)
    chosen = dict(rules=lab, lookback_days=rules.lookback, lookback_months=MONTHS[rules.lookback], entry=rules.entry,
                  exit=rules.exit, stop=b.stop, fdr_q=FDR_Q, cooldown=rules.cooldown, cost_bps_per_side=rules.cost_bps,
                  borrow_annual=rules.borrow_annual, **{k: v for k, v in m.items()},
                  sharpe_2017_2021=round(sharpe(d[d.index < SPLIT]), 3), sharpe_2022_2026=round(sharpe(d[d.index >= SPLIT]), 3),
                  neighbourhood_cells=len(nb), neighbourhood_median_sharpe=round(nb.sharpe.median(), 3),
                  neighbourhood_min_sharpe=round(nb.sharpe.min(), 3),
                  same_rules_all_pairs_sharpe=metrics(same_all["daily"])["sharpe"],
                  avg_pairs_per_period=round(out["periods"].pairs.mean(), 1),
                  periods_without_pairs=int((out["periods"].pairs == 0).sum()))
    luck = pd.DataFrame([
        dict(search="a. FDR q = 0.05 only, 180 cells", cells=D_fdr.shape[1], observed_best_sharpe=m["sharpe"],
             null_best_median=round(float(np.median(best_null)), 3), null_best_p95=round(float(np.percentile(best_null, 95)), 3),
             share_of_null_runs_at_least_as_good=round(p_luck, 3)),
        dict(search="b. everything looked at: all pairs + 6 FDR levels", cells=D_every.shape[1], observed_best_sharpe=round(best_seen, 3),
             null_best_median=round(float(np.median(best_null_all)), 3), null_best_p95=round(float(np.percentile(best_null_all, 95)), 3),
             share_of_null_runs_at_least_as_good=round(p_luck_all, 3))])
    luck.to_csv(RES / "luck_test.csv", index=False)
    chosen.update(luck_p_180_cells=round(p_luck, 3), luck_p_all_cells_looked_at=round(p_luck_all, 3))
    pd.DataFrame([chosen]).to_csv(RES / "chosen.csv", index=False)
    (RES / "chosen.json").write_text(json.dumps(dict(lookback=rules.lookback, entry=rules.entry, exit=rules.exit, stop=stop,
                                                     cooldown=rules.cooldown, cost_bps=rules.cost_bps,
                                                     borrow_annual=rules.borrow_annual, fdr_q=FDR_Q), indent=2))
    print("\nchosen:", json.dumps(chosen, default=str, indent=1))
    print(luck.to_string(index=False))

    # ---- FDR level sensitivity (same rules)
    sens = []
    for q in [0.01, 0.025, 0.05, 0.10, 0.20, 0.30]:
        pq = pairs[pairs[f"fdr_{q}"]]
        o = walk_forward(pq, rules, lookbacks=tuple(LOOKBACKS), preps={})
        dd = o["daily"]
        sens.append(dict(fdr_q=q, pairs_per_period=round(o["periods"].pairs.mean(), 1),
                         periods_without_pairs=int((o["periods"].pairs == 0).sum()), **{k: v for k, v in metrics(dd, o["trades"]).items()
                                                                                        if k in ("sharpe", "ann_return_pct", "ann_vol_pct", "trades")},
                         sharpe_2017_2021=round(sharpe(dd[dd.index < SPLIT]), 3), sharpe_2022_2026=round(sharpe(dd[dd.index >= SPLIT]), 3)))
    sens.append(dict(fdr_q="no FDR (all Phase 1 pairs)", pairs_per_period=round(same_all["periods"].pairs.mean(), 1),
                     periods_without_pairs=0, **{k: v for k, v in metrics(same_all["daily"], same_all["trades"]).items()
                                                 if k in ("sharpe", "ann_return_pct", "ann_vol_pct", "trades")},
                     sharpe_2017_2021=round(sharpe(same_all["daily"][same_all["daily"].index < SPLIT]), 3),
                     sharpe_2022_2026=round(sharpe(same_all["daily"][same_all["daily"].index >= SPLIT]), 3)))
    sens = pd.DataFrame(sens)
    sens.to_csv(RES / "fdr_level_sensitivity.csv", index=False)
    print(sens.to_string(index=False))

    # ---- details of the final strategy
    p25 = pd.read_csv(ROOT / "phase2_5" / "results" / "daily_returns.csv", index_col=0, parse_dates=True).ret
    pd.DataFrame({"phase3_final": d, "same_rules_all_pairs": same_all["daily"], "phase2_5_final": p25.reindex(d.index)}
                 ).to_csv(RES / "daily_returns.csv")
    tr.to_csv(RES / "trades.csv", index=False)
    out["periods"].to_csv(RES / "periods.csv", index=False)
    y = yearly(d).join(yearly(same_all["daily"]).add_prefix("all_pairs_"))
    y.to_csv(RES / "yearly.csv")
    print(y.to_string())

    plot_grid_by_lookback(grid_all, grid_fdr)
    plot_heatmap(grid_all, grid_fdr, rules)
    plot_equity(d, same_all["daily"], p25.reindex(d.index), m)
    plot_yearly(d, same_all["daily"])
    plot_luck(best_null, best_null_all, m["sharpe"], luck)


def plot_grid_by_lookback(ga, gf):
    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor="white")
    style(ax)
    for off, g, col, nm in [(-0.17, ga, GRAY, "all Phase 1 pairs (~161 per period)"),
                            (0.17, gf, BLUE, "FDR-corrected pairs (~3.6 per period)")]:
        data = [g[g.lookback_days == L].sharpe.to_numpy() for L in LOOKBACKS]
        bp = ax.boxplot(data, positions=np.arange(len(LOOKBACKS)) + off, widths=0.28, patch_artist=True,
                        medianprops=dict(color="white", lw=1.6), whiskerprops=dict(color=col), capprops=dict(color=col),
                        flierprops=dict(marker="o", markersize=3, markerfacecolor=col, markeredgecolor=col))
        for p in bp["boxes"]:
            p.set(facecolor=col, edgecolor=col, alpha=0.85)
        ax.plot([], [], color=col, lw=8, label=nm)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(len(LOOKBACKS)), [f"{MONTHS[L]} months\n({L} days)" for L in LOOKBACKS])
    ax.set_ylabel("Sharpe ratio, 2017-08 to 2026-07")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("Sharpe of all 36 entry / exit / stop combinations at each lookback", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "grid_by_lookback.png", dpi=130)
    plt.close(fig)


def plot_heatmap(ga, gf, rules):
    st = "none" if rules.stop is None else rules.stop
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), facecolor="white")
    vmax = 0.8
    for ax, g, nm in [(axes[0], ga, "All Phase 1 pairs"), (axes[1], gf, "FDR-corrected pairs")]:
        h = g[(g.exit == rules.exit) & (g.stop.astype(str) == str(st))].pivot(index="entry", columns="lookback_months", values="sharpe")
        im = ax.imshow(h.to_numpy(), cmap="RdBu", vmin=-vmax, vmax=vmax, origin="lower", aspect="auto")
        ax.set_xticks(range(h.shape[1]), [f"{c} mo" for c in h.columns])
        ax.set_yticks(range(h.shape[0]), [f"{v:.1f}" for v in h.index])
        for i in range(h.shape[0]):
            for j in range(h.shape[1]):
                v = h.to_numpy()[i, j]
                ax.text(j, i, f"{v:.2f}".replace("-", "−"), ha="center", va="center", fontsize=9,
                        color="white" if abs(v) > 0.45 else "black")
        ax.set_xlabel("lookback window")
        ax.set_ylabel("entry threshold |z|")
        ax.set_title(nm, loc="left", fontsize=9.5)
    cb = fig.colorbar(im, ax=axes, fraction=0.025)
    cb.set_label("Sharpe", fontsize=8)
    fig.suptitle(f"Sharpe by lookback and entry (exit {rules.exit}, stop {st}); red = losing, blue = making money",
                 x=0.01, ha="left", fontsize=10)
    fig.savefig(FIG / "heatmap.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_equity(d, d_all, d25, m):
    fig, ax = plt.subplots(figsize=(10, 4.2), facecolor="white")
    style(ax)
    ax.axvspan(pd.Timestamp("2017-08-01"), SPLIT, color="#f3f2ee", zorder=0)
    for s, col, lw, nm in [(d25, GRAY, 1.1, "Phase 2.5 rules (60-day lookback, all pairs)"),
                           (d_all, ORANGE, 1.2, "Phase 3 rules on all Phase 1 pairs"),
                           (d, BLUE, 1.9, f"Phase 3 final: FDR pairs (Sharpe {m['sharpe']:.2f})")]:
        ax.plot(s.index, (1 + s.fillna(0)).cumprod(), color=col, lw=lw, label=nm)
    ax.axhline(1, color=MUTED, lw=0.7)
    no_sci(ax, "y")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f"${v:.2f}"))
    ax.text(pd.Timestamp("2017-09-01"), 0.98, "2017-2021", transform=ax.get_xaxis_transform(), va="top", fontsize=8, color=MUTED)
    ax.text(pd.Timestamp("2022-02-01"), 0.98, "2022-2026", transform=ax.get_xaxis_transform(), va="top", fontsize=8, color=MUTED)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.92))
    ax.set_title("Growth of $1, 36 three-month trading periods stitched together, after costs", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "equity.png", dpi=130)
    plt.close(fig)


def plot_yearly(d, d_all):
    ya = d.groupby(d.index.year).apply(lambda x: 100 * ((1 + x).prod() - 1))
    yb = d_all.groupby(d_all.index.year).apply(lambda x: 100 * ((1 + x).prod() - 1))
    fig, ax = plt.subplots(figsize=(9, 4.0), facecolor="white")
    style(ax)
    x = np.arange(len(ya))
    ax.bar(x - 0.2, yb.to_numpy(), 0.4, color=ORANGE, alpha=0.8, label="same rules, all Phase 1 pairs")
    ax.bar(x + 0.2, ya.to_numpy(), 0.4, color=[GREEN if v > 0 else RED for v in ya], label="Phase 3 final (FDR pairs)")
    for i, v in enumerate(ya):
        ax.text(i + 0.2, v + (0.4 if v >= 0 else -0.4), f"{v:+.1f}%".replace("-", "−"), ha="center",
                va="bottom" if v >= 0 else "top", fontsize=7.5, color=INK2)
    ax.axhline(0, color=INK2, lw=0.8)
    labels = [f"{yy}*" if yy in (2017, 2026) else str(yy) for yy in ya.index]
    ax.set_xticks(x, labels)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f"{plain(v)}%"))
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ORANGE, alpha=0.8, label="same rules, all Phase 1 pairs"),
                       Patch(color=GREEN, label="Phase 3 final (FDR pairs): gain"),
                       Patch(color=RED, label="Phase 3 final (FDR pairs): loss")],
              frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    ax.set_ylim(min(ya.min(), yb.min()) - 2, max(ya.max(), yb.max()) + 2)
    ax.set_title("Return by calendar year (* 2017 starts in August, 2026 ends in July)", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "yearly.png", dpi=130)
    plt.close(fig)


def plot_luck(best_null, best_null_all, obs, luck):
    fig, ax = plt.subplots(figsize=(8.5, 3.8), facecolor="white")
    style(ax)
    bins = np.linspace(min(best_null.min(), best_null_all.min()), max(best_null.max(), best_null_all.max()), 60)
    ax.hist(best_null, bins=bins, color=GRAY, alpha=0.6, label=f"best of the 180 q = 0.05 cells: luck beats us {100 * luck.share_of_null_runs_at_least_as_good.iloc[0]:.0f}% of the time")
    ax.hist(best_null_all, bins=bins, color=ORANGE, alpha=0.45, label=f"best of all {luck.cells.iloc[1]:,} cells looked at: luck beats us {100 * luck.share_of_null_runs_at_least_as_good.iloc[1]:.0f}% of the time")
    ax.axvline(obs, color=BLUE, lw=2, label=f"our best cell: {obs:.2f}")
    ax.set_xlabel("Sharpe of the best cell when every cell's true Sharpe is 0 (2,000 reshuffles of 63-day blocks)")
    ax.set_ylabel("count")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.set_title("Luck test: how good would the best cell look if nothing worked?", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "luck_test.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
