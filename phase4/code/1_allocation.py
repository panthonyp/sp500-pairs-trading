"""Phase 4: capital allocation experiments. Trading signals come entirely from the final Phase 3 strategy (FDR pairs, 6-month look-back, open at |Z|>=2,
close at |Z|<=0.25, no stop-loss, costs 8 bp per round trip + 0.5% borrow, 5-day cooldown); only "how much money goes into each trade" changes.

Every method follows the spec's requirements:
  - gross leverage cap of 200% (long + short notional <= 2 x capital, measured at entry notional)
  - cross-sectional ranking (The Oracle): when one day has more signals than remaining capacity, open in order of |Z|, largest first
  - only information known at the time: formation-period statistics, Z on the entry day, trades already closed
Methods tried (each trade's position = its long + short notional as a fraction of capital):
  M0  equal share of committed capital (= Phase 3): each period splits capital equally across the n selected pairs, 1/n per trade; an unused share sits idle
  M1  fixed size: 25% per trade (at most 8 at once = 200%). Every trade carries the same risk, however many pairs the period selected
  M2  inverse volatility: more money for pairs with lower daily spread volatility in formation, 25% x (median volatility of this period's Phase 1 pairs / this pair's volatility), capped to 10%-50%
  M3  signal strength: 25% x |Z| / 2 (bigger bets on bigger deviations), capped at 50%
  M4  evidence tiers: besides the FDR pairs (q <= 0.05, 25%), add pairs with weaker evidence (0.05 < q <= 0.20, 8% each);
      answers the "too few pairs" concern: more pairs to spread risk, but less money on weaker evidence
  M5  adaptive half-Kelly: before each period, estimate each trade's mean return mu and variance s2 using only trades already closed,
      position = 0.5 x mu / s2, capped to 0-50%; 25% while fewer than 30 earlier trades exist
  M6  portfolio volatility target: on top of M0, scale the whole portfolio up / down each day so realised volatility over the past 126 days is close to 8% a year;
      scale factor 0.5-3x, with gross leverage never above 200%; every rescaling pays costs on the value traded
  M7  M0 + the spec's correlation limit: reject a new signal if its spread returns (formation period, in the position's direction) correlate > 0.7 with any open pair
  M8  M1 + the same correlation limit (does the correlation limit also help with fixed sizing?)
  Final version: the method with the highest Sharpe; if its gross leverage never exceeds 100%, multiply all positions by 2 to use the full 200% the spec allows
  (Sharpe unchanged; return, volatility and drawdown all double).

Methods are compared as in Phase 3: Sharpe on the stitched 2017-08 to 2026-07 walk-forward. Several methods were tried, so the best one has the same "picked the best" bias;
the README lists the results of every method.

Outputs: phase4/results/comparison.csv, daily_returns.csv, final_trades.csv, final_yearly.csv, final_gross.csv, gate_log.csv
      phase4/figures/equity.png, sharpe_by_method.png, leverage.png

  venv/bin/python phase4/code/1_allocation.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from shared.data import load_panel, phase_dirs, windows  # noqa: E402
from shared.engine import Rules, metrics, walk_forward, yearly  # noqa: E402
from shared.plot import BLUE, GRAY, GREEN, INK2, MUTED, ORANGE, PURPLE, RED, plain, style  # noqa: E402

RES, FIG = phase_dirs("phase4")
P3 = ROOT / "phase3" / "results"
C = json.loads((P3 / "chosen.json").read_text())
RULES = Rules(lookback=C["lookback"], entry=C["entry"], exit=C["exit"], stop=C["stop"], cooldown=C["cooldown"],
              cost_bps=C["cost_bps"], borrow_annual=C["borrow_annual"])
GROSS_LIMIT = 2.0
BASE = 0.25                 # a "standard" trade uses 25% of capital (at most 8 trades = 200%)
CORR_LIMIT = 0.7
SPLIT = pd.Timestamp("2022-01-01")
WS = {w["k"]: w for w in windows()}
LOG = []


def sharpe(r):
    r = r.fillna(0)
    return float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else np.nan


def pairs_with_q():
    """Phase 1 pairs + each pair's BH-adjusted p-value (q-value, computed over all candidates in the same window and GICS4 group)."""
    pairs = pd.read_csv(ROOT / "phase1" / "results" / "pairs_selected.csv")
    tests = pd.read_parquet(ROOT / "phase1" / "results" / "all_tests.parquet")
    tests["q"] = np.nan
    for _, h in tests.groupby(["k", "gics4"]):
        tests.loc[h.index, "q"] = multipletests(h.p_max.fillna(1).to_numpy(), method="fdr_bh")[1]
    q = tests.set_index(["k", "leg1", "leg2"]).q
    pairs["q"] = [float(q.get((r.k, r.leg1, r.leg2), np.nan)) for r in pairs.itertuples()]
    return pairs


def formation_stats(prep):
    """Daily returns of each pair's spread in formation (long-spread direction): volatility and correlation matrix. Formation data only."""
    P = load_panel()
    w, pr = prep["w"], prep["pairs"]
    sl = slice(w["f0"], w["f1"] + 1)
    r1 = P["px"][list(pr.leg1)].iloc[sl].pct_change(fill_method=None).to_numpy()
    r2 = P["px"][list(pr.leg2)].iloc[sl].pct_change(fill_method=None).to_numpy()
    sr = pd.DataFrame(prep["w1"] * r1 - prep["w2"] * r2)
    return sr.std().to_numpy(), sr.corr().fillna(0).to_numpy()


def window_median_sigma(all_pairs):
    """Median formation-period spread volatility of all Phase 1 pairs in each window (reference for inverse-volatility sizing; formation data)."""
    from shared.engine import prepare
    out = {}
    for k, w in WS.items():
        pk = all_pairs[all_pairs.k == k]
        out[k] = float(np.nanmedian(formation_stats(prepare(w, pk, (RULES.lookback,)))[0]))
    return out


def gate_factory(size_fn, corr_limit=None, name=""):
    """Generic "gatekeeper": at each day's close, queue every pair that wants to open by |Z| from largest to smallest, size it with size_fn,
    and keep gross leverage (open positions + those approved today) at no more than 200%, with an optional correlation limit."""
    def factory(prep):
        sigma, corr = formation_stats(prep)
        k = prep["w"]["k"]
        ctx = dict(k=k, sigma=sigma, pairs=prep["pairs"])

        def gate(i, cand, zi, new, pos, size_now):
            open_idx = list(np.nonzero(pos != 0)[0])
            used = float(size_now.sum())
            acc = {}
            for j in sorted(cand, key=lambda j: -abs(zi[j])):
                s = float(size_fn(ctx, j, zi[j]))
                if s <= 0:
                    continue
                room = GROSS_LIMIT - used - sum(acc.values())
                if room < 0.5 * s:
                    LOG.append((name, k, i, prep["pairs"].leg1.iloc[j], prep["pairs"].leg2.iloc[j], "200% gross limit"))
                    continue
                if corr_limit is not None:
                    others = [(o, pos[o]) for o in open_idx] + [(o, new[o]) for o in acc]
                    if any(new[j] * so * corr[j, o] > corr_limit for o, so in others):
                        LOG.append((name, k, i, prep["pairs"].leg1.iloc[j], prep["pairs"].leg2.iloc[j],
                                    f"correlation > {corr_limit} with an open pair"))
                        continue
                acc[j] = min(s, room)
            return acc
        return gate
    return factory


def run(pairs, gf=None, preps=None):
    out = walk_forward(pairs, RULES, preps=preps if preps is not None else {}, gate_factory=gf)
    return out


def summarize(name, d, out=None, gross=None, mv=None):
    m = metrics(d, out["trades"] if out is not None else None)
    g = gross if gross is not None else out["gross"]
    row = dict(method=name, sharpe=m["sharpe"], sharpe_2017_2021=round(sharpe(d[d.index < SPLIT]), 3),
               sharpe_2022_2026=round(sharpe(d[d.index >= SPLIT]), 3), ann_return_pct=m["ann_return_pct"],
               ann_vol_pct=m["ann_vol_pct"], max_drawdown_pct=m["max_drawdown_pct"],
               calmar=round(m["ann_return_pct"] / abs(m["max_drawdown_pct"]), 2) if m["max_drawdown_pct"] else np.nan,
               avg_gross_leverage=round(float(g.mean()), 3), max_gross_leverage=round(float(g.max()), 3),
               max_gross_at_market_value=round(float(mv.max()), 3) if mv is not None else np.nan,
               pos_years_2018_2025=int((d.groupby(d.index.year).apply(lambda x: (1 + x).prod() - 1).loc[2018:2025] > 0).sum()))
    if out is not None:
        row.update(trades=m.get("trades", 0), avg_open_pairs=round(float(out["open"].mean()), 2))
    return row


def vol_target_overlay(d, g, target=0.08, window=126, lo=0.5, hi=3.0):
    """Portfolio volatility target. Timing follows the trading rules: decide at today's close, fill at tomorrow's close.
      m_dec[t]  = target vol / realised vol over the 126 days up to today, capped to 0.5-3x            (decided at the day-t close)
      m_exec[t] = m_dec[t-1], further capped so that m_exec x gross leverage <= 200%                 (filled at the day-t close)
      P&L on day t+1 = m_exec[t] x the original portfolio's P&L on day t+1
      Changing the multiplier means trading stocks: cost = 4 bp x |change in m_exec| x gross leverage, booked on the fill day."""
    vol = d.rolling(window, min_periods=63).std() * np.sqrt(252)
    m_dec = (target / vol).clip(lo, hi).fillna(1.0)
    m_exec = np.minimum(m_dec.shift(1).fillna(1.0), GROSS_LIMIT / g.clip(lower=1e-9))
    m_used = m_exec.shift(1).fillna(1.0)
    rebal = (RULES.cost_bps / 1e4) * m_exec.diff().abs().fillna(0) * g
    return m_used * d - rebal, m_exec * g


def mv_gross(out, preps, index):
    """Overnight gross leverage at market value: each position = size x (w1 x P1/P1_entry + w2 x P2/P2_entry), held from the entry-day close to the close before exit.
    (The engine and the gatekeeper use entry notional; once prices move, market value can be higher or lower.)"""
    g = pd.Series(0.0, index=index)
    for tt in out["trades"].itertuples():
        pr = preps[tt.k]
        beta = pr["pairs"].beta.values[tt.j]
        w1, w2 = 1 / (1 + beta), beta / (1 + beta)
        a, b = pr["p1"][tt.open_i:tt.close_i, tt.j], pr["p2"][tt.open_i:tt.close_i, tt.j]
        v = tt.size * tt.weight * (w1 * a / a[0] + w2 * b / b[0])
        g.loc[pr["dates"][tt.open_i:tt.close_i]] += v
    return g


def block_bootstrap_sharpe(cols, n_boot=2000, block=63, seed=7):
    """Resample several daily-return series (with the same 63-day blocks) and return each draw's Sharpe (rows = draws, columns = series)."""
    X = pd.concat(cols, axis=1).fillna(0).to_numpy()
    T = len(X)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / block))
    out = np.empty((n_boot, X.shape[1]))
    for b in range(n_boot):
        idx = (rng.integers(0, T - block + 1, nb)[:, None] + np.arange(block)).ravel()[:T]
        Y = X[idx]
        out[b] = Y.mean(axis=0) / Y.std(axis=0) * np.sqrt(252)
    return out


def main():
    allp = pairs_with_q()
    fdr = allp[allp.q <= C["fdr_q"]]
    check = pd.read_csv(P3 / "pairs_fdr.csv")
    assert len(fdr) == len(check), "q-value set should equal Phase 3's FDR pairs"
    tier2 = allp[allp.q <= 0.20]
    med_sig = window_median_sigma(allp)
    p3_trades = pd.read_csv(P3 / "trades.csv", parse_dates=["open_date", "close_date"])
    print(f"rules: {RULES}; FDR pairs {len(fdr)}, tier-2 set {len(tier2)}")

    share = lambda c, j, z: 1.0 / len(c["pairs"])                       # noqa: E731  M0: equal split of committed capital

    def inv_vol(c, j, z):
        return float(np.clip(BASE * med_sig[c["k"]] / c["sigma"][j], 0.10, 0.50))

    def tiers(c, j, z):
        return BASE if c["pairs"].q.iloc[j] <= C["fdr_q"] else 0.08

    kelly = {}
    for k, w in WS.items():
        past = p3_trades[p3_trades.close_date < pd.Timestamp(w["trade_start"])]
        kelly[k] = BASE if len(past) < 30 else float(np.clip(0.5 * past.pnl.mean() / past.pnl.var(), 0.0, 0.5))
    pd.Series(kelly, name="half_kelly_size").rename_axis("k").to_csv(RES / "half_kelly_by_window.csv")

    specs = [("M0", "M0  equal share of committed capital (= Phase 3)", fdr, share, None),
             ("M1", "M1  fixed 25% per trade", fdr, lambda c, j, z: BASE, None),
             ("M2", "M2  inverse volatility (10-50% per trade)", fdr, inv_vol, None),
             ("M3", "M3  conviction: 25% x |z| / 2", fdr, lambda c, j, z: float(min(BASE * abs(z) / RULES.entry, 0.5)), None),
             ("M4", "M4  evidence tiers: q<=0.05 at 25%, 0.05<q<=0.20 at 8%", tier2, tiers, None),
             ("M5", "M5  adaptive half-Kelly from past trades only", fdr, lambda c, j, z: kelly[c["k"]], None),
             ("M7", f"M7  M0 + reject if correlation > {CORR_LIMIT} (PDF)", fdr, share, CORR_LIMIT),
             ("M8", f"M8  M1 + reject if correlation > {CORR_LIMIT} (PDF)", fdr, lambda c, j, z: BASE, CORR_LIMIT)]
    rows, curves, outs = [], {}, {}
    preps = {"fdr": {}, "tier2": {}}
    for key, name, ps, fn, cl in specs:
        LOG.clear()
        o = run(ps, gate_factory(fn, corr_limit=cl, name=key), preps["tier2" if ps is tier2 else "fdr"])
        row = summarize(name, o["daily"], o, mv=mv_gross(o, preps["tier2" if ps is tier2 else "fdr"], o["daily"].index))
        row["rejected_by_correlation"] = sum(1 for x in LOG if "correlation" in x[-1])
        row["rejected_by_gross_limit"] = sum(1 for x in LOG if "gross" in x[-1])
        rows.append(row)
        curves[key], outs[key] = o["daily"], o
        if key == "M7":
            pd.DataFrame(LOG, columns=["run", "k", "day", "leg1", "leg2", "rejected_because"]).to_csv(RES / "gate_log_M7.csv", index=False)
    # M0 as a gate must equal Phase 3 exactly
    p3d = pd.read_csv(P3 / "daily_returns.csv", index_col=0, parse_dates=True).phase3_final
    assert np.abs(curves["M0"].to_numpy() - p3d.to_numpy()).max() < 1e-12, "M0 should reproduce Phase 3"
    d6, g6 = vol_target_overlay(curves["M0"], outs["M0"]["gross"])
    g0 = outs["M0"]["gross"]
    mv6 = (g6 / g0.where(g0 > 0)).fillna(0) * mv_gross(outs["M0"], preps["fdr"], g0.index)
    rows.insert(6, summarize("M6  M0 + portfolio volatility target 8%/yr", d6, None, gross=g6, mv=mv6))
    curves["M6"] = d6

    comp = pd.DataFrame(rows)
    best = comp.sort_values("sharpe", ascending=False).iloc[0]
    best_key = best.method.split()[0]
    print(comp.to_string(index=False))
    print("best:", best.method)

    # Final version: the method with the highest Sharpe. Its positions add up to at most 100% of capital (at entry notional), so scale by 1.8x:
    # not 2x, because prices move after entry and gross leverage at market value ends up higher than at entry (M7 peaks at 1.10x); 2x would exceed 200%.
    spec = {k: (ps, fn, cl) for k, _, ps, fn, cl in specs}
    ps, fn, cl = spec[best_key] if best_key in spec else spec["M0"]
    pk = preps["tier2" if ps is tier2 else "fdr"]
    mult = 1.8 if best.max_gross_leverage <= 1.0 + 1e-9 else 1.0
    LOG.clear()
    o_fin = run(ps, gate_factory(lambda c, j, z: mult * fn(c, j, z), corr_limit=cl, name="final"), pk)
    d_fin, g_fin = o_fin["daily"], o_fin["gross"]
    mv_fin = mv_gross(o_fin, pk, d_fin.index)
    pd.DataFrame(LOG, columns=["run", "k", "day", "leg1", "leg2", "rejected_because"]).to_csv(RES / "gate_log_final.csv", index=False)
    fin = summarize(f"FINAL  {best_key} x {mult:g} (market-value gross stays under 200%)", d_fin, o_fin, gross=g_fin, mv=mv_fin)
    comp = pd.concat([comp, pd.DataFrame([fin])], ignore_index=True)
    comp.to_csv(RES / "comparison.csv", index=False)
    print(pd.DataFrame([fin]).to_string(index=False))

    # robustness: how much better the best method is than M0, and whether that holds up
    rob = []
    w8 = WS[8]
    in8 = (d_fin.index >= pd.Timestamp(w8["trade_start"])) & (d_fin.index <= pd.Timestamp(w8["trade_end"]))
    for key in ["M0", best_key]:
        dd = curves[key]
        rob.append(dict(method=key, sharpe=round(sharpe(dd), 3), sharpe_without_window_8_aug_oct_2019=round(sharpe(dd[~in8]), 3)))
    bs = block_bootstrap_sharpe([curves[best_key], curves["M0"]])
    diff = bs[:, 0] - bs[:, 1]
    keys = [k for k in curves]
    null = block_bootstrap_sharpe([(curves[k] - curves[k][curves[k] != 0].mean()).where(curves[k] != 0, 0.0) for k in keys])
    luck_best = null.max(axis=1)
    robust = pd.DataFrame(rob)
    robust.to_csv(RES / "robustness_by_method.csv", index=False)
    stats = pd.DataFrame([dict(
        comparison=f"{best_key} minus M0",
        sharpe_difference=round(float(sharpe(curves[best_key]) - sharpe(curves["M0"])), 3),
        bootstrap_5th_pct=round(float(np.percentile(diff, 5)), 3), bootstrap_95th_pct=round(float(np.percentile(diff, 95)), 3),
        share_of_resamples_at_or_below_0=round(float((diff <= 0).mean()), 3),
        luck_best_of_methods_median=round(float(np.median(luck_best)), 3),
        luck_best_of_methods_beats_our_best_pct=round(100 * float((luck_best >= sharpe(curves[best_key])).mean()), 1))])
    stats.to_csv(RES / "robustness_stats.csv", index=False)
    print(robust.to_string(index=False))
    print(stats.T.to_string())

    pd.DataFrame({**curves, "FINAL": d_fin}).to_csv(RES / "daily_returns.csv")
    o_fin["trades"].to_csv(RES / "final_trades.csv", index=False)
    yearly(d_fin).to_csv(RES / "final_yearly.csv")
    pd.DataFrame({"gross_at_entry_notional": g_fin, "gross_at_market_value": mv_fin}).to_csv(RES / "final_gross.csv")
    print(yearly(d_fin).to_string())

    names = {r.method.split()[0]: r.method for r in comp.itertuples()}
    plot_equity({k: curves[k] for k in ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"]}, d_fin, names, best_key)
    plot_sharpe(comp)
    plot_leverage(mv_fin, best_key)


def plot_equity(curves, d_fin, names, best_key):
    cols = dict(M0=INK2, M1=ORANGE, M2=PURPLE, M3=GREEN, M4=RED, M5="#b08a2e", M6="#5aa9e6", M7=GRAY, M8="#d9a0c8")
    fig, ax = plt.subplots(figsize=(10, 4.6), facecolor="white")
    style(ax)
    for k, d in curves.items():
        ax.plot(d.index, (1 + d.fillna(0)).cumprod(), color=cols[k], lw=1.0, alpha=0.9, label=names[k])
    ax.plot(d_fin.index, (1 + d_fin.fillna(0)).cumprod(), color=BLUE, lw=2.2, label=names["FINAL"])
    ax.axhline(1, color=MUTED, lw=0.7)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"${v:.2f}"))
    ax.legend(frameon=False, fontsize=7, loc="upper left", ncol=1)
    ax.set_title("Growth of $1: same Phase 3 signals, different ways of sizing each trade (after all costs)", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "equity.png", dpi=130)
    plt.close(fig)


def plot_sharpe(comp):
    fig, ax = plt.subplots(figsize=(10, 5.0), facecolor="white")
    style(ax)
    y = np.arange(len(comp))[::-1]
    ax.barh(y + 0.25, comp.sharpe, 0.25, color=BLUE, label="whole period 2017-08 to 2026-07")
    ax.barh(y, comp.sharpe_2017_2021, 0.25, color=GRAY, label="2017-2021")
    ax.barh(y - 0.25, comp.sharpe_2022_2026, 0.25, color=ORANGE, label="2022-2026")
    for yy, v in zip(y, comp.sharpe):
        ax.text(v + 0.03 if v >= 0 else 0.03, yy + 0.25, f"{v:.2f}".replace("-", "−"), va="center", fontsize=7.5, color=INK2)
    ax.axvline(0, color=INK2, lw=0.8)
    short = {"M0": "M0 equal share of capital (Phase 3)", "M1": "M1 fixed 25% per trade", "M2": "M2 inverse volatility",
             "M3": "M3 conviction (|z|)", "M4": "M4 evidence tiers (adds weaker pairs)", "M5": "M5 adaptive half-Kelly",
             "M6": "M6 M0 + volatility target 8%", "M7": "M7 M0 + correlation limit 0.7",
             "M8": "M8 M1 + correlation limit 0.7", "FINAL": "FINAL: M7 x 1.8 (gross <= 200%)"}
    ax.set_yticks(y, [short.get(m.split()[0], m) for m in comp.method], fontsize=8)
    ax.set_xlabel("Sharpe ratio")
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    ax.set_title("Sharpe by sizing method", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "sharpe_by_method.png", dpi=130)
    plt.close(fig)


def plot_leverage(g, best_key):
    fig, ax = plt.subplots(figsize=(10, 3.4), facecolor="white")
    style(ax)
    ax.fill_between(g.index, 0, g.values, color=BLUE, alpha=0.35, lw=0)
    ax.plot(g.index, g.values, color=BLUE, lw=0.7)
    ax.axhline(GROSS_LIMIT, color=ORANGE, ls="--", lw=1.2)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{plain(100 * v)}%"))
    ax.set_ylabel("gross exposure")
    ax.set_title(f"Phase 4 final: long + short exposure at market value, % of capital (dashed = 200% limit); "
                 f"average {100 * g.mean():.0f}%, peak {100 * g.max():.0f}%",
                 loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "leverage.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
