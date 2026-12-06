"""Phase 2 step 1: a "vectorised" backtest of a single pair (spec Phase 2 basic version), plus three checks.

1. Vectorised backtest: take the pair with the smallest p-value in formation period 0 (2016-08 to 2017-07), use that year's alpha and beta,
   then trade it continuously for the next 9 years: short the spread at Z>=+2, long at Z<=-2, close when Z crosses 0, 2 bp per unit traded.
   This is the spec's "track a single pair's P&L on one continuous timeline". It also shows why walk-forward is needed:
   the relationship between two stocks changes.
2. Hand check: run the same pair through shared/engine.py (the same engine the walk-forward uses),
   recompute the first 3 trades by formula from the entry and exit prices; they must match the engine exactly.
3. Random-walk test: 500 pairs of unrelated random walks (the spread does not mean-revert), traded at zero cost. Mean return should be about 0;
   removing the "fill one day later" rule (filling today's signal at today's close) makes money out of nothing: that is look-ahead bias.

Outputs: phase2/results/single_pair_*.csv, phase2/figures/single_pair.png

  venv/bin/python phase2/code/1_single_pair.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.data import load_panel, phase_dirs, windows  # noqa: E402
from shared.engine import Rules, metrics, prepare, simulate  # noqa: E402
from shared.plot import BLUE, GRAY, ORANGE, style  # noqa: E402
from shared.stats import rolling_z  # noqa: E402

RES, FIG = phase_dirs("phase2")
SEL = Path(__file__).resolve().parents[2] / "phase1" / "results" / "pairs_selected.csv"
COST_BPS = 2.0


def vectorized(p1, p2, alpha, beta, lookback=60, entry=2.0, cost_bps=COST_BPS, lag=1, cheat=False):
    """Fully vectorised version: signals via the ffill trick, position shifted then multiplied by the spread return (rebalanced daily to fixed weights).
    cheat=True shows the most common look-ahead mistake: computing Z with the mean and std of the WHOLE sample (peeking at the future)."""
    s = np.log(p1) - alpha - beta * np.log(p2)
    z = (s - s.mean()) / s.std() if cheat else rolling_z(s, lookback)
    sig = pd.Series(np.nan, index=s.index)
    sig[(z * z.shift(1) <= 0)] = 0           # crosses 0: close
    sig[z >= entry] = -1                    # spread too high: short the spread
    sig[z <= -entry] = 1                    # spread too low: long the spread
    target = sig.ffill().fillna(0)          # decision at today's close
    held = target.shift(lag).fillna(0)      # lag=1: fill at tomorrow's close
    w1, w2 = 1 / (1 + beta), beta / (1 + beta)
    spread_ret = w1 * p1.pct_change() - w2 * p2.pct_change()
    gross = held.shift(1).fillna(0) * spread_ret.fillna(0)    # a position earns the NEXT day's return
    cost = cost_bps / 1e4 * held.diff().abs().fillna(0)
    return pd.DataFrame(dict(z=z, target=target, held=held, pnl=gross - cost))


def main():
    P = load_panel()
    sel = pd.read_csv(SEL)
    w0 = windows()[0]
    r = sel[sel.k == 0].sort_values("p_max").iloc[0]
    print(f"pair {r.leg1}/{r.leg2}  p={r.p_max:.5f}  alpha={r.alpha:.3f}  beta={r.beta:.3f}")
    s0 = w0["t0"] - 70
    px = P["px"][[r.leg1, r.leg2]].iloc[s0:]
    end = px.dropna().index[-1]
    px = px.loc[:end]
    v = vectorized(px[r.leg1], px[r.leg2], r.alpha, r.beta).iloc[70:]
    mv = metrics(v.pnl)
    print("vectorized, continuous 2017-08 onward:", mv)

    # 2) run the same pair through the engine (trading period = everything after period 0) and check the first 3 trades
    w = dict(w0, t1=P["dates"].get_loc(end))
    prep = prepare(w, pd.DataFrame([r]), (60,))
    res = simulate(prep, Rules(entry=2, exit=0, lookback=60, cost_bps=COST_BPS))
    tr = res["trades"]
    eng = pd.Series(res["pnl"][:, 0], index=prep["dates"])
    print("engine (buy-and-hold legs, forced exits):", metrics(eng, tr))
    c = COST_BPS / 1e4
    chk = []
    for t in tr.head(3).itertuples():
        p1e, p2e = prep["p1"][t.open_i, 0], prep["p2"][t.open_i, 0]
        p1x, p2x = prep["p1"][t.close_i, 0], prep["p2"][t.close_i, 0]
        w1, w2 = 1 / (1 + r.beta), r.beta / (1 + r.beta)
        gross = t.side * (w1 * (p1x / p1e - 1) - w2 * (p2x / p2e - 1))
        costs = c * 1 + c * (w1 * p1x / p1e + w2 * p2x / p2e)
        chk.append(dict(open_date=t.open_date.date(), close_date=t.close_date.date(), side="long spread" if t.side > 0 else "short spread",
                        entry_z=round(t.entry_z, 2), leg1_open=round(p1e, 4), leg1_close=round(p1x, 4),
                        leg2_open=round(p2e, 4), leg2_close=round(p2x, 4), by_hand_pnl_pct=round(100 * (gross - costs), 4),
                        engine_pnl_pct=round(100 * t.pnl, 4), match=bool(abs(gross - costs - t.pnl) < 1e-9), reason=t.reason))
    chk = pd.DataFrame(chk)
    chk.to_csv(RES / "single_pair_hand_check.csv", index=False)
    print(chk.to_string(index=False))
    pd.DataFrame([dict(version="vectorized (constant weights)", **mv), dict(version="engine (buy-and-hold)", **metrics(eng, tr))]
                 ).to_csv(RES / "single_pair_metrics.csv", index=False)
    tr.to_csv(RES / "single_pair_trades.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), facecolor="white", sharex=True)
    style(ax1), style(ax2)
    ax1.plot(v.index, v.z, color=BLUE, lw=0.8)
    for k_ in (-2, 0, 2):
        ax1.axhline(k_, color=ORANGE if k_ else GRAY, lw=1, ls="--")
    ax1.set_title(f"{r.leg1}/{r.leg2}: rolling Z-score of the spread (alpha, beta fitted once, Aug 2016 - Jul 2017)", loc="left", fontsize=10)
    ax2.plot(v.index, (1 + v.pnl).cumprod(), color=BLUE, lw=1.4, label="vectorized (constant weights)")
    ax2.plot(eng.index, (1 + eng).cumprod(), color=ORANGE, lw=1.2, ls="--", label="engine (buy-and-hold legs)")
    ax2.set_title("Growth of $1 trading only this pair, 2 bp per unit traded", loc="left", fontsize=10)
    ax2.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "single_pair.png", dpi=120)
    plt.close(fig)

    # 3) random walks: a spread with no mean reversion, so the strategy should not make money
    rng = np.random.default_rng(7)
    res_lag, res_cheat = [], []
    idx = pd.RangeIndex(1000)
    for _ in range(500):
        p1 = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.015, 1000))), index=idx)
        p2 = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.015, 1000))), index=idx)
        res_lag.append(vectorized(p1, p2, 0.0, 1.0, cost_bps=0, lag=1).pnl.iloc[70:].mean())
        res_cheat.append(vectorized(p1, p2, 0.0, 1.0, cost_bps=0, lag=1, cheat=True).pnl.iloc[70:].mean())
    rl, rc = np.array(res_lag), np.array(res_cheat)
    out = pd.DataFrame([
        dict(test="random walks, rolling Z (shift 1), trade next close: our rule", mean_daily_bps=1e4 * rl.mean(),
             t_stat=rl.mean() / rl.std() * np.sqrt(len(rl))),
        dict(test="random walks, Z from the whole sample's mean/std: lookahead bug", mean_daily_bps=1e4 * rc.mean(),
             t_stat=rc.mean() / rc.std() * np.sqrt(len(rc)))]).round(3)
    out.to_csv(RES / "single_pair_random_walk_test.csv", index=False)
    print(out.to_string(index=False))

    # 4) the reverse: a spread that really mean-reverts (half-life about 4 days); the engine must clearly make money -> proves buy/sell directions are not flipped
    n, T, L, off = 200, 400, 60, 100
    lp2 = np.cumsum(rng.normal(0, 0.012, (T, n)), axis=0) + 4
    e = np.zeros((T, n))
    for t in range(1, T):
        e[t] = 0.85 * e[t - 1] + rng.normal(0, 0.01, n)
    lp1 = 0.1 + lp2 + e
    z = rolling_z(pd.DataFrame(lp1 - 0.1 - lp2), L).to_numpy()
    fake = dict(z={L: z[off:]}, p1=np.exp(lp1[off:]), p2=np.exp(lp2[off:]), blocked=np.zeros((T - off, n), bool),
                why=np.full((T - off, n), ""), w1=np.full(n, 0.5), w2=np.full(n, 0.5),
                pairs=pd.DataFrame(dict(leg1=["A"] * n, leg2=["B"] * n)), dates=pd.RangeIndex(T - off))
    rows = []
    for cost in (0.0, 4.0):
        res = simulate(fake, Rules(entry=2, exit=0, lookback=L, cost_bps=cost))
        d = res["pnl"].mean(axis=1)
        rows.append(dict(test=f"200 truly mean-reverting pairs (half-life ~4 days), cost {cost:g} bp",
                         mean_daily_bps=round(1e4 * res["pnl"].mean(), 3), sharpe=round(d.mean() / d.std() * np.sqrt(252), 2),
                         trades=len(res["trades"]), hit_rate_pct=round(100 * (res["trades"].pnl > 0).mean(), 1)))
    syn = pd.DataFrame(rows)
    syn.to_csv(RES / "engine_synthetic_test.csv", index=False)
    print(syn.to_string(index=False))


if __name__ == "__main__":
    main()
