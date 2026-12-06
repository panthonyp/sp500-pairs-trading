"""Phase 3 step 2: diagnostics. Each is run on both "Phase 3 rules + all pairs" and "the final Phase 3 strategy (FDR pairs)":

1. How many of the selected pairs actually trade? (Too few pairs could explain the low volatility of the equal-weight portfolio.)
   Per period: pairs selected, pairs that traded, average number open per day, gross leverage (long + short notional / capital).
2. Data checks:
   a. Recompute every trade's P&L independently from raw adjusted prices and compare with the engine (difference should be 0).
   b. Any days with missing prices while a position is open.
   c. Days with "unchanged" prices (identical to the previous day) while open, and runs of 3+ such days (a sign of halts / bad data).
   d. Single-day moves above 20% while open, listed one by one and matched against the anomaly list hand-checked in Phase 0.
3. Forced exits: spinoffs, index removals and delistings must close at the close of the day BEFORE the event; everything closes on the last day of the trading period. Checked trade by trade.
4. Costs and turnover: profit before costs, trading costs, borrow fees, what is left after costs; annual traded value as a multiple of capital.
5. Exit reasons: signal exit, forced exit at period end, stop-loss, corporate event: how many trades of each and their average P&L.
6. Entry/exit plots:
   a. Actual trades for a few pairs: prices, Z-score, entry / exit points.
   b. Average P&L path after entry: on day 1, 2, ... after entry, how much the spread position made on average (before costs), compared with one round-trip cost.
7. Why 15-18-month look-backs do worse: a look-back longer than 1 year reaches back before the formation period, but alpha and beta were fitted on formation data only;
   before formation the spread sits further from its mean and is more volatile, which biases the Z-score's mean and standard deviation.

Outputs: phase3/results/diag_*.csv; phase3/figures/pair_usage.png, costs.png, exit_reasons.png,
      entry_exit_examples.png, after_entry.png

  venv/bin/python phase3/code/2_diagnostics.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from shared.data import FORM_LEN, load_panel, phase_dirs, windows  # noqa: E402
from shared.engine import Rules, walk_forward  # noqa: E402
from shared.plot import BLUE, GRAY, GREEN, INK2, MUTED, ORANGE, PURPLE, RED, plain, style  # noqa: E402

RES, FIG = phase_dirs("phase3")
C = json.loads((RES / "chosen.json").read_text())
RULES = Rules(lookback=C["lookback"], entry=C["entry"], exit=C["exit"], stop=C["stop"], cooldown=C["cooldown"],
              cost_bps=C["cost_bps"], borrow_annual=C["borrow_annual"])
REASON_COL = {"signal": GREEN, "end of period": ORANGE, "stop-loss": RED, "spinoff": GRAY, "left the index": GRAY,
              "no price (delisted)": GRAY}
REASON_TXT = {"signal": "converged: z back near 0", "end of period": "forced: 3-month period ended",
              "stop-loss": "stop-loss", "spinoff": "forced: spinoff tomorrow", "left the index": "forced: leaves S&P 500 tomorrow",
              "no price (delisted)": "forced: delisted tomorrow"}
WS = {w["k"]: w for w in windows()}


def pct(v, p=None):
    return f"{plain(v)}%"


# ------------------------------------------------------------------ 1. pair usage
def pair_usage(out, pairs):
    tr = out["trades"]
    rows = []
    for k, w in WS.items():
        t = tr[tr.k == k] if len(tr) else tr
        d = out["open"].loc[str(w["trade_start"]):str(w["trade_end"])]
        n = int((pairs.k == k).sum())
        rows.append(dict(k=k, trade_start=w["trade_start"], selected=n, traded=int(t.j.nunique()) if len(t) else 0,
                         trades=len(t), avg_open_per_day=round(float(d.mean()), 2), max_open=int(d.max()),
                         avg_gross_exposure=round(float(out["gross"].loc[d.index].mean()), 3)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 2-3. data and forced exits
def validate(out, preps, r):
    """Recompute every trade's net P&L from raw adjusted prices (independent of the engine's day loop)."""
    px = load_panel()["px"]
    c, fee = r.cost_bps / 1e4, r.borrow_annual / 252
    errs, nan_open, zero_days, days, runs3 = [], 0, 0, 0, 0
    for tt in out["trades"].itertuples():
        pr = preps[tt.k]
        beta = pr["pairs"].beta.values[tt.j]
        w1, w2 = 1 / (1 + beta), beta / (1 + beta)
        d0, d1 = pr["dates"][tt.open_i], pr["dates"][tt.close_i]
        a, b = px[tt.leg1].loc[d0:d1].to_numpy(), px[tt.leg2].loc[d0:d1].to_numpy()
        nan_open += int(np.isnan(a).any() or np.isnan(b).any())
        v1, v2 = w1 * a / a[0], w2 * b / b[0]
        gross = tt.side * ((v1[-1] - w1) - (v2[-1] - w2))
        borrow = fee * (v2 if tt.side > 0 else v1)[1:].sum()
        errs.append(abs(gross - borrow - c - c * (v1[-1] + v2[-1]) - tt.pnl))
        for s in (a, b):
            z = np.diff(s) == 0
            days += len(z)
            zero_days += int(z.sum())
            run = 0
            for v in z:
                run = run + 1 if v else 0
                runs3 += run == 3
    return dict(trades_checked=len(errs), max_abs_pnl_error=float(max(errs)) if errs else 0.0,
                trades_with_missing_price_while_open=nan_open, leg_days_held=days,
                unchanged_price_days_pct=round(100 * zero_days / max(days, 1), 3), runs_of_3_unchanged_days=runs3)


def big_moves(out, preps, thresh=0.20):
    px = load_panel()["px"]
    ret = px.pct_change(fill_method=None)
    fl = pd.read_csv(ROOT / "phase0" / "hand_checked" / "flag_reviews.csv", comment="#", parse_dates=["date"])
    rows = []
    for tt in out["trades"].itertuples():
        dates = preps[tt.k]["dates"]
        for leg in (tt.leg1, tt.leg2):
            rr = ret[leg].loc[dates[tt.open_i]:dates[tt.close_i]].iloc[1:]
            for d, v in rr[rr.abs() > thresh].items():
                f = fl[(fl.asset_id == leg) & (fl.date == d)]
                rows.append(dict(window=tt.k, pair=f"{tt.leg1}/{tt.leg2}", leg=leg, date=d.date(), move_pct=round(100 * v, 1),
                                 trade_pnl_pct=round(100 * tt.pnl, 2),
                                 phase0_check=f"{f.verdict.iloc[0]}: {f.explanation.iloc[0]}" if len(f) else
                                 "below Phase 0's 40% flag level"))
    return pd.DataFrame(rows)


def forced_exits(out, preps):
    rows = []
    t = out["trades"]
    for tt in t[t.reason.isin(["spinoff", "left the index", "no price (delisted)"])].itertuples():
        pr = preps[tt.k]
        nxt = tt.close_i + 1
        ok = nxt < len(pr["dates"]) and bool(pr["blocked"][nxt, tt.j]) and not bool(pr["blocked"][tt.close_i, tt.j])
        rows.append(dict(window=tt.k, pair=f"{tt.leg1}/{tt.leg2}", reason=tt.reason, closed_on=pr["dates"][tt.close_i].date(),
                         event_on=pr["dates"][nxt].date() if nxt < len(pr["dates"]) else None, closed_the_day_before=ok,
                         pnl_pct=round(100 * tt.pnl, 2)))
    eop = t[t.reason == "end of period"]
    last_ok = all(tt.close_i == len(preps[tt.k]["dates"]) - 1 for tt in eop.itertuples())
    return pd.DataFrame(rows), last_ok


# ------------------------------------------------------------------ 4-5. costs, exit reasons
def costs(out):
    per, d = out["periods"], out["daily"]
    yrs = len(d) / 252
    tr = out["trades"]
    cost, bor, net = float(per.cost.sum()), float(per.borrow.sum()), float(d.sum())
    gross = net + cost + bor
    traded = cost / (RULES.cost_bps / 1e4)      # cost = cost_bps per unit traded, so traded value = cost / rate (exact)
    return dict(gross_pnl_before_costs_pct_per_year=round(100 * gross / yrs, 3), trading_costs_pct_per_year=round(100 * cost / yrs, 3),
                borrow_fees_pct_per_year=round(100 * bor / yrs, 3), net_pnl_pct_per_year=round(100 * net / yrs, 3),
                costs_as_pct_of_gross_pnl=round(100 * (cost + bor) / gross, 1) if gross > 0 else None,
                turnover_x_capital_per_year=round(traded / yrs, 2), round_trips=len(tr),
                avg_gross_exposure=round(float(out["gross"].mean()), 3))


def exit_reasons(out):
    tr = out["trades"]
    g = tr.groupby("reason")
    t = pd.DataFrame(dict(trades=g.size(), share_pct=(100 * g.size() / len(tr)).round(1),
                          avg_pnl_pct=(100 * g.pnl.mean()).round(2), win_rate_pct=(100 * g.pnl.apply(lambda x: (x > 0).mean())).round(1),
                          avg_days_held=g.days.mean().round(1),
                          contribution_to_portfolio_pct=(100 * g.apply(lambda x: (x.pnl * x.weight * x["size"]).sum())).round(2)))
    return t.sort_values("trades", ascending=False)


# ------------------------------------------------------------------ 7. lookback distortion
def lookback_distortion(pairs):
    rows = []
    preps = {}
    for L in (126, 189, 252, 315, 378):
        n2, n, mean_off, sd_ratio = 0, 0, [], []
        for k, w in WS.items():
            pk = pairs[pairs.k == k]
            if not len(pk):
                continue
            if k not in preps:
                from shared.engine import prepare
                preps[k] = prepare(w, pk, (126, 189, 252, 315, 378))
            z = preps[k]["z"][L]
            ok = ~np.isnan(z)
            n2 += int((np.abs(z[ok]) >= 2).sum())
            n += int(ok.sum())
        rows.append(dict(lookback_months={126: 6, 189: 9, 252: 12, 315: 15, 378: 18}[L], lookback_days=L,
                         share_of_pair_days_with_abs_z_at_least_2_pct=round(100 * n2 / n, 1)))
    # how the spread behaves BEFORE the formation window (alpha/beta were fitted on the formation window only)
    P = load_panel()
    ratios, offs = [], []
    for k, w in WS.items():
        if w["f0"] < 126:
            continue
        pk = pairs[pairs.k == k]
        for p in pk.itertuples():
            s_pre = (P["logp"][p.leg1] - p.alpha - p.beta * P["logp"][p.leg2]).iloc[w["f0"] - 126:w["f0"]].dropna()
            if len(s_pre) > 100:
                ratios.append(s_pre.std() / p.spread_std)
                offs.append(abs(s_pre.mean() - p.spread_mean) / p.spread_std)
    extra = dict(pre_formation_spread_std_vs_formation_median=round(float(np.median(ratios)), 2),
                 pre_formation_spread_mean_offset_in_formation_sds_median=round(float(np.median(offs)), 2))
    return pd.DataFrame(rows), extra


# ------------------------------------------------------------------ figures
def fig_pair_usage(ua, uf):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2), facecolor="white", sharex=True)
    for ax, u, nm in [(axes[0], ua, "All Phase 1 pairs"), (axes[1], uf, "Phase 3 final: FDR-corrected pairs")]:
        style(ax)
        x = np.arange(len(u))
        ax.bar(x, u.selected, color="#d9e6f7", label="pairs selected in the formation year")
        ax.bar(x, u.traded, width=0.5, color=BLUE, label="of which traded at least once")
        ax.plot(x, u.avg_open_per_day, color=ORANGE, marker="o", ms=3, lw=1.2, label="average number open on a day")
        ax.set_ylabel("pairs")
        tot_sel, tot_tr = u.selected.sum(), u.traded.sum()
        ax.set_title(f"{nm}: {u.selected.mean():.1f} selected per period, {100 * tot_tr / max(tot_sel, 1):.0f}% of them traded, "
                     f"{u.avg_open_per_day.mean():.1f} open on an average day", loc="left", fontsize=9.5)
        ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    axes[1].set_xticks(x[::4], [str(d)[:7] for d in ua.trade_start.iloc[::4]])
    axes[1].set_xlabel("start of the 3-month trading period")
    fig.tight_layout()
    fig.savefig(FIG / "pair_usage.png", dpi=130)
    plt.close(fig)


def fig_costs(ca, cf):
    labels = ["P&L before costs", "trading costs", "borrow fees", "P&L after costs"]
    keys = ["gross_pnl_before_costs_pct_per_year", "trading_costs_pct_per_year", "borrow_fees_pct_per_year", "net_pnl_pct_per_year"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), facecolor="white")
    for ax, c, nm in [(axes[0], ca, "All Phase 1 pairs"), (axes[1], cf, "Phase 3 final: FDR pairs")]:
        style(ax)
        vals = [c[keys[0]], -c[keys[1]], -c[keys[2]], c[keys[3]]]
        cols = [BLUE, RED, RED, GREEN if vals[3] > 0 else RED]
        ax.bar(range(4), vals, color=cols)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:+.2f}%".replace("-", "−"), ha="center", va="bottom" if v >= 0 else "top", fontsize=8, color=INK2)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(range(4), labels, fontsize=7.5)
        ax.yaxis.set_major_formatter(FuncFormatter(pct))
        lo, hi = min(vals + [0]), max(vals + [0])
        ax.set_ylim(lo - 0.25 * (hi - lo) - 0.05, hi + 0.25 * (hi - lo) + 0.05)
        ax.set_title(f"{nm}\nturnover {c['turnover_x_capital_per_year']:.1f}x capital per year", loc="left", fontsize=9)
    fig.suptitle("Where the money goes, % of capital per year", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "costs.png", dpi=130)
    plt.close(fig)


def fig_exit_reasons(ea, ef):
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.2), facecolor="white")
    for ax, e, nm in [(axes[0], ea, "All Phase 1 pairs"), (axes[1], ef, "Phase 3 final: FDR pairs")]:
        style(ax)
        e = e.sort_values("trades")
        y = np.arange(len(e))
        ax.barh(y, e.avg_pnl_pct, color=[REASON_COL.get(r, GRAY) for r in e.index])
        lo, hi = min(e.avg_pnl_pct.min(), 0), max(e.avg_pnl_pct.max(), 0)
        for i, (r, row) in enumerate(e.iterrows()):
            ax.text(max(row.avg_pnl_pct, 0) + 0.15, i, f"{row.avg_pnl_pct:+.2f}%  ({int(row.trades):,} trades)".replace("-", "−"),
                    va="center", ha="left", fontsize=7.5, color=INK2)
        ax.set_yticks(y, [REASON_TXT.get(r, r) for r in e.index], fontsize=7.5)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.xaxis.set_major_formatter(FuncFormatter(pct))
        ax.set_xlim(lo - 0.5, hi + 4.2)
        ax.set_title(nm, loc="left", fontsize=9.5)
        ax.set_xlabel("average P&L per trade, after costs")
    fig.suptitle("How trades end", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "exit_reasons.png", dpi=130)
    plt.close(fig)


def after_entry(out, preps, H=42):
    curves = []
    for tt in out["trades"].itertuples():
        pr = preps[tt.k]
        p1, p2 = pr["p1"][:, tt.j], pr["p2"][:, tt.j]
        beta = pr["pairs"].beta.values[tt.j]
        w1, w2 = 1 / (1 + beta), beta / (1 + beta)
        e = tt.open_i
        h = min(H, len(p1) - 1 - e)
        c = np.full(H + 1, np.nan)
        c[:h + 1] = tt.side * (w1 * (p1[e:e + h + 1] / p1[e] - 1) - w2 * (p2[e:e + h + 1] / p2[e] - 1))
        curves.append(c)
    C = np.array(curves)
    return np.nanmean(C, axis=0) * 1e4, np.sum(~np.isnan(C), axis=0)


def fig_after_entry(ma, na, mf, nf):
    fig, ax = plt.subplots(figsize=(9, 3.8), facecolor="white")
    style(ax)
    ax.plot(range(len(ma)), ma, color=GRAY, lw=1.6, label=f"all Phase 1 pairs ({na[0]:,} trades)")
    ax.plot(range(len(mf)), mf, color=BLUE, lw=2, label=f"Phase 3 final, FDR pairs ({nf[0]:,} trades)")
    ax.axhline(2 * RULES.cost_bps, color=ORANGE, ls="--", lw=1.2, label=f"one round trip of costs ({2 * RULES.cost_bps:.0f} bp)")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("trading days after the entry trade")
    ax.set_ylabel("average P&L before costs, bp")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("After an entry, how much does the spread pay back on average? (each trade followed to day 42 or period end)",
                 loc="left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIG / "after_entry.png", dpi=130)
    plt.close(fig)


def fig_examples(out, preps, picks):
    P = load_panel()
    n = len(picks)
    fig, axes = plt.subplots(2 * n, 1, figsize=(10, 3.0 * n), facecolor="white",
                             gridspec_kw=dict(height_ratios=[1, 1.1] * n))
    for q, (k, j) in enumerate(picks):
        pr = preps[k]
        w = WS[k]
        dates = pr["dates"]
        z = pr["z"][RULES.lookback][:, j]
        pair = pr["pairs"].iloc[j]
        a1, a2 = axes[2 * q], axes[2 * q + 1]
        style(a1)
        style(a2)
        p1 = P["px"][pair.leg1].loc[dates]
        p2 = P["px"][pair.leg2].loc[dates]
        a1.plot(dates, p1 / p1.iloc[0], color=BLUE, lw=1.2, label=f"{pair.leg1} (leg 1)")
        a1.plot(dates, p2 / p2.iloc[0], color=PURPLE, lw=1.2, label=f"{pair.leg2} (leg 2)")
        a1.set_ylabel("price, day 1 = 1", fontsize=8)
        a1.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
        t = out["trades"]
        t = t[(t.k == k) & (t.j == j)]
        a1.set_title(f"{pair.leg1} / {pair.leg2}  ·  trading period {w['trade_start']} to {w['trade_end']}  ·  "
                     f"{len(t)} trade(s), {100 * t.pnl.sum():+.1f}% on this pair".replace("+-", "−"), loc="left", fontsize=9)
        a2.plot(dates, z, color=INK2, lw=1.1)
        for v in (RULES.entry, -RULES.entry):
            a2.axhline(v, color=GRAY, lw=0.9, ls="--")
        for v in (RULES.exit, -RULES.exit):
            a2.axhline(v, color=GRAY, lw=0.8, ls=":")
        a2.axhline(0, color=GRAY, lw=0.5)
        for tt in t.itertuples():
            sig = max(tt.open_i - 1, 0)
            a2.axvspan(dates[tt.open_i], dates[tt.close_i], color=GREEN if tt.pnl > 0 else RED, alpha=0.08, zorder=0)
            a2.scatter([dates[sig]], [z[sig]], marker="^" if tt.side > 0 else "v", s=50, color=BLUE, zorder=5)
            a2.scatter([dates[tt.close_i]], [z[tt.close_i]], marker="o", s=42, color=REASON_COL.get(tt.reason, GRAY), zorder=5)
        a2.set_ylabel("z-score", fontsize=8)
        a2.set_xlim(dates[0], dates[-1])
        a1.set_xlim(dates[0], dates[-1])
    handles = [Line2D([], [], marker="^", ls="", color=BLUE, label="signal: z below −2, buy leg 1 / sell leg 2"),
               Line2D([], [], marker="v", ls="", color=BLUE, label="signal: z above +2, sell leg 1 / buy leg 2"),
               Line2D([], [], marker="o", ls="", color=GREEN, label=f"exit: z back inside ±{RULES.exit}"),
               Line2D([], [], marker="o", ls="", color=ORANGE, label="exit: forced at period end"),
               Line2D([], [], color=GRAY, ls="--", label=f"entry lines ±{RULES.entry}")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("How the Phase 3 rule trades: signal at today's close, trade at tomorrow's close (shaded = position open)",
                 x=0.01, ha="left", y=1.04, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG / "entry_exit_examples.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    pairs = pd.read_csv(ROOT / "phase1" / "results" / "pairs_selected.csv")
    fdr = pd.read_csv(RES / "pairs_fdr.csv")
    preps_a, preps_f = {}, {}
    out_a = walk_forward(pairs, RULES, preps=preps_a)
    out_f = walk_forward(fdr, RULES, preps=preps_f)

    ua, uf = pair_usage(out_a, pairs), pair_usage(out_f, fdr)
    pd.concat([ua.assign(pairs="all Phase 1 pairs"), uf.assign(pairs="FDR pairs")]).to_csv(RES / "diag_pair_usage.csv", index=False)
    summ = pd.DataFrame([dict(pairs=nm, selected_per_period=round(u.selected.mean(), 1),
                              pct_of_selected_that_traded=round(100 * u.traded.sum() / u.selected.sum(), 1),
                              avg_open_per_day=round(u.avg_open_per_day.mean(), 1), avg_gross_exposure=round(u.avg_gross_exposure.mean(), 3),
                              periods_without_any_trade=int((u.trades == 0).sum()))
                         for nm, u in [("all Phase 1 pairs", ua), ("FDR pairs", uf)]])
    summ.to_csv(RES / "diag_pair_usage_summary.csv", index=False)
    print(summ.to_string(index=False))

    val = pd.DataFrame([dict(pairs="all Phase 1 pairs", **validate(out_a, preps_a, RULES)),
                        dict(pairs="FDR pairs", **validate(out_f, preps_f, RULES))])
    fe_a, last_a = forced_exits(out_a, preps_a)
    fe_f, last_f = forced_exits(out_f, preps_f)
    val["forced_event_exits"] = [len(fe_a), len(fe_f)]
    val["all_closed_the_day_before_the_event"] = [bool(fe_a.closed_the_day_before.all()) if len(fe_a) else True,
                                                  bool(fe_f.closed_the_day_before.all()) if len(fe_f) else True]
    val["all_period_end_exits_on_last_day"] = [last_a, last_f]
    val.to_csv(RES / "diag_data_validation.csv", index=False)
    pd.concat([fe_a.assign(pairs="all Phase 1 pairs"), fe_f.assign(pairs="FDR pairs")]).to_csv(RES / "diag_forced_exits.csv", index=False)
    bm = pd.concat([big_moves(out_a, preps_a).assign(pairs="all Phase 1 pairs"), big_moves(out_f, preps_f).assign(pairs="FDR pairs")])
    bm.to_csv(RES / "diag_big_moves.csv", index=False)
    print(val.T.to_string())
    print(f"single-day leg moves > 20% while a position was open: {len(bm)} ({(bm.pairs == 'FDR pairs').sum()} in the FDR strategy)")
    print(bm[bm.pairs == "FDR pairs"].to_string(index=False))

    ca, cf = costs(out_a), costs(out_f)
    pd.DataFrame([dict(pairs="all Phase 1 pairs", **ca), dict(pairs="FDR pairs", **cf)]).to_csv(RES / "diag_costs_turnover.csv", index=False)
    print(pd.DataFrame([ca, cf], index=["all", "fdr"]).T.to_string())
    ea, ef = exit_reasons(out_a), exit_reasons(out_f)
    pd.concat([ea.assign(pairs="all Phase 1 pairs"), ef.assign(pairs="FDR pairs")]).to_csv(RES / "diag_exit_reasons.csv")
    print(ea.to_string())
    print(ef.to_string())

    ld, extra = lookback_distortion(pairs)
    ld.to_csv(RES / "diag_lookback_distortion.csv", index=False)
    pd.DataFrame([extra]).to_csv(RES / "diag_pre_formation_spread.csv", index=False)
    print(ld.to_string(index=False))
    print(extra)

    ma, na = after_entry(out_a, preps_a)
    mf, nf = after_entry(out_f, preps_f)
    pd.DataFrame({"days_after_entry": range(len(ma)), "all_pairs_bp": ma.round(2), "all_pairs_trades": na,
                  "fdr_pairs_bp": mf.round(2), "fdr_pairs_trades": nf}).to_csv(RES / "diag_after_entry.csv", index=False)

    fig_pair_usage(ua, uf)
    fig_costs(ca, cf)
    fig_exit_reasons(ea, ef)
    fig_after_entry(ma, na, mf, nf)
    # examples from the final strategy: the pair-period closest to the median among converged trades,
    # the median period-end loser, and the pair-period with the most trades
    t = out_f["trades"]
    g = t.groupby(["k", "j"]).agg(n=("pnl", "size"), tot=("pnl", "sum"), last=("reason", "last"))
    conv = g[(g["last"] == "signal") & (g.n == 1)].sort_values("tot")
    loss = g[(g["last"] == "end of period") & (g.tot < 0)].sort_values("tot")
    multi = g[g.n >= 2].sort_values("tot")
    picks = [conv.index[len(conv) // 2], loss.index[len(loss) // 2]]
    if len(multi):
        picks.append(multi.index[len(multi) // 2])
    fig_examples(out_f, preps_f, picks)
    print("example pair-periods:", picks)


if __name__ == "__main__":
    main()
