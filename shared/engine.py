"""Shared: the pairs-trading backtest engine (used by every phase from Phase 2 on).

A "pair" = two stocks leg1, leg2, with spread = log P1 - alpha - beta * log P2 (alpha and beta come from the formation period and stay fixed while trading).

Rules (at each day's close):
  Z = rolling_z(spread, lookback)       today's spread minus its mean up to yesterday, divided by the standard deviation (no look-ahead)
  Z >= +entry  -> short the spread: sell leg1, buy leg2        Z <= -entry -> long the spread: buy leg1, sell leg2
  a long closes when Z rises back to >= -exit; a short closes when Z falls back to <= +exit (exit=0 means crossing the mean)
  optional stop-loss: close a long when Z <= -stop, a short when Z >= stop; optional cooldown: no new entry for cooldown trading days after a close
Execution: decide at today's close -> fill at tomorrow's close (exec_lag=1, the "wait one day" rule of Gatev et al., which avoids prices that could not have been traded).
Sizing: each pair gets 1 unit of capital, 1/(1+beta) in leg1 and beta/(1+beta) in leg2 (long + short sum to 1). Share counts stay fixed after entry (buy and hold).
Forced exits (at the close of the day BEFORE the event; all of these events are announced in advance):
  - either stock has a spinoff ex-date (spinoff_day), leaves the S&P 500, or has no price (delisted / acquired)
  - the last day of the trading period
  A pair that had such an event is not traded again this period (spec: re-estimate the hedge ratio in the next formation period).
Costs: cost_bps basis points per 1 unit of notional traded (about 1 unit to open and 1 to close);
      borrow fee: borrow_annual / 252 x short market value for each day held.
"""
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from shared.data import FORM_LEN, load_panel, windows
from shared.stats import rolling_z


@dataclass(frozen=True)
class Rules:
    entry: float = 2.0
    exit: float = 0.0
    stop: float | None = None
    lookback: int = 60
    cooldown: int = 0
    cost_bps: float = 2.0
    borrow_annual: float = 0.0
    exec_lag: int = 1          # only 1 is implemented (fill at tomorrow's close)
    label: str = field(default="", compare=False)

    def but(self, **kw):
        return replace(self, **kw)


def prepare(w, pairs, lookbacks=(60,), require_member=True):
    """Prepare one trading period's data (can be shared by several rule sets). pairs needs columns leg1, leg2, alpha, beta.
    require_member=False: do not force an exit when a stock leaves the index (used by an earlier Phase 6; no phase uses it now)."""
    P = load_panel()
    pairs = pairs.reset_index(drop=True)
    t0, t1 = w["t0"], w["t1"]
    s0 = max(0, t0 - max(lookbacks) - 2)       # for long look-backs (> 1 year) the earliest windows lack enough history, so start from the first day of data
    a, b = list(pairs.leg1), list(pairs.leg2)
    lp1 = P["logp"][a].iloc[s0:t1 + 1].to_numpy()
    lp2 = P["logp"][b].iloc[s0:t1 + 1].to_numpy()
    spread = pd.DataFrame(lp1 - pairs.alpha.values - pairs.beta.values * lp2)
    off = t0 - s0
    z = {L: rolling_z(spread, L, min_periods=min(L, FORM_LEN)).to_numpy()[off:] for L in lookbacks}
    sl = slice(t0, t1 + 1)
    p1, p2 = P["px"][a].iloc[sl].to_numpy(), P["px"][b].iloc[sl].to_numpy()
    sp = P["spin"][a].iloc[sl].to_numpy() | P["spin"][b].iloc[sl].to_numpy()
    nm = ~P["member"][a].iloc[sl].to_numpy() | ~P["member"][b].iloc[sl].to_numpy()
    if not require_member:
        nm = np.zeros_like(nm)
    na = np.isnan(p1) | np.isnan(p2)
    why = np.where(sp, "spinoff", np.where(na, "no price (delisted)", np.where(nm, "left the index", "")))
    beta = pairs.beta.values
    return dict(w=w, pairs=pairs, dates=P["dates"][sl], z=z, p1=p1, p2=p2, blocked=sp | nm | na, why=why,
                w1=1 / (1 + beta), w2=beta / (1 + beta),
                spread=spread.to_numpy()[off:])


def simulate(prep, r: Rules, gate=None):
    """Simulate all pairs in one trading period day by day (vectorised across pairs).
    gate (used in Phase 4): gate(i, cand, z_today, pos, size) -> {pair index: position size}; decides which entry signals may actually open, and how large.
      Position size = the trade's gross notional as a fraction of portfolio capital. Without a gate every pair has size 1.
    Returns dict(pnl = net return, days x pairs (in units of portfolio capital x position size), pos, size, cost, borrow, trades=DataFrame).
    In trades, pnl is the return per unit of position and size is the position size."""
    z, p1, p2, blk = prep["z"][r.lookback], prep["p1"], prep["p2"], prep["blocked"]
    w1, w2, why = prep["w1"], prep["w2"], prep["why"]
    T, n = p1.shape
    c, fee = r.cost_bps / 1e4, r.borrow_annual / 252
    size, size_pend = np.ones(n), np.ones(n)
    SIZE = np.zeros((T, n))
    pos, pend = np.zeros(n), np.zeros(n)
    pend_reason = np.full(n, "signal", dtype=object)
    e1, e2 = np.ones(n), np.ones(n)
    dead = blk[0].copy() if T else np.zeros(n, bool)
    cool = np.zeros(n, int)
    o_i, o_side, o_z = np.zeros(n, int), np.zeros(n), np.zeros(n)
    acc, acc_cost, last_z = np.zeros(n), np.zeros(n), np.full(n, np.nan)
    pnl, POS, COST, BOR = (np.zeros((T, n)) for _ in range(4))
    trades = []

    def close(mask, i, reasons):
        idx = np.nonzero(mask)[0]
        if not len(idx):
            return
        val = w1[idx] * p1[i, idx] / e1[idx] + w2[idx] * p2[i, idx] / e2[idx]
        cost = c * val
        pnl[i, idx] -= cost * size[idx]
        COST[i, idx] += cost * size[idx]
        for k, j in enumerate(idx):
            trades.append((j, o_side[j], o_i[j], i, o_z[j], reasons[j], acc[j] - cost[k], acc_cost[j] + cost[k], size[j]))
        pos[idx] = 0
        acc[idx] = acc_cost[idx] = 0
        cool[idx] = i + r.cooldown

    for i in range(T):
        # 1) P&L of open positions (yesterday's close -> today's close), net of the borrow fee
        if i > 0:
            o = pos != 0
            if o.any():
                g = pos * (w1 * (p1[i] - p1[i - 1]) / e1 - w2 * (p2[i] - p2[i - 1]) / e2)
                sv = np.where(pos > 0, w2 * p2[i] / e2, w1 * p1[i] / e1)
                g = np.where(o, np.nan_to_num(g), 0)
                b = np.where(o, fee * np.nan_to_num(sv), 0)
                pnl[i] += (g - b) * size
                BOR[i] += b * size
                acc[:] += g - b
        # 2) an event tomorrow, or today is the last day: force-close at today's close
        last = i == T - 1
        force = np.ones(n, bool) if last else blk[i + 1]
        if force.any():
            rs = np.full(n, "end of period", dtype=object) if last else why[i + 1].astype(object)
            close(force & (pos != 0), i, rs)
            if not last:
                dead |= blk[i + 1]
            pend[force] = 0
        # 3) execute yesterday's decision (fill at today's close)
        exe = ~dead & ~force & (pend != pos)
        close(exe & (pos != 0), i, pend_reason)
        op = exe & (pend != 0)
        if op.any():
            e1[op], e2[op] = p1[i, op], p2[i, op]
            size[op] = size_pend[op]
            pnl[i, op] -= c * size[op]
            COST[i, op] += c * size[op]
            pos[op] = pend[op]
            o_i[op], o_side[op], o_z[op] = i, pos[op], last_z[op]
            acc[op], acc_cost[op] = -c, c
        POS[i] = pos
        SIZE[i] = np.where(pos != 0, size, 0)
        # 4) at today's close, decide from Z whether to act tomorrow
        zi = z[i]
        live = ~dead & ~force & ~np.isnan(zi)
        new = pos.copy()
        reason = np.full(n, "signal", dtype=object)
        flat = live & (pos == 0) & (i >= cool)
        es, el = flat & (zi >= r.entry), flat & (zi <= -r.entry)
        if r.stop is not None:
            es &= zi < r.stop
            el &= zi > -r.stop
        new[es], new[el] = -1, 1
        lg, sh = live & (pos == 1), live & (pos == -1)
        ex = (lg & (zi >= -r.exit)) | (sh & (zi <= r.exit))
        st = np.zeros(n, bool)
        if r.stop is not None:
            st = ((lg & (zi <= -r.stop)) | (sh & (zi >= r.stop))) & ~ex
        new[ex | st] = 0
        reason[st] = "stop-loss"
        if gate is not None:
            cand = np.nonzero((pos == 0) & (new != 0))[0]
            if len(cand):
                ok = gate(i, cand, zi, new, pos, SIZE[i])
                for j in cand:
                    if j in ok:
                        size_pend[j] = ok[j]
                    else:
                        new[j] = 0
        pend, pend_reason, last_z = new, reason, np.where(np.isnan(zi), last_z, zi)

    tr = pd.DataFrame(trades, columns=["j", "side", "open_i", "close_i", "entry_z", "reason", "pnl", "cost", "size"])
    if len(tr):
        tr = tr.astype({"j": int, "open_i": int, "close_i": int})
        pr = prep["pairs"]
        tr["leg1"], tr["leg2"] = pr.leg1.values[tr.j], pr.leg2.values[tr.j]
        tr["open_date"], tr["close_date"] = prep["dates"][tr.open_i], prep["dates"][tr.close_i]
        tr["days"] = tr.close_i - tr.open_i
    return dict(pnl=pnl, pos=POS, size=SIZE, cost=COST, borrow=BOR, trades=tr)


def walk_forward(pairs, rules, lookbacks=None, preps=None, weight=None, gate_factory=None):
    """Run over all windows: each trading period uses the pairs selected in that window's formation period (pairs needs column k).
    Default portfolio = "committed capital": each period splits capital equally across the selected pairs (the share of a pair that is not open sits idle).
    weight(prep) can return a weight per pair (summing to 1).
    gate_factory(prep) -> gate: the Phase 4 portfolio rules (ranking, position size, leverage cap, correlation filter); position sizes
      are then already fractions of portfolio capital, so each pair's weight is 1.
    Returns dict(daily=daily returns, gross=daily gross leverage (long + short notional / capital), open=number of open pairs per day,
              trades, periods, preps)."""
    lookbacks = lookbacks or (rules.lookback,)
    preps = preps if preps is not None else {}
    daily, trades, per, gross, nopen = [], [], [], [], []
    for w in windows():
        pk = pairs[pairs.k == w["k"]]
        if w["k"] not in preps:
            preps[w["k"]] = prepare(w, pk, lookbacks) if len(pk) else None
        pr = preps[w["k"]]
        dates = load_panel()["dates"][w["t0"]:w["t1"] + 1]
        if pr is None:
            daily.append(pd.Series(0.0, index=dates))
            gross.append(pd.Series(0.0, index=dates))
            nopen.append(pd.Series(0, index=dates))
            per.append(dict(k=w["k"], trade_start=w["trade_start"], pairs=0, trades=0, ret=0.0, cost=0.0, borrow=0.0))
            continue
        if gate_factory is not None:
            res = simulate(pr, rules, gate=gate_factory(pr))
            wt = np.ones(len(pk))
        else:
            res = simulate(pr, rules)
            wt = weight(pr) if weight else np.full(len(pk), 1 / len(pk))
        d = pd.Series(res["pnl"] @ wt, index=dates)
        daily.append(d)
        gross.append(pd.Series(res["size"] @ wt, index=dates))
        nopen.append(pd.Series((res["pos"] != 0).sum(axis=1), index=dates))
        t = res["trades"].assign(k=w["k"], weight=wt[res["trades"].j] if len(res["trades"]) else [])
        trades.append(t)
        per.append(dict(k=w["k"], trade_start=w["trade_start"], pairs=len(pk), trades=len(t),
                        ret=float((1 + d).prod() - 1), cost=float(res["cost"].sum(axis=0) @ wt),
                        borrow=float(res["borrow"].sum(axis=0) @ wt)))
    return dict(daily=pd.concat(daily), gross=pd.concat(gross), open=pd.concat(nopen),
                trades=pd.concat(trades, ignore_index=True) if trades else pd.DataFrame(),
                periods=pd.DataFrame(per), preps=preps)


def metrics(daily, trades=None):
    """Annualised return, volatility, Sharpe (risk-free rate taken as 0), max drawdown, trade statistics."""
    r = daily.fillna(0)
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    out = dict(ann_return_pct=100 * (eq.iloc[-1] ** (1 / yrs) - 1), ann_vol_pct=100 * r.std() * np.sqrt(252),
               sharpe=r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan,
               max_drawdown_pct=100 * (eq / eq.cummax() - 1).min(), total_return_pct=100 * (eq.iloc[-1] - 1))
    if trades is not None and len(trades):
        out.update(trades=len(trades), hit_rate_pct=100 * (trades.pnl > 0).mean(), avg_days=trades.days.mean(),
                   avg_trade_pnl_bps=1e4 * trades.pnl.mean())
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}


def yearly(daily):
    r = daily.fillna(0)
    g = r.groupby(r.index.year)
    return pd.DataFrame({"return_pct": 100 * g.apply(lambda x: (1 + x).prod() - 1),
                         "sharpe": g.mean() / g.std() * np.sqrt(252),
                         "max_dd_pct": 100 * g.apply(lambda x: ((1 + x).cumprod() / (1 + x).cumprod().cummax() - 1).min())}).round(2)
