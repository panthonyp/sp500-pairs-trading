"""Verification step 4: put every check into one self-contained HTML report.

Reads phase0/verification/results/tables/*.csv (from check_internal.py, compare_marketwatch.py and the
web-source tables), draws two summary charts, embeds the 13 contact sheets and the charts of the
problem stocks, and writes phase0/verification/results/verification_report.html.

  venv/bin/python phase0/verification/code/4_build_report.py
"""
import base64
import html
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))  # phase0/code, for config.py
from config import VERIFY  # noqa: E402
V = VERIFY
T = V / "tables"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def img(path, alt, width="100%"):
    b = base64.b64encode(Path(path).read_bytes()).decode()
    return f'<img loading="lazy" alt="{html.escape(alt)}" src="data:image/png;base64,{b}" style="width:{width}">'


def link(u):
    if not isinstance(u, str) or not u.startswith("http"):
        return html.escape(str(u)) if isinstance(u, str) else ""
    host = u.split("/")[2].replace("www.", "")
    return f'<a href="{html.escape(u)}" target="_blank" rel="noopener">{html.escape(host)}</a>'


def table(df, cols=None, link_cols=(), cls=""):
    df = df.copy()
    if cols:
        df = df[[c for c in cols if c in df]]
    for c in df.columns:
        if c in link_cols:
            df[c] = df[c].map(link)
        else:
            df[c] = df[c].map(lambda x: "" if (isinstance(x, float) and np.isnan(x)) else html.escape(str(x)))
    head = "".join(f"<th>{html.escape(c)}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in df.values)
    return f'<div class="tw"><table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


# ------------------------------------------------------------------ charts
def vendor_chart():
    d = pd.read_csv(T / "F_marketwatch_daily.csv", parse_dates=["date"])
    picks = [("AAPL", "split 4:1", "AAPL 4-for-1 split: identical"),
             ("DXCM", "split 4:1", "DXCM split: both vendors say Jun 13"),
             ("GL", "big move", "GL −53% day: identical"),
             ("BIIB", "spinoff BIVV", "BIIB spinoff: Yahoo −6.2%, MarketWatch +1.8%"),
             ("APTV", "spinoff VGNT", "APTV spinoff: Yahoo −10.6%, MarketWatch +5.6%"),
             ("RTX", "spinoff CARR", "RTX/Carrier/Otis: Yahoo −7.8%, MarketWatch −1.6%")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.6), facecolor=SURFACE)
    for ax, (sym, key, title) in zip(axes.ravel(), picks):
        g = d[(d.symbol == sym) & d.tests.str.contains(key.split()[0])].sort_values("date")
        style(ax)
        y = g.Close / g.Close.iloc[-1] * 100
        m = g.mw_close / g.mw_close.iloc[-1] * 100
        ax.plot(g.date, m, color=ORANGE, lw=2.2, label="MarketWatch")
        ax.plot(g.date, y, color=BLUE, lw=1.4, ls="--", label="Yahoo")
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.tick_params(axis="x", labelrotation=30, labelsize=7)
    axes[0, 0].legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.suptitle("Close price, both vendors rescaled to 100 on the last day of each window. "
                 "Lines on top of each other = Yahoo agrees.", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = V / "fig_vendor_compare.png"
    fig.savefig(out, dpi=120, facecolor=SURFACE)
    plt.close(fig)
    return out


def spinoff_chart():
    t = pd.read_csv(T / "C_D_spinoffs.csv").dropna(subset=["gap_pct"])
    fig, ax = plt.subplots(figsize=(7.5, 5.2), facecolor=SURFACE)
    style(ax)
    ok = t.gap_pct.abs() <= 3
    lim = [0.4, 3.0]
    ax.plot(lim, lim, color=AXIS, lw=1)
    ax.scatter(t.implied_factor[ok], t.yahoo_factor[ok], s=34, color=BLUE, edgecolor=SURFACE, lw=1,
               label=f"within 3% ({int(ok.sum())})", zorder=3)
    ax.scatter(t.implied_factor[~ok], t.yahoo_factor[~ok], s=46, color=ORANGE, edgecolor=SURFACE, lw=1,
               label=f"off by more than 3% ({int((~ok).sum())})", zorder=4)
    for r in t[~ok].itertuples():
        ax.annotate(f"{r.parent} {r.ex_date[:4]} ({r.gap_pct:+.1f}%)", (r.implied_factor, r.yahoo_factor),
                    textcoords="offset points", xytext=(6, -3), fontsize=8, color=INK2)
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlim(*lim), ax.set_ylim(*lim)
    ticks = [0.5, 0.75, 1, 1.25, 1.5, 2, 3]
    ax.set_xticks(ticks, [str(x) for x in ticks]), ax.set_yticks(ticks, [str(x) for x in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Factor implied by the market (parent price, child's first-day price, ratio)", color=INK2, fontsize=9)
    ax.set_ylabel("Factor Yahoo booked", color=INK2, fontsize=9)
    ax.set_title(f"{len(t)} spinoffs: Yahoo's adjustment vs what the market says it should be",
                 color=INK, loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left")
    fig.tight_layout()
    out = V / "fig_spinoff_factors.png"
    fig.savefig(out, dpi=120, facecolor=SURFACE)
    plt.close(fig)
    return out


# ------------------------------------------------------------------ report
CSS = """
:root{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--line:#e1e0d9;--card:#ffffff;
--ok:#2f7d4f;--warn:#b46a00;--bad:#c83a3a;--accent:#2a78d6;--chip:#f1f0ec}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#141413;--ink:#f3f2ee;--ink2:#c9c7c0;
--muted:#9a978f;--line:#33322f;--card:#1c1c1a;--ok:#5fbf86;--warn:#e0a24a;--bad:#ef7b7b;--accent:#6aa6ef;--chip:#262624}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
main{max-width:1080px;margin:0 auto;padding:28px 16px 80px}
h1{font-size:28px;margin:0 0 4px}h2{font-size:21px;margin:44px 0 8px;padding-top:12px;border-top:1px solid var(--line)}
h3{font-size:16px;margin:24px 0 6px}p{margin:8px 0;max-width:78ch}.sub{color:var(--muted);margin:0 0 18px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin:18px 0}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px}
.tile b{display:block;font-size:22px}.tile span{color:var(--ink2);font-size:13px}
.tw{overflow-x:auto;margin:10px 0;border:1px solid var(--line);border-radius:8px}
table{border-collapse:collapse;width:100%;font-size:12.5px;background:var(--card)}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{position:sticky;top:0;background:var(--chip);font-weight:600;white-space:nowrap}
a{color:var(--accent)}.ok{color:var(--ok);font-weight:600}.warn{color:var(--warn);font-weight:600}
.bad{color:var(--bad);font-weight:600}.note{background:var(--chip);border-radius:8px;padding:10px 14px;margin:12px 0}
details{margin:10px 0}summary{cursor:pointer;color:var(--accent)}figure{margin:14px 0}
figcaption{color:var(--ink2);font-size:13px}img{border-radius:6px;border:1px solid var(--line);background:#fcfcfb}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px}
code{background:var(--chip);padding:1px 5px;border-radius:4px;font-size:13px}
"""


def main():
    fv, fs = vendor_chart(), spinoff_chart()
    ab = pd.read_csv(T / "A_B_ohlc_dividends.csv")
    mw = pd.read_csv(T / "F_marketwatch_comparison.csv")
    sp = pd.read_csv(T / "C_D_spinoffs.csv")
    fp = pd.read_csv(T / "E_final_prices.csv")
    spl = pd.concat([pd.read_csv(T / "G_splits_sources_part1.csv"), pd.read_csv(T / "G_splits_sources_part2.csv")])
    ex = pd.concat([pd.read_csv(T / "H_exits_sources_part1.csv"), pd.read_csv(T / "H_exits_sources_part2.csv")])
    mem = pd.read_csv(T / "I_membership_sources.csv")
    ev = pd.read_csv(T / "C2_spinoff_events_sources.csv")

    mw_ok = (mw.max_shape_dev_pct <= 0.1).sum()
    sp_c = sp.dropna(subset=["gap_pct"])
    sp_ok = int((sp_c.gap_pct.abs() <= 3).sum())
    ex_bad = ex[ex.our_reason_correct.astype(str).str.upper().str.startswith("N")]
    fp_bad = fp[(fp.final_close_in_exits_csv - fp.raw_close_as_traded).abs() > 0.01]
    mem_y = int((mem.match == "Y").sum())

    mw["verdict"] = np.where(mw.max_shape_dev_pct <= 0.1, "identical", "DIFFERENT")
    spl["date_match"] = spl.date_match.astype(str)
    spl.loc[spl.sym == "DXCM", "date_match"] = "Y (MarketWatch marks the split on 2022-06-13)"

    problems = pd.DataFrame([
        ("Yahoo missed a spinoff", "BIIB 2017-02-02 (Bioverativ)", "fake −8 pts that day (Yahoo −6.2%, MarketWatch +1.8%)", "history divided by MarketWatch's factor 1.08565 (phase0/hand_checked/price_corrections.csv)"),
        ("Yahoo missed a spinoff", "APTV 2026-04-01 (VGNT)", "fake −16 pts (Yahoo −10.6%, MarketWatch +5.6%)", "history divided by 1.18052"),
        ("Yahoo's spinoff factor too small", "RTX 2020-04-03 (Carrier + Otis, UTC/Raytheon merger)", "−6 pts (Yahoo −7.8%, MarketWatch −1.6%; factor 1.589 vs market-implied 1.893)", "history divided by 1.06699"),
        ("Yahoo counted a spinoff twice", "XRX 2017-01-03 (Conduent)", "Adj Close +37.6%; Close (+19.8%) matches MarketWatch, so the extra $2.98 'dividend' is the double count", "duplicate dividend adjustment undone in Adj Close"),
        ("Our exit labels wrong", "exits.csv: 26 of 195 rows + 1 fake exit", "13 size-based removals labelled acquired/merged or spinoff; 3 mergers labelled spinoff; 10 blank/unknown; KORS 2018 was a duplicate listing", "hand-checked phase0/hand_checked/exit_reviews.csv (102 rows with sources); phantom-exit rule in corporate_actions.py"),
        ("Our final prices in the wrong units", "exits.csv: 8 rows", "taken from Yahoo Close, which later split/spinoff bookings rescale (WYND $50 vs $111 traded; NKTR $260 vs $17)", "final_close = as-traded; final_close_yahoo keeps the panel's units"),
        ("Spinoff-day returns are fuzzy everywhere", "any spinoff ex-date", "even good bookings are off by up to ±5% (37 of 43 within 3%)", "phase0/data/final_panel/spinoff_day.parquet marks 72 parent ex-dates: drop those returns in Phase 1/2"),
    ], columns=["issue", "where", "size", "fix applied 2026-11-13"])
    fixp = pd.read_csv(T / "J_fix_prices.csv") if (T / "J_fix_prices.csv").exists() else None
    fixe = pd.read_csv(T / "J_fix_exit_labels.csv") if (T / "J_fix_exit_labels.csv").exists() else None

    oddities = pd.DataFrame([
        ("AIV", "jump at Dec 2020 spinoff", "factor 9.295 (spinoff took ~89% of value); MarketWatch has the same +16.1% day, so it's vendor-wide. AIV left the index 6 days later."),
        ("COO, AMCR", "kink near a split", "returns on the split days are normal (+2.9%, +0.1%); AMCR's −7.3% on 2026-01-16 is also in MarketWatch, so it's real"),
        ("HON", "drop on 2026-06-29", "spinoff + 1-for-2 reverse split on one day; Yahoo's 0.9535 matches the market-implied 0.9508; MarketWatch shows the same −6.4%"),
        ("OGN", "flat ~$13.5 for weeks at the end", "normal volume and tiny moves: the look of a pending cash takeover (not confirmed—search budget ran out)"),
        ("FDXF, HONA", "gap / odd start", "a few days of 'when-issued' trading before the listing, outside index membership"),
        ("PSKY", "empty panel", "Yahoo has only one day (2026-07-29) for a member of 246 days: part of the known coverage gap"),
        ("VRT", "flat line at start", "it was a SPAC trading at its $10 trust value before the Vertiv merger: real, and outside membership"),
        ("DD_1996", "short series", "only Aug 2016–Aug 2017 (E.I. du Pont's last year); identity question below"),
    ], columns=["stock", "what caught my eye", "explanation"])

    sheets = sorted((V / "contact_sheets").glob("page_*.png"))
    probs = [p for p in ["BIIB", "APTV", "RTX", "XRX", "DD_2017", "AIV"] if (V / "stocks" / f"{p}.png").exists()]

    h = []
    h.append(f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Phase 0 Verification</title><style>{CSS}</style></head><body><main>
<h1>Phase 0 data verification</h1>
<p class="sub">S&amp;P 500 point-in-time prices, Aug 2016 – Jul 2026 · checked 2026-11-13 · every number below is re-computable with the scripts in <code>phase0/verification/code/</code></p>
<p><b>Verdict.</b> Yahoo's prices are correct wherever I could check them against an independent vendor. Ordinary days,
splits, renames and huge one-day moves match MarketWatch to the cent. The errors cluster on <b>spinoff days</b>
(2 spinoffs missed, 1 counted twice, 1 adjusted too little) and in <b>our own exit table</b> (26 labels wrong or
blank, 1 fake exit, 8 final prices in the wrong units). <b>All of these are now fixed</b> (section 1), and each fix was
checked: the corrected days now equal MarketWatch's returns, and nothing else in the panel moved.</p>
<div class="tiles">
<div class="tile"><b>586</b><span>stocks plotted and looked at (13 overview pages + one chart each)</span></div>
<div class="tile"><b>{mw_ok} / {len(mw)}</b><span>MarketWatch windows identical in shape ({int(mw.days.sum())} stock-days compared)</span></div>
<div class="tile"><b>72 / 72</b><span>split ratios and dates confirmed by OCC memos, SEC filings or MarketWatch</span></div>
<div class="tile"><b>{sp_ok} / {len(sp_c)}</b><span>spinoff adjustments within 3% of the market-implied value</span></div>
<div class="tile"><b>{len(ex) - len(ex_bad)} / {len(ex)}</b><span>exit labels correct (M&amp;A, bankruptcy, size)</span></div>
<div class="tile"><b>{mem_y} / {len(mem)}</b><span>random index changes match S&amp;P's own announcement to the day</span></div>
<div class="tile"><b>{int(ab.dividends.sum()):,}</b><span>dividend adjustments re-computed; worst error 0.0001%</span></div>
</div>""")

    h.append("<h2>1. What was wrong, and how it was fixed</h2>")
    h.append("<p>Yahoo's raw downloads in <code>phase0/data/yahoo_prices/</code> are untouched. The corrections live in two hand-checked "
             "files (<code>phase0/hand_checked/price_corrections.csv</code>, <code>phase0/hand_checked/exit_reviews.csv</code>) that the pipeline applies, "
             "so every change is visible and can be undone.</p>")
    h.append(table(problems))
    if fixp is not None:
        h.append("<h3>Proof the price fixes worked</h3><p>The corrected day now has MarketWatch's return. The largest change on "
                 "any <i>other</i> day of these stocks is zero, and the other 689 assets are byte-for-byte the same as before.</p>")
        h.append(table(fixp))
    if fixe is not None:
        h.append(f"<details><summary>Show the {len(fixe)} exit labels that changed</summary>"
                 + table(fixe, link_cols=["source_url"]) + "</details>")

    h.append("<h2>2. Every stock, by eye</h2>")
    h.append("<p>I drew all 586 stocks with prices (blue = in the S&amp;P 500, gray = not; orange line = split; purple = spinoff booking) "
             "and looked through every page. These caught my eye, and each has an explanation:</p>")
    h.append(table(oddities))
    h.append("<p>One full-size chart per stock (Adj Close, split-only Close, volume, split/spinoff/flag markers) is in "
             "<code>phase0/verification/results/stocks/&lt;asset&gt;.png</code>. The problem stocks (BIIB, APTV, RTX, XRX drawn after the "
             "fix; the overview pages were drawn before it, but a one-day change is invisible at that size):</p><div class='grid2'>")
    for p in probs:
        h.append(f"<figure>{img(V / 'stocks' / f'{p}.png', p)}<figcaption>{p}</figcaption></figure>")
    h.append("</div><details><summary>Show all 13 overview pages (586 stocks)</summary>")
    for s in sheets:
        h.append(f"<figure>{img(s, s.stem)}</figure>")
    h.append("</details>")

    h.append("<h2>3. Against an independent vendor (MarketWatch)</h2>")
    h.append("<p>I read MarketWatch's public daily history (Dow Jones data, not Yahoo) for 38 windows of up to 20 trading days: every "
             "risky kind of day (splits, reverse splits, spinoffs, renames, the biggest crashes) plus random controls. Two vendors may "
             "scale old prices differently, so I compare the <i>shape</i>: the ratio Yahoo / MarketWatch should be flat inside a window. "
             "Stooq blocks scripts and Google Finance / TradingView only show charts, so MarketWatch was the usable outside series. "
             "MarketWatch has nothing for delisted names (tested with Twitter), so it cannot fill the missing-company gap.</p>")
    h.append(f"<figure>{img(fv, 'Yahoo vs MarketWatch')}<figcaption>Top row: typical agreement. Bottom row: the three spinoff days where Yahoo is wrong.</figcaption></figure>")
    h.append(table(mw, ["symbol", "tests", "event", "days", "max_shape_dev_pct", "max_return_gap_pp", "event_return_mw_pct",
                        "event_return_yahoo_adj_pct", "mw_split", "yahoo_split", "verdict"]))
    h.append("<p class='note'>The two small gaps not discussed elsewhere: LEN 2025-01-21 (both vendors adjust on the same day, with "
             "slightly different factors: 0.7 pts) and CPRI 2019-01-02 (1 pt on the KORS→CPRI rename day). Both are on corporate-action days.</p>")

    h.append("<h2>4. Splits</h2>")
    h.append("<p>All 72 forward/reverse splits that happened while the company was in the index. Sources are mostly OCC options-adjustment "
             "memos (the official notice that sets the ex-date) and SEC filings. I re-opened three sources myself (NVDA OCC memo, BKNG 8-K, "
             "the Goodyear S&amp;P release) and they say what the table says. The one disputed date (DXCM: news said June 10) is settled by "
             "MarketWatch, which marks the split on June 13 like Yahoo.</p>")
    h.append(f"<details><summary>Show all 72 splits with sources</summary>"
             f"{table(spl, ['sym', 'yahoo_date', 'yahoo_ratio', 'source_ratio', 'source_ex_date', 'ratio_match', 'date_match', 'source_url', 'evidence'], ['source_url'])}</details>")

    h.append("<h2>5. Spinoffs</h2>")
    h.append("<p>Yahoo turns a spinoff into a fractional 'split' f so the parent's chart has no fake drop. I re-derived what f should be "
             "from market prices: <code>f = P / (P − r × C)</code>, with P the parent's as-traded close the day before, r the child shares per "
             "parent share (from the company releases), C the child's first regular-way close.</p>")
    h.append(f"<figure>{img(fs, 'Spinoff factors')}<figcaption>Points on the diagonal = Yahoo's adjustment equals the market-implied one. "
             "DD 2019 includes a same-day 1-for-3 reverse split; HON 2026 a 1-for-2 one.</figcaption></figure>")
    h.append("<p><b>Bookings that went wrong:</b> RTX 2020 (factor 16% too small; UTC also merged with Raytheon that day) and J 2024 (5%). "
             "<b>Missed entirely:</b> BIIB 2017 and APTV 2026 (confirmed by MarketWatch). <b>Handled another way:</b> JCI 2016 was booked as a $4.70 "
             "'dividend' and HWM 2020 was rescaled silently, so both series are fine. VAR, CTXS, TGNA and K have no Yahoo data at all. "
             "<b>Counted twice:</b> XRX 2017. <b>Correction to my own earlier review:</b> I had called DD's +17.8% on 2019-06-03 an artifact. "
             "Yahoo's factor matches the market-implied one within 3.3% and MarketWatch shows the same jump, so most of that move may be real. "
             "I can't settle it without another source.</p>")
    h.append(table(sp.drop(columns=["note"], errors="ignore"),
                   ["parent", "ex_date", "children", "child_missing", "value_handed_out_pct", "yahoo_factor", "implied_factor", "gap_pct",
                    "adj_close_return_on_ex_date_pct"]))
    h.append("<details><summary>Show the web check of the 24 odd or missed bookings</summary>"
             + table(ev, ["group", "parent", "yahoo_date", "yahoo_factor", "event_type", "child", "ratio_child_per_parent", "ex_date",
                          "source_url", "evidence"], ["source_url"]) +
             "<p>Note: this check said LEN 2025-01-21 was the wrong date. That claim is wrong: for small distributions under T+1 settlement "
             "the ex-date is the record date, and MarketWatch also adjusts on 2025-01-21.</p></details>")

    h.append("<h2>6. Mergers, acquisitions and other exits</h2>")
    h.append(f"<p>All {len(ex)} exits labelled acquired/merged, bankrupt, delisted or unknown were checked against S&amp;P DJI announcements, "
             "company releases and SEC filings. True reasons: " + ", ".join(f"{k} {v}" for k, v in ex.true_reason.value_counts().items()) +
             ". The labels below are wrong or blank. The cause: our exit reason text was taken from a Wikipedia row that also describes the "
             "company <i>added</i> that day (e.g. Pitney Bowes got 'CBOE acquires BATS').</p>")
    h.append(table(ex_bad, ["ticker", "name", "exit_date", "our_exit_type", "true_reason", "acquirer", "consideration", "source_url", "notes"],
                   ["source_url"]))
    h.append("<h3>Final prices are in the wrong units</h3><p>exits.csv took the last price from Yahoo's Close. Yahoo rescales old Close values "
             "for every later split <i>and spinoff booking</i>, so for these rows the stored number is not what traded. The as-traded column "
             "undoes the later bookings. DD_1996's 66.65 is in DowDuPont-share units, not E.I. du Pont's.</p>")
    h.append(table(fp_bad))
    h.append("<p>The agents also found that for several acquisitions our exit date is the deal-closing day, a few days before S&amp;P's effective "
             "date (e.g. Time Warner 2018-06-15 vs 06-20). For trading, the closing day is the one that matters.</p>")
    h.append(f"<details><summary>Show all {len(ex)} exits with sources</summary>"
             + table(ex, ["ticker", "name", "exit_date", "our_exit_type", "true_reason", "our_reason_correct", "acquirer", "consideration",
                          "completion_date", "source_url", "notes"], ["source_url"]) + "</details>")

    h.append("<h2>7. Index membership: a random sample</h2>")
    h.append(f"<p>30 randomly chosen additions and removals (renames excluded), each looked up in S&amp;P DJI's own press release. "
             f"{mem_y} match to the day. FOX 2019 is one day off: the old Fox left a day after the new Fox took the ticker. PARA 2025 is unverified.</p>")
    h.append(table(mem, ["change", "ticker", "name", "our_date", "source_effective_date", "match", "counterpart", "source_url"], ["source_url"]))

    h.append("<h2>8. Yahoo's own arithmetic</h2>")
    h.append(f"<p><b>Dividends:</b> Adj Close / Close may only change on ex-dividend days, by exactly (1 − dividend / previous close). Across all "
             f"{len(ab)} files I re-computed {int(ab.dividends.sum()):,} dividend adjustments; the worst error is {ab.max_err_on_div_days.max():.6f} "
             f"and the factor never moves on any other day. <b>Prices:</b> no zero or negative prices; "
             f"{int(ab.high_low_violations.sum())} days in {int((ab.high_low_violations > 0).sum())} files (HUBB, UA) where the high is below the "
             "close by a rounding amount. <b>Special dividends</b> above 6% of the price (TransDigm, Baker Hughes $17.50, NortonLifeLock $12, Keurig "
             "Dr Pepper $103.75) are real events.</p>")

    h.append("<h2>9. What this could not verify</h2><ul>"
             "<li><b>DD_1996's identity.</b> Yahoo's and MarketWatch's DD history before the 2017 merger is one spliced series. I could not prove "
             "whether it is E.I. du Pont or Dow Chemical: the merger fixed the exchange ratio, so the two moved almost together. The web-search "
             "budget ran out before a closing-price check.</li>"
             "<li><b>The 107 companies with no prices.</b> MarketWatch doesn't have them either. This needs CRSP, Norgate or EODHD.</li>"
             "<li><b>It is a sample.</b> 452 stock-days were compared day by day; the other ~1.2 million were checked by Yahoo's internal "
             "consistency and by eye, not against a second vendor.</li>"
             "<li><b>Agent evidence varies.</b> Split dates rest on OCC memos and SEC filings. Some acquisition terms rest on search excerpts the "
             "agents couldn't open (marked in the table notes). I re-opened three sources myself.</li></ul>")
    h.append("<h2>10. Re-run it</h2><p><code>venv/bin/python phase0/verification/code/1_plot_every_stock.py</code> · "
             "<code>phase0/verification/code/2_check_internal.py</code> · <code>phase0/verification/code/3_compare_marketwatch.py</code> · "
             "<code>phase0/verification/code/4_build_report.py</code>. All tables are in <code>phase0/verification/results/tables/</code>.</p>")
    h.append("</main></body></html>")
    out = V / "verification_report.html"
    out.write_text("\n".join(h))
    print(out, f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
