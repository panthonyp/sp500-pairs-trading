"""Step 1a: download the raw reference data (resumable, safe to re-run).

  1. S&P 500 membership history (github.com/fja05680/sp500): the member list on
     every date the index changed, 1996 to today.
  2. Monthly snapshots of Wikipedia's "List of S&P 500 companies" page, taken from
     the page's revision history. Each snapshot gives, for the members at that time:
     ticker, company name, GICS sector and sub-industry, and SEC CIK. The CIK is a
     permanent company ID, which is how renamed and reused tickers get resolved later.
  3. The current version of that page (its "changes" table has names and reasons).
  4. Wikipedia's GICS page, for the code <-> name structure.

  venv/bin/python phase0/code/1_fetch_sources.py
"""
import time

import pandas as pd
import requests

from config import END, FJA_URL, RAW, START, USER_AGENT, WIKI, WIKI_API, WIKI_PAGE

S = requests.Session()
S.headers["User-Agent"] = USER_AGENT


def get(url, **params):
    for attempt in range(8):
        try:
            r = S.get(url, params=params or None, timeout=60)
            if r.status_code == 200:
                return r
            wait = float(r.headers.get("Retry-After", 0) or 0) or min(5 * 2 ** attempt, 300)
            print(f"  HTTP {r.status_code}, waiting {wait:.0f}s")
        except requests.RequestException as e:
            wait = min(5 * 2 ** attempt, 300)
            print(f"  {type(e).__name__}, waiting {wait:.0f}s")
        time.sleep(wait)
    raise RuntimeError(f"failed: {url} {params}")


def all_revisions(title, start, end):
    """Every revision of `title` between two timestamps -> DataFrame(revid, timestamp)."""
    rows, cont = [], {}
    while True:
        j = get(WIKI_API, action="query", prop="revisions", titles=title, rvlimit=500,
                rvstart=start, rvend=end, rvdir="newer", rvprop="ids|timestamp",
                format="json", formatversion=2, **cont).json()
        rows += j["query"]["pages"][0].get("revisions", [])
        if "continue" not in j:
            break
        cont = {"rvcontinue": j["continue"]["rvcontinue"]}
        time.sleep(1)
    df = pd.DataFrame(rows)[["revid", "timestamp"]]
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df


def parsed_html(revid=None, page=None):
    params = dict(action="parse", prop="text", format="json", formatversion=2)
    params.update(oldid=revid) if revid else params.update(page=page)
    return get(WIKI_API, **params).json()["parse"]["text"]


def main():
    # 1. membership history
    out = RAW / "sp500_membership_fja05680.csv"
    if not out.exists():
        out.write_bytes(get(FJA_URL).content)
    print("membership file:", out.name, f"{out.stat().st_size:,} bytes")

    # 2. month-end Wikipedia snapshots, one month either side of the window
    months = pd.date_range(pd.Timestamp(START) - pd.offsets.MonthEnd(1),
                           pd.Timestamp(END) + pd.offsets.MonthEnd(1), freq="ME")
    revs = all_revisions(WIKI_PAGE, (months[0] - pd.DateOffset(years=1)).strftime("%Y-%m-%dT00:00:00Z"),
                         months[-1].strftime("%Y-%m-%dT23:59:59Z"))
    print(f"  {len(revs):,} page revisions listed")
    for m in months:
        key = m.strftime("%Y-%m")
        if any(WIKI.glob(f"snap_{key}_*.html")):
            continue
        last = revs[revs.timestamp <= m + pd.Timedelta(hours=23, minutes=59)].iloc[-1]
        (WIKI / f"snap_{key}_{last.revid}.html").write_text(parsed_html(revid=int(last.revid)))
        print(f"  snapshot {key}: revision {last.revid} from {last.timestamp}")
        time.sleep(2)

    # 3. current page and 4. GICS structure page
    for name, page in [("current_sp500.html", WIKI_PAGE),
                       ("gics_structure.html", "Global Industry Classification Standard")]:
        p = WIKI / name
        if not p.exists():
            p.write_text(parsed_html(page=page))
            print("  saved", name)
    print("snapshots on disk:", len(list(WIKI.glob("snap_*.html"))))


if __name__ == "__main__":
    main()
