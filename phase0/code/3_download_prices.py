"""Step 2: download daily prices from yfinance for every Yahoo symbol in the identity map.

Replaces the original download_prices.py. Same idea (one parquet per symbol,
resumable, backs off when rate-limited), but it reads the identity map instead of a
flat ticker list, so a company is fetched once under its latest symbol (FB -> META).

Per symbol -> phase0/data/yahoo_prices/{SYMBOL}.parquet with Open/High/Low/Close/Adj Close/Volume/
Dividends/Stock Splits (auto_adjust=False). Yahoo's Close is split-adjusted but not
dividend-adjusted; Adj Close is both. Every attempt is logged in
phase0/data/yahoo_prices/_download_log.csv; symbols that returned nothing are retried on the next run.

For symbols that belong to companies no longer in the index, it also stores Yahoo's
company name (phase0/data/yahoo_prices/_yahoo_names.csv) so verify_identity.py can catch tickers
that now belong to a different company.

  venv/bin/python phase0/code/3_download_prices.py              # everything not yet downloaded
  venv/bin/python phase0/code/3_download_prices.py --limit 3    # smoke test
  venv/bin/python phase0/code/3_download_prices.py --symbols AAPL BRK-B
"""
import argparse
import logging
import random
import time

import pandas as pd
import yfinance as yf

from config import END, PRICES, START, UNIVERSE

logging.getLogger("yfinance").setLevel(logging.CRITICAL)  # we log outcomes ourselves
LOG = PRICES / "_download_log.csv"
NAMES = PRICES / "_yahoo_names.csv"


def is_rate_limit(e):
    s = f"{type(e).__name__} {e}"
    return "RateLimit" in s or "Too Many Requests" in s or "Rate limited" in s


def fetch(sym, backoff):
    """-> (DataFrame or None, error text, backoff). Retries rate limits and one empty reply."""
    empty_retry_done = False
    for _ in range(8):
        try:
            df = yf.Ticker(sym).history(start=START, end=END, auto_adjust=False, actions=True)
        except Exception as e:
            if is_rate_limit(e):
                backoff = min(backoff * 2, 120)
                print(f"    rate limited, sleeping {backoff:.0f}s", flush=True)
                time.sleep(backoff + random.uniform(0, 3))
                continue
            return None, f"{type(e).__name__}: {e}"[:200], backoff
        backoff = max(2.0, backoff / 2)       # recover after a good reply
        if df is not None and not df.empty:
            return df, "", backoff
        if empty_retry_done:                   # Yahoo really has nothing for this symbol
            return None, "no data", backoff
        empty_retry_done = True
        time.sleep(5)
    return None, "gave up after repeated rate limits", backoff


def yahoo_name(sym):
    for _ in range(4):
        try:
            info = yf.Ticker(sym).get_info()
            return info.get("longName") or info.get("shortName") or ""
        except Exception as e:
            if is_rate_limit(e):
                time.sleep(30)
                continue
            return ""
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only fetch the first N pending symbols")
    ap.add_argument("--symbols", nargs="+", help="explicit Yahoo symbols instead of the identity map")
    args = ap.parse_args()

    if args.symbols:
        symbols, idm = args.symbols, None
    else:
        idm = pd.read_csv(UNIVERSE / "identity_map.csv", parse_dates=["start", "end"])
        idm = idm[idm.yahoo_symbol.notna()]
        symbols = sorted(idm.yahoo_symbol.unique())
    done = {p.stem for p in PRICES.glob("*.parquet")}
    todo = [s for s in symbols if s not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(symbols)} symbols, {len(done & set(symbols))} already saved, fetching {len(todo)}", flush=True)

    log = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame(columns=["symbol", "status", "rows", "first", "last", "error", "when"])
    backoff, new = 2.0, []
    for n, sym in enumerate(todo, 1):
        df, err, backoff = fetch(sym, backoff)
        if df is None:
            new.append(dict(symbol=sym, status="failed", rows=0, first=None, last=None, error=err))
        else:
            df.index = df.index.tz_localize(None).normalize()
            df.index.name = "Date"
            df.to_parquet(PRICES / f"{sym}.parquet")
            new.append(dict(symbol=sym, status="ok", rows=len(df), first=df.index.min().date(),
                            last=df.index.max().date(), error=""))
        if n % 25 == 0 or args.limit or args.symbols:
            ok = sum(r["status"] == "ok" for r in new)
            print(f"  {n}/{len(todo)} saved={ok} failed={n - ok}", flush=True)
        time.sleep(1.0 + random.uniform(0, 0.5))

    if new:
        new = pd.DataFrame(new).assign(when=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"))
        log = pd.concat([log[~log.symbol.isin(new.symbol)], new], ignore_index=True)
        log.sort_values("symbol").to_csv(LOG, index=False)

    # Yahoo company names for symbols of companies that have left the index
    need = []
    if idm is not None:
        current = set(idm[idm.end.isna()].yahoo_symbol)
        have = set(pd.read_csv(NAMES).symbol) if NAMES.exists() else set()
        need = sorted({p.stem for p in PRICES.glob("*.parquet")} & set(symbols) - current - have)
    if need:
        print(f"fetching Yahoo company names for {len(need)} former-member symbols", flush=True)
        rows = []
        for sym in need:
            rows.append(dict(symbol=sym, yahoo_name=yahoo_name(sym)))
            time.sleep(1.0 + random.uniform(0, 0.5))
        out = pd.concat([pd.read_csv(NAMES) if NAMES.exists() else None, pd.DataFrame(rows)])
        out.to_csv(NAMES, index=False)

    log = pd.read_csv(LOG)
    failed = log[log.status != "ok"]
    print(f"done. on disk: {len(list(PRICES.glob('*.parquet')))}  failed ({len(failed)}): {', '.join(failed.symbol)}")


if __name__ == "__main__":
    main()
