"""Shared settings and paths for the Phase 0 data pipeline.

Run every script from the project root, e.g. `venv/bin/python phase0/code/2_build_universe.py`.
Every folder the pipeline reads or writes is defined here, so moving a folder means editing only this file.
"""
from pathlib import Path

# Study window from the Phase 0 brief: Aug 2016 - Aug 2026. END is exclusive.
START = "2016-08-01"
END = "2026-08-01"

PHASE0 = Path(__file__).resolve().parent.parent   # <repository root>/phase0
ROOT = PHASE0.parent                              # project root (venv lives here)
HAND = PHASE0 / "hand_checked"     # hand-checked CSVs the pipeline applies (edit these, then re-run)
DATA = PHASE0 / "data"
RAW = DATA / "raw_downloads"       # untouched downloads (membership file, Wikipedia snapshots)
WIKI = RAW / "wikipedia"           # one HTML file per monthly Wikipedia revision
PRICES = DATA / "yahoo_prices"     # one parquet per Yahoo symbol (raw yfinance output, never edited)
UNIVERSE = DATA / "universe"       # membership intervals, monthly constituents, identity map, GICS
EVENTS = DATA / "corporate_actions"  # exits, spinoffs, ticker changes, anomaly flags
PANEL = DATA / "final_panel"       # the cleaned dataset Phase 1 uses
FIGURES = PHASE0 / "figures"       # coverage charts and plots of flagged stocks
VERIFY = PHASE0 / "verification" / "results"   # verification report, tables, per-stock charts
TABLES = VERIFY / "tables"

for p in (RAW, WIKI, UNIVERSE, PRICES, EVENTS, PANEL, FIGURES, TABLES):
    p.mkdir(parents=True, exist_ok=True)

# Wikipedia asks API clients to identify themselves.
USER_AGENT = "pairs-trading-research/0.1 (personal research script; python-requests)"

FJA_URL = ("https://raw.githubusercontent.com/fja05680/sp500/master/"
           "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv")
WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_PAGE = "List of S&P 500 companies"


def yahoo_symbol(ticker: str) -> str:
    """Index tickers use a dot for share classes (BRK.B); Yahoo uses a dash (BRK-B)."""
    return ticker.replace(".", "-")
