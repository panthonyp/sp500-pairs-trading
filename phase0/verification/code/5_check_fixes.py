"""Verification step 5: prove the fixes did what they should, and nothing else.

1. Corrected spinoff days: the panel's return now equals MarketWatch's return that day.
2. Every other day of those stocks: return unchanged (corrections only rescale history).
3. Exit table: which labels changed, and final prices now equal the as-traded price.

Needs the pre-fix files saved by hand before re-running Phase 0 (paths below).

  venv/bin/python phase0/verification/code/5_check_fixes.py <old exits.csv> <old adj_close.parquet>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))  # phase0/code, for config.py
from config import EVENTS, HAND, PANEL, TABLES  # noqa: E402
T = TABLES


def main(old_exits, old_adj):
    adj = pd.read_parquet(PANEL / "adj_close.parquet")
    old = pd.read_parquet(old_adj)
    mw = pd.read_csv(T / "F_marketwatch_comparison.csv")
    fixes = pd.read_csv(HAND / "price_corrections.csv", comment="#")
    rows = []
    for fx in fixes.itertuples():
        a, d = fx.yahoo_symbol, pd.Timestamp(fx.date)
        r_new = adj[a].pct_change(fill_method=None) * 100
        r_old = old[a].pct_change(fill_method=None) * 100
        m = mw[(mw.symbol == a) & (mw.event == fx.date)]
        other = (r_new - r_old).drop(d).abs().max()
        rows.append(dict(stock=a, date=fx.date, return_before_fix_pct=round(r_old[d], 2),
                         return_after_fix_pct=round(r_new[d], 2),
                         marketwatch_close_return_pct=round(m.event_return_mw_pct.iloc[0], 2) if len(m) else np.nan,
                         largest_change_on_any_other_day_pp=round(other, 6)))
    f1 = pd.DataFrame(rows)
    f1.to_csv(T / "J_fix_prices.csv", index=False)
    print(f1.to_string(index=False))
    untouched = [c for c in adj.columns if c not in set(fixes.yahoo_symbol)]
    same = np.allclose(adj[untouched].values, old[untouched].values, equal_nan=True)
    print("all other 689 assets unchanged:", same)

    eo = pd.read_csv(old_exits)
    en = pd.read_csv(EVENTS / "exits.csv")
    j = eo.merge(en, on=["asset_id", "exit_date"], how="outer", suffixes=("_old", "_new"), indicator=True)
    dropped = j[j._merge == "left_only"][["asset_id", "exit_date"]]
    both = j[j._merge == "both"]
    changed = both[both.exit_type_old != both.exit_type_new]
    f2 = changed[["asset_id", "ticker_new", "exit_date", "exit_type_old", "exit_type_new", "verified_reason", "source_url"]]
    f2 = f2.rename(columns={"ticker_new": "ticker"})
    f2.to_csv(T / "J_fix_exit_labels.csv", index=False)
    print(f"\nexits before {len(eo)} after {len(en)}; dropped: {dropped.values.tolist()}; labels changed: {len(changed)}")
    print(changed.groupby(["exit_type_old", "exit_type_new"]).size().to_string())

    e = pd.read_csv(T / "E_final_prices.csv")
    k = e.merge(en, on="asset_id")
    k = k[k.final_price_date_x.astype(str) == k.final_price_date_y.astype(str)]
    gap = (k.final_close - k.raw_close_as_traded).abs()
    print(f"\nfinal prices compared with the independently reconstructed as-traded price: {len(k)}; "
          f"max difference ${gap.max():.4f}")
    f3 = k[["asset_id", "final_price_date_x", "final_close_in_exits_csv", "final_close", "raw_close_as_traded"]]
    f3 = f3.rename(columns={"final_price_date_x": "final_price_date", "final_close_in_exits_csv": "old_final_close",
                            "final_close": "new_final_close"})
    f3[(f3.old_final_close - f3.new_final_close).abs() > 0.01].to_csv(T / "J_fix_final_prices.csv", index=False)
    print(f3[(f3.old_final_close - f3.new_final_close).abs() > 0.01].to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
