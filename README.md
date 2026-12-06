# Statistical-arbitrage pairs trading on the S&P 500

A pairs-trading research project on point-in-time S&P 500 constituents, August 2016 to July 2026: survivorship-bias-aware data, cointegration-based pair selection, a walk-forward backtest with realistic costs, parameter tuning with a luck test, and capital allocation experiments.

**Start here: [`WORKFLOW.md`](WORKFLOW.md).** It covers the whole pipeline: what each phase does, how to run it, the results and conclusions.

| Phase | Folder | Content |
|---|---|---|
| 0 Data cleaning + EDA | [`phase0/`](phase0/README.md) | survivorship-bias-free price data, verified against outside sources |
| 1 Pair selection + cointegration | [`phase1/`](phase1/README.md) | GICS groups, two-way Engle-Granger tests |
| 2 Backtest + walk-forward | [`phase2/`](phase2/README.md) | single-pair backtest, hand checks, rolling walk-forward |
| 2.5 Execution realism | [`phase2_5/`](phase2_5/README.md) | realistic costs, borrow fees, half-life, dead band, cooldown |
| 3 Tuning + diagnostics | [`phase3/`](phase3/README.md) | grid over 6–18-month look-backs; FDR-corrected pairs; checks on pair usage, data, forced exits, costs and turnover |
| 4 Capital allocation | [`phase4/`](phase4/README.md) | 9 sizing methods compared; correlation limit; 200% leverage cap |

Code shared by all phases is in [`shared/`](shared/): data loading, cointegration tests, the backtest engine.

## Results in brief

- Using every pair Phase 1 selects, the method does not make money after costs, however the parameters are tuned (Sharpe around 0).
- The reason is that about half of those pairs are statistical luck. Trading only pairs that pass a false discovery rate (FDR) correction:
  - Phase 3 Sharpe 0.79;
  - Phase 4, with a correlation limit and positions scaled by 1.8, Sharpe 0.91 (+6.6% a year).
- But almost all the return comes from 2022–2026 and there are few trades; counting every combination tried, the result cannot yet be told apart from luck. See [`WORKFLOW.md`](WORKFLOW.md), section 5.

## Set-up

```bash
python3.11 -m venv venv
venv/bin/pip install -r requirements.txt
```

The price data (`phase0/data/`, about 180 MB) is not included. Run the 8 Phase 0 steps in [`phase0/README.md`](phase0/README.md) to download and rebuild it, then the scripts listed in [`WORKFLOW.md`](WORKFLOW.md), section 3. The results and figures from the full run are included in each phase's `results/` and `figures/` folders.
