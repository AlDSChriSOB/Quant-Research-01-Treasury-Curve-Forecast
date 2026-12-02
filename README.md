# R01 | US Treasury curve forecast lab

Open `index.html` offline to view the result. This is a research portfolio project, not a trading strategy.

## Reproduction
Use Python 3.10 or later, install `numpy>=1.26,<3`, and run `python run.py`. The bundled snapshot contains four H.15 yield series from 2015–2025, restricted to complete matched dates. Run `python run.py --refresh` to re-fetch the provider. This is a fixed question and historical cutoff, not a live market feed. Hashes of both metrics and forecast CSV matched across independent passes.

## Result
On 148 non-overlapping 2023–2025 forecasts, no change achieved 6.824 bp MAE, ridge achieved 6.865 bp, and five-day momentum achieved 10.514 bp. The paired four-forecast-block bootstrap interval for ridge minus no change was −0.297 to +0.370 bp. There is no convincing evidence of a ridge improvement here.

## Boundary
Daily end-of-observation features, a single historical data vintage, model selection on 2020–2022, and walk-forward fitting that excludes training targets not yet observed at each forecast date. Confidence intervals are conditional on the predictions and do not include all model-selection uncertainty. No trades or asset P&L are estimated.
