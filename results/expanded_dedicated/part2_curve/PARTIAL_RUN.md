# Partial run (stopped 2026-12-12)

R/20 (600-split expanded holdout curve) was stopped after the data sources were extended (incidental_sources added);
191 of 600 splits had completed, all at the 1 % fraction (seeds as in R/20's grid). Their saved fits were re-scored with
`./run_R.sh R/20_expanded_holdout_curve.R 48 salvage` (fit_method = "cached": the original fit method / warnings were not
saved). Dataset: dedicated sources only (expanded_dataset/dedicated_sources). No other fraction was computed.
