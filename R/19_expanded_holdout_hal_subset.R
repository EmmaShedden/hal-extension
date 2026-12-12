# Head-to-head of the expanded-data cell holdout (R/18, REPORT 6.4) against the HAL-only Part 2 holdout (R/04, REPORT 4):
# the expanded refits are scored only on their held-out runs that belong to the original HAL dataset (origin == "HAL";
# these are exactly the 174 HAL runs / 172 cells of Part 2, same tasks and outcomes; no non-HAL run shares a HAL cell or
# a HAL benchmark x model x scaffold). No refitting: reads the saved per-run predictions of both analyses.
# Statistic, per split s: MAE_s = mean over the HAL runs r held out in s of 100 * |pred_r - obs_r|, where obs_r is the
# run's accuracy (share of its tasks solved) and pred_r the mean predicted success probability over its tasks. Reported:
# mean of MAE_s over the 20 splits per fraction, split SD, t 95% CI, and the Welch difference expanded - HAL-only.
# Usage: ./run_R.sh R/19_expanded_holdout_hal_subset.R
suppressMessages(source("R/expanded_common.R"))
outdir <- file.path(EXP_DIR, "part2")
e <- fread(file.path(outdir, "holdout_per_run.csv.gz"))[origin == "HAL"]
h <- fread(path("results/part2/main/holdout_per_run.csv"))
preds <- grep("^pred_", names(e), value = TRUE)
el <- melt(e, id.vars = c("run", "frac", "rep", "obs"), measure.vars = c("pred", preds), variable.name = "predictor", value.name = "p")
el[, predictor := fifelse(predictor == "pred", "refit", sub("^pred_", "", predictor))]
el[, abs_err_pp := 100 * abs(p - obs)]
split_e <- el[, .(mae = mean(abs_err_pp), n_runs = .N), by = .(frac, rep, predictor)]
split_h <- fread(path("results/part2/main/holdout_metrics.csv"))[, .(frac, rep, predictor, mae = run_mae_pp, n_runs)]
# check: the stored per-split refit MAE equals the one recomputed from the per-run file
chk <- merge(h[, .(m = mean(abs_err_pp)), by = .(frac, rep)], split_h[predictor == "refit"], by = c("frac", "rep"))
stopifnot(nrow(chk) == 60, max(abs(chk$m - chk$mae)) < 1e-9)
stopifnot(split_e[, .N, by = .(frac, predictor)]$N == 20, split_h[, .N, by = .(frac, predictor)]$N == 20)

ci <- function(x) { m <- mean(x); s <- sd(x); q <- qt(0.975, length(x) - 1) * s / sqrt(length(x)); c(m, s, m - q, m + q) }
summ <- function(dt, data) dt[, { v <- ci(mae); .(data = data, mae = v[1], sd = v[2], lo = v[3], hi = v[4],
                                               runs_mean = mean(n_runs), runs_min = min(n_runs), runs_max = max(n_runs)) },
                              by = .(frac, predictor)]
out <- rbind(summ(split_h, "HAL-only (R/04, c028)"), summ(split_e, sprintf("expanded (R/18, %s), HAL runs only", readLines(file.path(EXP_DIR, "selected_formula.txt"))[1])))
# Welch difference of the means, per predictor (independent splits)
diff <- merge(split_e, split_h, by = c("frac", "rep", "predictor"), suffixes = c("_e", "_h"))[
  , { t <- t.test(mae_e, mae_h); .(hal_only = mean(mae_h), expanded = mean(mae_e), diff = mean(mae_e) - mean(mae_h),
                                   lo = t$conf.int[1], hi = t$conf.int[2], p = t$p.value) }, by = .(predictor, frac)]
fwrite(out, file.path(outdir, "holdout_hal_subset.csv")); fwrite(diff, file.path(outdir, "holdout_hal_subset_diff.csv"))
options(width = 200); print(out[order(predictor != "refit", predictor, frac, data)], digits = 3); print(diff, digits = 3)
