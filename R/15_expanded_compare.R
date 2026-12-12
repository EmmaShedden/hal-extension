# Expanded dataset, Part 2 (REPORT.md 6.2): compare the original Part 1 fit (c028 on the 174 HAL paper runs) with
#  (a) the selected expanded model and (b) the same c028 formula refit on the expanded data (like-for-like).
# Outputs results/expanded/compare/*.csv. Usage: ./run_R.sh R/15_expanded_compare.R
source("R/expanded_common.R"); source("R/metrics.R")
out <- file.path(EXP_DIR, "compare"); dir.create(out, showWarnings = FALSE)
m0 <- readRDS(path("fits/candidates/c028.Rds"))                       # original Part 1 (PF-3 selection)
sel_id <- readLines(file.path(EXP_DIR, "selected_formula.txt"))[1]
m1 <- readRDS(file.path(EXP_FITS, "selected_model.Rds"))              # expanded, selected
m2 <- readRDS(file.path(EXP_FITS, "candidates", "c028.Rds"))          # expanded, same formula as m0
stopifnot(identical(gsub("success|cbind\\(k, n - k\\)", "Y", deparse1(formula(m0), collapse = "")),
                    gsub("success|cbind\\(k, n - k\\)", "Y", deparse1(formula(m2), collapse = ""))))
s0 <- readRDS(path("results/scaling.Rds")); s1 <- readRDS(file.path(EXP_DIR, "scaling.Rds"))
M <- list(original_c028 = m0, expanded_selected = m1, expanded_c028 = m2)
S <- list(original_c028 = s0, expanded_selected = s1, expanded_c028 = s1)

# ---- fixed effects side by side; release terms also per year (coefficient / 2-SD scale) where the transform is linear
fe <- rbindlist(lapply(names(M), function(k) {
  m <- M[[k]]; b <- fixef(m); se <- sqrt(diag(as.matrix(vcov(m))))
  per_year <- ifelse(grepl("release_years_z", names(b)), 1 / S[[k]]$release_years[["scale"]], NA)
  data.table(fit = k, term = names(b), est = b, se = se, p = 2 * pnorm(-abs(b / se)), est_per_year = b * per_year, se_per_year = se * per_year)
}))
fwrite(fe, file.path(out, "fixed_effects_side_by_side.csv"))

# ---- variance components
vc <- rbindlist(lapply(names(M), function(k) { v <- as.data.table(VarCorr(M[[k]])); v[, share := vcov / (sum(vcov) + pi^2 / 3)]; v[, .(fit = k, grp, sd = sdcor, share)] }))
fwrite(vc, file.path(out, "variance_components.csv"))

# ---- BLUPs of shared levels (model, scaffold, task, interactions): correlation and mean abs difference vs the original.
# Original task labels are "<benchmark>::<id>"; expanded labels use the task set ("SWE-bench Verified Mini" -> "SWE-bench Verified").
fix_task <- function(x) sub("^SWE-bench Verified Mini::", "SWE-bench Verified::", x)
fix_scaf <- function(x) gsub("Scicode ", "SciCode ", x)
runs_map <- fread(file.path(EXP_DATA, "analysis_runs.csv"))[, .(run_key, run_id)]
bl <- rbindlist(lapply(c("expanded_selected", "expanded_c028"), function(k) {
  r0 <- ranef(m0); r1 <- ranef(M[[k]])
  rbindlist(lapply(intersect(names(r0), names(r1)), function(g) {
    a <- data.table(level = rownames(r0[[g]]), b0 = r0[[g]][, 1]); b <- data.table(level = rownames(r1[[g]]), b1 = r1[[g]][, 1])
    if (g == "task") a[, level := fix_task(level)]
    if (g == "run") b[, level := runs_map$run_id[match(level, runs_map$run_key)]]
    a[, level := fix_scaf(level)]
    x <- merge(a, b, by = "level")
    data.table(fit = k, term = g, n_original = nrow(a), n_expanded = nrow(b), n_shared = nrow(x),
               cor = if (nrow(x) > 2) cor(x$b0, x$b1) else NA_real_, mean_abs_diff = mean(abs(x$b0 - x$b1)))
  }))
}))
fwrite(bl, file.path(out, "blup_agreement.csv"))

# ---- HAL subset: how each fit reproduces the 174 HAL paper runs (conditional and fixed-only predictions)
L0 <- load_analysis_data("paper", scaling = s0); d0 <- L0$d
d0$p0 <- predict(m0, type = "response"); d0$p0f <- predict(m0, type = "response", re.form = NA)
pr <- readRDS(file.path(EXP_FITS, "pred_selected.Rds"))
L1 <- load_expanded_data(scaling = s1); d1 <- L1$d
d1$p2 <- predict(m2, type = "response"); d1$p2f <- predict(m2, type = "response", re.form = NA)
d1 <- merge(d1, pr[, .(run, task, p1 = p, p1f = p_fixed)], by = c("run", "task"))
runs <- fread(file.path(EXP_DATA, "analysis_runs.csv"))
d1[, source_file := runs$run_id[match(run, runs$run_key)]]
h <- d1[origin == "HAL"]
r0 <- d0[, .(obs = mean(success), p0 = mean(p0), p0f = mean(p0f)), by = .(source_file = as.character(run), benchmark)]
r1 <- h[, .(obs1 = sum(k) / sum(n), p1 = sum(p1 * n) / sum(n), p1f = sum(p1f * n) / sum(n), p2 = sum(p2 * n) / sum(n), p2f = sum(p2f * n) / sum(n)), by = source_file]
rr <- merge(r0, r1, by = "source_file"); stopifnot(nrow(rr) == 174, max(abs(rr$obs - rr$obs1)) < 1e-9)
fwrite(rr, file.path(out, "hal_runs_predictions.csv"))
mae <- function(a, b) 100 * mean(abs(a - b))
hal <- data.table(fit = names(M),
  run_mae_conditional_pp = c(mae(rr$p0, rr$obs), mae(rr$p1, rr$obs), mae(rr$p2, rr$obs)),
  run_mae_fixed_only_pp = c(mae(rr$p0f, rr$obs), mae(rr$p1f, rr$obs), mae(rr$p2f, rr$obs)),
  run_cor_fixed_only = c(cor(rr$p0f, rr$obs), cor(rr$p1f, rr$obs), cor(rr$p2f, rr$obs)))
y0 <- d0$success
hal$task_auc_conditional <- c(auc(d0$p0, y0), attempt_metrics(h$p1, h$k, h$n)$auc, attempt_metrics(h$p2, h$k, h$n)$auc)
hal$task_auc_fixed_only <- c(auc(d0$p0f, y0), attempt_metrics(h$p1f, h$k, h$n)$auc, attempt_metrics(h$p2f, h$k, h$n)$auc)
hal$task_brier_conditional <- c(brier(d0$p0, y0), attempt_metrics(h$p1, h$k, h$n)$brier, attempt_metrics(h$p2, h$k, h$n)$brier)
fwrite(hal, file.path(out, "hal_subset_fit.csv"))

# ---- per-benchmark fixed-only run MAE on HAL runs (does pooling with other sources shift the HAL benchmark intercepts?)
bb <- rr[, .(runs = .N, original = mae(p0f, obs), expanded_selected = mae(p1f, obs), expanded_c028 = mae(p2f, obs)), by = benchmark]
fwrite(bb, file.path(out, "hal_fixed_only_mae_by_benchmark.csv"))
print(hal); print(bl); print(vc)
cat("done\n")

# ---- model ability for the 15 shared models: covariate part (provider + reasoning + release, coding slope) + model BLUP,
# logit scale; the Part 1 model BLUPs are ~0, so BLUP correlations alone are not informative
ab <- function(m, sc, d) {
  b <- fixef(m); u <- ranef(m)$model
  mm <- unique(d[, .(model = as.character(model), provider = as.character(provider), reasoning_model, release_years)])
  z <- (mm$release_years - sc$release_years[["center"]]) / sc$release_years[["scale"]]
  pv <- ifelse(paste0("provider", mm$provider) %in% names(b), b[paste0("provider", mm$provider)], 0); pv[is.na(pv)] <- 0
  mm[, ability := pv + b[["reasoning_modelTRUE"]] * reasoning_model + b[["release_years_z"]] * z + u[model, 1]]
  mm[, .(model, ability)]
}
A <- merge(ab(m0, s0, d0), ab(m1, s1, d1), by = "model", suffixes = c("_original", "_expanded"))
fwrite(A, file.path(out, "model_ability_shared.csv"))
e0 <- fread(path("results/part1/emmeans_benchmark.csv")); e1 <- fread(file.path(EXP_DIR, "part1", "emmeans_benchmark.csv"))
E <- merge(e0[, .(benchmark, emmean_original = emmean, se_original = SE)], e1[, .(benchmark, emmean_expanded = emmean, se_expanded = SE)], by = "benchmark")
fwrite(E, file.path(out, "benchmark_emmeans_shared.csv"))
cat("model ability cor (15 shared):", cor(A$ability_original, A$ability_expanded), " spearman:", cor(A$ability_original, A$ability_expanded, method = "spearman"), "\n")
cat("benchmark emmean cor (8 shared):", cor(E$emmean_original, E$emmean_expanded), "\n"); print(A[order(-ability_original)]); print(E)
