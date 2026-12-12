# Expanded dataset, Part 1b: quality of fit of the selected expanded model, mirroring R/03_report_selected.R
# (fixed effects, drop-one LRTs with heredity, random-term LRTs, benchmark emmeans, variance components, BLUPs,
# Nakagawa R2, in-sample metrics, run-level fit, DHARMa). Usage: ./run_R.sh R/14_expanded_report.R [n_cores]
source("R/expanded_common.R"); source("R/metrics.R")
suppressPackageStartupMessages({library(parallel); library(DHARMa); library(emmeans)})
args <- commandArgs(TRUE); ncores <- if (length(args)) as.integer(args[1]) else 32
set.seed(42)
L <- load_expanded_data(scaling = readRDS(file.path(EXP_DIR, "scaling.Rds"))); d <- L$d
m <- readRDS(file.path(EXP_FITS, "selected_model.Rds"))
out <- file.path(EXP_DIR, "part1"); dir.create(out, showWarnings = FALSE)
sink(file.path(out, "summary_selected.txt")); print(summary(m)); sink()

fe <- data.frame(term = names(fixef(m)), est = fixef(m), se = sqrt(diag(as.matrix(vcov(m)))))
fe$lo <- fe$est - 1.96 * fe$se; fe$hi <- fe$est + 1.96 * fe$se
fe$z <- fe$est / fe$se; fe$p <- 2 * pnorm(-abs(fe$z)); fe$OR <- exp(fe$est)
fwrite(fe, file.path(out, "fixed_effects.csv"))

tl <- attr(terms(lme4::nobars(formula(m))), "term.labels")
bars <- vapply(lme4::findbars(formula(m)), function(b) deparse(b[[3]]), "")
jobs <- c(lapply(tl, function(t) list(kind = "fixed", t = t)), lapply(bars, function(g) list(kind = "random", t = g)))
# REUSE_LRT=1: read the LRT tables written by an earlier run of this script on the same selected model (skips the refits)
lrt_files <- file.path(out, c("lrt_fixed_terms.csv", "lrt_random_terms.csv"))
if (Sys.getenv("REUSE_LRT") == "1" && all(file.exists(lrt_files))) {
  res <- rbind(cbind(kind = "fixed", fread(lrt_files[1])), cbind(kind = "random", fread(lrt_files[2])))
  stopifnot(setequal(res$term, c(tl, bars))); cat("LRT tables reused\n")
} else {
res <- mclapply(jobs, function(j) {
  if (j$kind == "fixed") {
    drop <- tl[vapply(strsplit(tl, ":", fixed = TRUE), function(p) j$t %in% p || identical(paste(p, collapse = ":"), j$t), TRUE)]
    m1 <- update(m, as.formula(paste(". ~ . -", paste(drop, collapse = " - "))))
    a <- anova(m1, m)
    data.frame(kind = "fixed", term = j$t, dropped = paste(drop, collapse = " + "), Chisq = a$Chisq[2], Df = a$Df[2],
               p = a$`Pr(>Chisq)`[2], dAIC = AIC(m1) - AIC(m))
  } else {
    gv <- strsplit(j$t, ":", fixed = TRUE)[[1]]
    drop <- bars[vapply(strsplit(bars, ":", fixed = TRUE), function(p) all(gv %in% p), TRUE)]
    m1 <- update(m, as.formula(paste(". ~ .", paste(sprintf("- (1 | %s)", drop), collapse = " "))))
    a <- anova(m1, m)
    data.frame(kind = "random", term = j$t, dropped = paste(drop, collapse = " + "), Chisq = a$Chisq[2], Df = a$Df[2],
               p = if (a$Df[2] == 1) a$`Pr(>Chisq)`[2] / 2 else a$`Pr(>Chisq)`[2], dAIC = AIC(m1) - AIC(m))
  }
}, mc.cores = min(ncores, length(jobs)), mc.preschedule = FALSE)
bad <- vapply(res, function(x) inherits(x, "try-error") || is.null(x), TRUE)
if (any(bad)) print(res[bad])
res <- do.call(rbind, res[!bad])
fwrite(res[res$kind == "fixed", -1], file.path(out, "lrt_fixed_terms.csv"))
fwrite(res[res$kind == "random", -1], file.path(out, "lrt_random_terms.csv"))
}

rd <- if ("release_years_z" %in% names(fixef(m)) || any(grepl("release_years_z", tl))) "release_years_z" else "log_release_age_z"
emm_options(rg.limit = 1e5)  # all-sources fit: 17 benchmarks x 10 providers x ... exceeds the default 10,000-row grid
emm <- emmeans(m, ~ benchmark, at = setNames(list(0), rd), data = d, nesting = NULL)
fwrite(as.data.frame(summary(emm)), file.path(out, "emmeans_benchmark.csv"))
ef <- as.data.frame(summary(contrast(emm, "eff", adjust = "none"), infer = TRUE))
ef$benchmark <- sub(" effect$", "", gsub("[()]", "", ef$contrast))
fwrite(ef, file.path(out, "benchmark_effects_centered.csv"))

vc <- as.data.frame(VarCorr(m)); vc$share <- vc$vcov / (sum(vc$vcov) + pi^2 / 3)
fwrite(vc, file.path(out, "random_effects_variance.csv"))
re <- ranef(m, condVar = TRUE)
for (g in names(re)) {
  pv <- attr(re[[g]], "postVar")
  fwrite(data.frame(level = rownames(re[[g]]), blup = re[[g]][, 1], se = sqrt(pv[1, 1, ])), file.path(out, paste0("blup_", gsub(":", "_", g), ".csv")))
}
fwrite(r2_nakagawa_def(m), file.path(out, "r2.csv"))

d$p <- predict(m, type = "response"); d$p_fixed <- predict(m, type = "response", re.form = NA)
tm <- rbind(cbind(pred = "conditional", attempt_metrics(d$p, d$k, d$n)), cbind(pred = "fixed_only", attempt_metrics(d$p_fixed, d$k, d$n)))
rl <- run_level_bin(d); rlf <- run_level_bin(d, "p_fixed")
tm$run_mae_pp <- c(mean(rl$abs_err_pp), mean(rlf$abs_err_pp)); tm$run_cor <- c(cor(rl$obs, rl$pred), cor(rlf$obs, rlf$pred))
fwrite(tm, file.path(out, "in_sample_metrics.csv"))
runs <- fread(file.path(EXP_DATA, "analysis_runs.csv"))
rl <- merge(rl, runs[, .(run = run_key, section, model, scaffold, effort, reported_acc_pct, obs_acc_pct)], by = "run")
rl$pred_fixed <- rlf$pred[match(rl$run, rlf$run)]
fwrite(rl, file.path(out, "run_level_fit.csv"))
saveRDS(d[, .(run, task, k, n, p, p_fixed, origin, benchmark)], file.path(EXP_FITS, "pred_selected.Rds"))

sim <- simulateResiduals(m, n = 250, seed = 42)
sim_run <- recalculateResiduals(sim, group = d$run)
dh <- data.frame(test = c("uniformity_rowlevel", "dispersion_rowlevel", "uniformity_run", "dispersion_run"),
  p = c(testUniformity(sim, plot = FALSE)$p.value, testDispersion(sim, plot = FALSE)$p.value,
        testUniformity(sim_run, plot = FALSE)$p.value, testDispersion(sim_run, plot = FALSE)$p.value),
  stat = c(testUniformity(sim, plot = FALSE)$statistic, testDispersion(sim, plot = FALSE)$statistic,
           testUniformity(sim_run, plot = FALSE)$statistic, testDispersion(sim_run, plot = FALSE)$statistic))
fwrite(dh, file.path(out, "dharma_tests.csv"))
png(file.path(out, "dharma_run_level.png"), 1000, 500); plot(sim_run); dev.off()
cat("done\n")
