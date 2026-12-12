# Expanded dataset, Part 2c holdout-fraction curve (REPORT.md section 6.5). DESIGN.md "Added analysis (2026-12-12, requested):
# Part 2c holdout-fraction curve on the expanded dataset". R/12's grid (with the 1 % fraction) and seeds, R/18's model and predictors.
# Usage: ./run_R.sh R/20_expanded_holdout_curve.R [n_cores] [topup|dry]
#   topup: optional "frac:extra_reps,..." applying the pre-registered SE top-up rule (seeds from 3601, appended to the results)
#   dry:   only draw the splits and report redraws / sizes
#   salvage: recompute metrics from the per-split fits already saved in fitdir by an interrupted run (only those splits;
#            fit_method "cached": the original fit method / warnings were not saved)
#   Resumable: a split whose fit file exists in fits/expanded/holdout_curve/ is loaded, not refit.
#   test:  pipeline test on 3 splits (one reused R/18 fit, two at 90 %), outputs to $TEST_OUT, fits not kept
source("R/expanded_common.R"); source("R/metrics.R"); source("R/candidates.R")
suppressPackageStartupMessages(library(parallel))
args <- commandArgs(TRUE)
ncores <- if (length(args) >= 1) as.integer(args[1]) else 60
mode <- if (length(args) >= 2) args[2] else ""
dry <- mode == "dry"; test <- mode == "test"; salvage <- mode == "salvage"; topup <- if (!dry && !test && !salvage) mode else ""
L <- load_expanded_data(scaling = readRDS(file.path(EXP_DIR, "scaling.Rds"))); d <- L$d
f <- as.formula(readLines(file.path(EXP_DIR, "selected_formula.txt"))[2])
outdir <- file.path(EXP_DIR, "part2_curve"); dir.create(outdir, recursive = TRUE, showWarnings = FALSE)
fitdir <- file.path(EXP_FITS, "holdout_curve"); dir.create(fitdir, recursive = TRUE, showWarnings = FALSE)
r18dir <- file.path(EXP_FITS, "holdout")

cells <- levels(droplevels(d$cell))
cell_info <- unique(d[, .(cell, benchmark, provider, effort, reasoning_model, generalist, domain)])
stopifnot(!anyDuplicated(cell_info$cell))
COVER <- c("benchmark", "provider", "effort", "reasoning_model", "generalist", "domain")
cat("cells", length(cells), "runs", nlevels(d$run), "\n")

# ---- grid: HAL Part 2c base reps and their seeds (10/25/50 % reps 1-20 = seeds 1-60 = R/18's splits) --------
reps <- c(`0.01` = 240, `0.05` = 120, `0.1` = 60, `0.2` = 30, `0.25` = 30, `0.4` = 20, `0.5` = 20, `0.6` = 20, `0.75` = 20, `0.8` = 20, `0.9` = 20)
hal_seeds <- unique(fread(path("results/part2_curve/holdout_metrics.csv"))[, .(frac, rep, seed)])
grid <- rbindlist(lapply(names(reps), function(fr) data.table(frac = as.numeric(fr), rep = seq_len(reps[[fr]]))))
grid <- hal_seeds[grid, on = .(frac, rep)]
stopifnot(!anyNA(grid$seed), !anyDuplicated(grid$seed), nrow(grid) == 600)
if (nzchar(topup)) {
  prev <- fread(file.path(outdir, "holdout_metrics.csv"))
  grid <- rbindlist(lapply(strsplit(strsplit(topup, ",")[[1]], ":"), function(x) {
    fr <- as.numeric(x[1]); data.table(frac = fr, rep = max(c(0L, prev[frac == fr]$rep)) + seq_len(as.integer(x[2])))
  }))
  grid$seed <- max(3600L, max(prev$seed)) + seq_len(nrow(grid))
}
grid <- as.data.frame(grid)
if (test) { grid <- grid[(grid$frac == 0.1 & grid$rep == 1) | (grid$frac == 0.9 & grid$rep <= 2), ]
            outdir <- Sys.getenv("TEST_OUT"); fitdir <- file.path(outdir, "fits"); dir.create(fitdir, recursive = TRUE, showWarnings = FALSE) }
fit_file <- function(frac, rep) file.path(fitdir, sprintf("holdout_f%02d_r%03d.Rds", round(100 * frac), rep))
if (salvage) grid <- grid[file.exists(fit_file(grid$frac, grid$rep)), ]
r18 <- fread(file.path(EXP_DIR, "part2/holdout_metrics.csv"))
r18_key <- unique(r18[, .(frac, rep, seed, fit_method)])
cat("splits:", nrow(grid), "\n"); print(table(grid$frac))

covered <- function(held) {
  tr <- cell_info[!cell %in% held]
  all(vapply(COVER, function(v) all(unique(cell_info[[v]]) %in% tr[[v]]), TRUE))
}
draw <- function(g) {
  set.seed(g$seed); redraws <- 0L
  repeat { held <- sample(cells, round(g$frac * length(cells))); if (covered(held)) break; redraws <- redraws + 1L }
  list(held = held, redraws = redraws)
}
if (dry) {
  dr <- rbindlist(mclapply(seq_len(nrow(grid)), function(i) { x <- draw(grid[i, ]); data.table(frac = grid$frac[i], redraws = x$redraws,
    n_held = length(x$held), held_runs = uniqueN(d[cell %in% x$held]$run), hal_runs = uniqueN(d[cell %in% x$held & origin == "HAL"]$run)) },
    mc.cores = ncores))
  print(dr[, .(mean_redraws = mean(redraws), max_redraws = max(redraws), n_held = mean(n_held), held_runs = mean(held_runs),
               hal_runs = mean(hal_runs), no_hal = sum(hal_runs == 0), n = .N), by = frac])
  quit(save = "no")
}

full <- readRDS(file.path(EXP_FITS, "selected_model.Rds"))
d$p_full <- predict(full, newdata = d, type = "response", allow.new.levels = TRUE)

naive_preds <- function(train, test) {  # as R/18
  ca <- train[, .(acc = sum(k) / sum(n)), by = .(cell, benchmark, model)]
  bm <- ca[, .(b = mean(acc)), by = benchmark]
  p_b <- bm$b[match(test$benchmark, bm$benchmark)]
  ca[, lacc := qlogis(pmin(pmax(acc, 0.005), 0.995))]
  lm1 <- lm(lacc ~ benchmark + model, data = ca)
  nd <- test[, .(benchmark, model)]
  ok <- nd$model %in% ca$model
  p_a <- p_b
  p_a[ok] <- plogis(predict(lm1, newdata = nd[ok]))
  mb <- ca[, .(mb = mean(acc)), by = .(model, benchmark)]
  p_mb <- mb$mb[match(paste(test$model, test$benchmark), paste(mb$model, mb$benchmark))]
  fb <- is.na(p_mb); p_mb[fb] <- p_a[fb]
  list(bench_mean = p_b, additive = p_a, grand_mean = rep(mean(ca$acc), nrow(test)), model_bench = p_mb, model_bench_fallback = fb)
}

PRED <- c(refit = "p", full_model = "p_full", naive_bench_mean = "p_bench", naive_additive = "p_add",
          naive_grand_mean = "p_grand", naive_model_bench = "p_mb")
one <- function(i) {
  g <- grid[i, ]; dr <- draw(g); held <- dr$held
  train <- droplevels(d[!cell %in% held]); test <- d[cell %in% held]
  reuse <- r18_key[frac == g$frac & rep == g$rep & seed == g$seed]
  errs <- character(0); warns <- character(0)
  if (nrow(reuse) == 1) {  # R/18 split (same seed, same draw): reuse its saved fit
    m <- readRDS(file.path(r18dir, sprintf("holdout_f%02d_r%02d.Rds", round(100 * g$frac), g$rep)))
    stopifnot(nrow(m@frame) == nrow(train))
    fit_method <- paste0("r18_", reuse$fit_method)
  } else if (salvage) {
    m <- readRDS(fit_file(g$frac, g$rep)); stopifnot(nrow(m@frame) == nrow(train)); fit_method <- "cached"
  } else if (file.exists(fit_file(g$frac, g$rep))) {
    # resume after an interrupted run: the split is fixed by its seed, so the saved fit is that split's fit; the method is read off the object
    m <- readRDS(fit_file(g$frac, g$rep)); stopifnot(nrow(m@frame) == nrow(train))
    fit_method <- paste0("resumed_", if (m@devcomp$dims[["nAGQ"]] == 0) "nAGQ0" else if (m@optinfo$optimizer == "bobyqa") "bobyqa" else "default")
  } else {
    fit_try <- list(default = list(control = CTRL, nAGQ = 1L), bobyqa = list(control = glmerControl(optimizer = "bobyqa"), nAGQ = 1L),
                    nAGQ0 = list(control = CTRL, nAGQ = 0L))
    m <- NULL
    for (fit_method in names(fit_try)) {
      warns <- character(0)
      m <- tryCatch(withCallingHandlers(glmer(f, data = train, family = binomial, control = fit_try[[fit_method]]$control, nAGQ = fit_try[[fit_method]]$nAGQ),
                                        warning = function(w) { warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") }),
                    error = function(e) { errs <<- c(errs, paste0(fit_method, ": ", conditionMessage(e))); NULL })
      if (!is.null(m)) break
    }
    if (is.null(m)) stop(paste(errs, collapse = " | "))
    saveRDS(m, fit_file(g$frac, g$rep))
  }
  test$p <- predict(m, newdata = test, type = "response", allow.new.levels = TRUE)
  nv <- naive_preds(train, test)
  test$p_bench <- nv$bench_mean; test$p_add <- nv$additive; test$p_grand <- nv$grand_mean; test$p_mb <- nv$model_bench
  rows <- lapply(PRED, function(pc) {
    tmet <- attempt_metrics(test[[pc]], test$k, test$n)
    rl <- run_level_bin(test, pc); rh <- rl[origin == "HAL"]
    cbind(tmet, run_mae_pp = mean(rl$abs_err_pp), run_rmse_pp = sqrt(mean(rl$abs_err_pp^2)), n_runs = nrow(rl),
          hal_run_mae_pp = if (nrow(rh)) mean(rh$abs_err_pp) else NA_real_, n_hal_runs = nrow(rh))
  })
  res <- do.call(rbind, Map(function(nm, r) cbind(predictor = nm, r), names(rows), rows))
  res$frac <- g$frac; res$rep <- g$rep; res$seed <- g$seed; res$n_held_cells <- length(held); res$redraws <- dr$redraws
  res$fit_method <- fit_method; res$fit_errors <- paste(errs, collapse = " | ")
  res$model_bench_fallback_share <- mean(tapply(nv$model_bench_fallback, as.character(test$cell), `[`, 1))
  res$singular <- is_singular2(m); res$warnings <- paste(unique(c(warns, m@optinfo$conv$lme4$messages)), collapse = " | ")
  per_run <- run_level_bin(test, "p")
  for (pn in names(PRED)[-1]) per_run[[paste0("pred_", pn)]] <- run_level_bin(test, PRED[[pn]])$pred
  per_run$frac <- g$frac; per_run$rep <- g$rep; per_run$seed <- g$seed
  list(res = res, per_run = per_run)
}
t0 <- Sys.time()
ord <- order(grid$frac)  # slow small-fraction (large training set) fits are scheduled first
R <- vector("list", nrow(grid))
R[ord] <- mclapply(ord, function(i) tryCatch(one(i), error = function(e) structure(conditionMessage(e), class = "try-error", split = i)),
                   mc.cores = min(ncores, nrow(grid)), mc.preschedule = FALSE)
bad <- vapply(R, inherits, TRUE, "try-error")
if (any(bad)) { cat("FAILED splits:", sum(bad), "\n"); print(cbind(grid[bad, ], msg = unlist(R[bad]))) }
fwrite(cbind(grid[bad, ], msg = unlist(R[bad])), file.path(outdir, if (nzchar(topup)) sprintf("failed_splits_topup_%s.csv", gsub("[^0-9.]+", "-", topup)) else "failed_splits.csv"))
R <- R[!bad]
cat("holdout wall time (min):", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "\n")
res <- rbindlist(lapply(R, `[[`, "res")); pr <- rbindlist(lapply(R, `[[`, "per_run"))
if (nzchar(topup)) { res <- rbind(fread(file.path(outdir, "holdout_metrics.csv")), res, fill = TRUE)
                     pr <- rbind(fread(file.path(outdir, "holdout_per_run.csv.gz")), pr, fill = TRUE) }
fwrite(res, file.path(outdir, "holdout_metrics.csv")); fwrite(pr, file.path(outdir, "holdout_per_run.csv.gz"))

ci_t <- function(m, se, n) list(m - qt(0.975, n - 1) * se, m + qt(0.975, n - 1) * se)
summ <- res[, .(run_mae_pp = mean(run_mae_pp), run_mae_sd = sd(run_mae_pp), run_mae_se = sd(run_mae_pp) / sqrt(.N),
                brier = mean(brier), err01 = mean(err01), logloss = mean(logloss), auc = mean(auc, na.rm = TRUE),
                n_held_cells = mean(n_held_cells), n_runs = mean(n_runs), mean_redraws = mean(redraws), max_redraws = max(redraws),
                mb_fallback = mean(model_bench_fallback_share), n_singular = sum(singular),
                n_fallback_fit = sum(!fit_method %in% c("default", "r18_default", "cached", "resumed_default")), n = .N), by = .(frac, predictor)]
summ[, c("ci_lo", "ci_hi") := ci_t(run_mae_pp, run_mae_se, n)]
setorder(summ, predictor, frac); fwrite(summ, file.path(outdir, "holdout_summary.csv")); print(summ)
cat("\nfractions with refit SE > 0.35 pp (pre-registered top-up rule):\n"); print(summ[predictor == "refit" & run_mae_se > 0.35, .(frac, run_mae_se, n)])

# ---- HAL-run head-to-head with the HAL Part 2c curve (the R/19 statistic; splits without a held-out HAL run excluded) ----------
hs <- res[!is.na(hal_run_mae_pp), .(expanded = mean(hal_run_mae_pp), sd = sd(hal_run_mae_pp), n_splits = .N, hal_runs = mean(n_hal_runs)), by = .(frac, predictor)]
hs[, c("lo", "hi") := ci_t(expanded, sd / sqrt(n_splits), n_splits)]
hs <- merge(hs, res[is.na(hal_run_mae_pp), .(no_hal_splits = .N), by = .(frac, predictor)], by = c("frac", "predictor"), all.x = TRUE)
hs[is.na(no_hal_splits), no_hal_splits := 0L]
hc <- fread(path("results/part2_curve/holdout_metrics.csv"))
wd <- rbindlist(lapply(split(hs[, .(frac, predictor)], seq_len(nrow(hs))), function(k) {
  x <- res[frac == k$frac & predictor == k$predictor & !is.na(hal_run_mae_pp)]$hal_run_mae_pp
  y <- hc[frac == k$frac & predictor == k$predictor]$run_mae_pp
  if (length(x) < 2 || length(y) < 2) return(data.table(k, hal_only = NA_real_, hal_only_n = length(y), diff = NA_real_, diff_lo = NA_real_, diff_hi = NA_real_, p = NA_real_))
  t <- t.test(x, y); data.table(k, hal_only = mean(y), hal_only_n = length(y), diff = mean(x) - mean(y), diff_lo = t$conf.int[1], diff_hi = t$conf.int[2], p = t$p.value)
}))
hs <- merge(hs, wd, by = c("frac", "predictor")); setorder(hs, predictor, frac)
fwrite(hs, file.path(outdir, "holdout_hal_subset.csv")); cat("\nHAL-run head-to-head:\n"); print(hs[predictor == "refit"], digits = 3)

# ---- reproduction check against R/18 (same seeds, reused fits) -------------------------------------------------------------
chk <- merge(r18[, .(predictor, frac, rep, mae18 = run_mae_pp, brier18 = brier)], res[, .(predictor, frac, rep, mae = run_mae_pp, brier)], by = c("predictor", "frac", "rep"))
cat("\nR/18 reproduction: rows matched", nrow(chk), "of", nrow(r18), "; max |diff| MAE (pp):", signif(max(abs(chk$mae - chk$mae18)), 3),
    "Brier:", signif(max(abs(chk$brier - chk$brier18)), 3), "\n")

# ---- run-to-run noise floor (fraction-independent; binomial counts) ---------------------------------------------------------
if (!nzchar(topup)) {
  ra <- d[, .(acc = sum(k) / sum(n)), by = .(run, cell, origin)]
  rc <- ra[, .N, by = cell][N >= 2]$cell
  rp <- ra[cell %in% rc][, { cb <- combn(.N, 2); .(origin = origin[1], n_runs = .N, abs_diff_pp = 100 * abs(acc[cb[1, ]] - acc[cb[2, ]])) }, by = cell]
  fwrite(rp, file.path(outdir, "replicate_pairs.csv")); cat("\nreplicate-run pairs:", nrow(rp), "in", length(rc), "cells; mean |diff|", round(mean(rp$abs_diff_pp), 2), "\n")
  bars <- lme4::findbars(f); keep <- bars[vapply(bars, function(b) deparse(b) != "1 | run", TRUE)]
  re_norun <- as.formula(paste("~", paste(sprintf("(%s)", vapply(keep, deparse, "")), collapse = " + ")))
  d$eta_norun <- predict(full, newdata = d, re.form = re_norun, type = "link")
  s_run <- attr(VarCorr(full)$run, "stddev")[[1]]
  set.seed(4242); K <- 4000
  fl <- d[, {
    u <- rnorm(K, 0, s_run); P <- plogis(outer(eta_norun, u, "+"))
    acc <- colSums(matrix(rbinom(length(P), rep(n, K), P), nrow(P))) / sum(n)
    ab <- colSums(matrix(rbinom(length(p_full) * K, rep(n, K), rep(p_full, K)), length(p_full))) / sum(n)
    .(floor_run_binom_pp = 100 * mean(abs(acc - sum(rowMeans(P) * n) / sum(n))), floor_binom_only_pp = 100 * mean(abs(ab - sum(p_full * n) / sum(n))),
      n_tasks = .N, n_attempts = sum(n))
  }, by = .(run, benchmark, origin)]
  fwrite(fl, file.path(outdir, "noise_floor_per_run.csv"))
  nf <- rbind(fl[, .(group = "all", floor_run_plus_binomial = mean(floor_run_binom_pp), floor_binomial_only = mean(floor_binom_only_pp), n = .N)],
              fl[origin == "HAL", .(group = "HAL", floor_run_plus_binomial = mean(floor_run_binom_pp), floor_binomial_only = mean(floor_binom_only_pp), n = .N)])
  nf[, `:=`(replicate_pairs_mean_abs_diff = mean(rp$abs_diff_pp), n_pairs = nrow(rp), sigma_run = s_run)]
  fwrite(nf, file.path(outdir, "noise_floor.csv")); cat("\nnoise floor:\n"); print(nf)
  print(fl[, .(floor_run_binom_pp = mean(floor_run_binom_pp), floor_binom_only_pp = mean(floor_binom_only_pp), runs = .N), by = benchmark])
}
