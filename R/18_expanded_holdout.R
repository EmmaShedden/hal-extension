# Expanded dataset, Part 2 cell holdout (REPORT.md §6.4). DESIGN.md "Added analysis (2026-12-11): Part 2 cell holdout on
# the expanded dataset". Part 2's grid and seeds (10/25/50 % of cells x 20 reps, seeds 1..60) with the expanded selected
# formula (c023, binomial counts), the Part 2c fixed-effect level coverage rule and fit fallback chain.
# Usage: ./run_R.sh R/18_expanded_holdout.R [n_cores] [dry]   dry: only draw the splits and report redraws / sizes
source("R/expanded_common.R"); source("R/metrics.R"); source("R/candidates.R")
suppressPackageStartupMessages(library(parallel))
args <- commandArgs(TRUE)
ncores <- if (length(args) >= 1) as.integer(args[1]) else 60
dry <- length(args) >= 2 && args[2] == "dry"
L <- load_expanded_data(scaling = readRDS(file.path(EXP_DIR, "scaling.Rds"))); d <- L$d
f <- as.formula(readLines(file.path(EXP_DIR, "selected_formula.txt"))[2])
outdir <- file.path(EXP_DIR, "part2"); dir.create(outdir, recursive = TRUE, showWarnings = FALSE)
fitdir <- file.path(EXP_FITS, "holdout"); dir.create(fitdir, recursive = TRUE, showWarnings = FALSE)

cells <- levels(droplevels(d$cell))
cell_info <- unique(d[, .(cell, benchmark, provider, effort, reasoning_model, generalist, domain)])
stopifnot(!anyDuplicated(cell_info$cell))
COVER <- c("benchmark", "provider", "effort", "reasoning_model", "generalist", "domain")
cat("cells", length(cells), "runs", nlevels(d$run), "\n")

grid <- expand.grid(rep = 1:20, frac = c(0.10, 0.25, 0.50)); grid$seed <- seq_len(nrow(grid))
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
  dr <- rbindlist(lapply(seq_len(nrow(grid)), function(i) { x <- draw(grid[i, ]); data.table(frac = grid$frac[i], redraws = x$redraws,
    n_held = length(x$held), held_runs = uniqueN(d[cell %in% x$held]$run)) }))
  print(dr[, .(mean_redraws = mean(redraws), max_redraws = max(redraws), n_held = mean(n_held), held_runs = mean(held_runs)), by = frac])
  quit(save = "no")
}

full <- readRDS(file.path(EXP_FITS, "selected_model.Rds"))
d$p_full <- predict(full, newdata = d, type = "response", allow.new.levels = TRUE)

naive_preds <- function(train, test) {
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
  fit_try <- list(default = list(control = CTRL, nAGQ = 1L), bobyqa = list(control = glmerControl(optimizer = "bobyqa"), nAGQ = 1L),
                  nAGQ0 = list(control = CTRL, nAGQ = 0L))
  errs <- character(0); m <- NULL
  for (fit_method in names(fit_try)) {
    warns <- character(0)
    m <- tryCatch(withCallingHandlers(glmer(f, data = train, family = binomial, control = fit_try[[fit_method]]$control, nAGQ = fit_try[[fit_method]]$nAGQ),
                                      warning = function(w) { warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") }),
                  error = function(e) { errs <<- c(errs, paste0(fit_method, ": ", conditionMessage(e))); NULL })
    if (!is.null(m)) break
  }
  if (is.null(m)) stop(paste(errs, collapse = " | "))
  saveRDS(m, file.path(fitdir, sprintf("holdout_f%02d_r%02d.Rds", round(100 * g$frac), g$rep)))
  test$p <- predict(m, newdata = test, type = "response", allow.new.levels = TRUE)
  nv <- naive_preds(train, test)
  test$p_bench <- nv$bench_mean; test$p_add <- nv$additive; test$p_grand <- nv$grand_mean; test$p_mb <- nv$model_bench
  rows <- lapply(PRED, function(pc) {
    tmet <- attempt_metrics(test[[pc]], test$k, test$n)
    rl <- run_level_bin(test, pc)
    cbind(tmet, run_mae_pp = mean(rl$abs_err_pp), run_rmse_pp = sqrt(mean(rl$abs_err_pp^2)), n_runs = nrow(rl))
  })
  res <- do.call(rbind, Map(function(nm, r) cbind(predictor = nm, r), names(rows), rows))
  res$frac <- g$frac; res$rep <- g$rep; res$seed <- g$seed; res$n_held_cells <- length(held); res$redraws <- dr$redraws
  res$fit_method <- fit_method; res$fit_errors <- paste(errs, collapse = " | ")
  res$model_bench_fallback_share <- mean(nv$model_bench_fallback)
  res$singular <- is_singular2(m); res$warnings <- paste(unique(c(warns, m@optinfo$conv$lme4$messages)), collapse = " | ")
  per_run <- run_level_bin(test, "p")
  for (pn in names(PRED)[-1]) per_run[[paste0("pred_", pn)]] <- run_level_bin(test, PRED[[pn]])$pred
  per_run$frac <- g$frac; per_run$rep <- g$rep
  list(res = res, per_run = per_run)
}
t0 <- Sys.time()
R <- mclapply(seq_len(nrow(grid)), function(i) tryCatch(one(i), error = function(e) structure(conditionMessage(e), class = "try-error", split = i)),
              mc.cores = min(ncores, nrow(grid)), mc.preschedule = FALSE)
bad <- vapply(R, inherits, TRUE, "try-error"); if (any(bad)) { print(R[bad]); fwrite(data.table(split = which(bad), error = unlist(R[bad])), file.path(outdir, "failed_splits.csv")) }
R <- R[!bad]
cat("holdout wall time (min):", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "\n")
res <- rbindlist(lapply(R, `[[`, "res")); fwrite(res, file.path(outdir, "holdout_metrics.csv"))
pr <- rbindlist(lapply(R, `[[`, "per_run")); fwrite(pr, file.path(outdir, "holdout_per_run.csv.gz"))
summ <- res[, .(run_mae_pp = mean(run_mae_pp), run_mae_sd = sd(run_mae_pp), brier = mean(brier), err01 = mean(err01),
                logloss = mean(logloss), auc = mean(auc, na.rm = TRUE), n_held_cells = mean(n_held_cells), n_runs = mean(n_runs),
                mean_redraws = mean(redraws), singular = mean(singular), n = .N), by = .(frac, predictor)]
fwrite(summ, file.path(outdir, "holdout_summary.csv")); print(summ)

# run MAE by origin (HAL paper vs other sources) and by benchmark, pooled over the held-out runs of all splits
pr[, hal := origin == "HAL"]
long <- melt(pr, id.vars = c("run", "benchmark", "origin", "hal", "frac", "rep", "obs"),
             measure.vars = c("pred", paste0("pred_", names(PRED)[-1])), variable.name = "predictor", value.name = "p")
long[, predictor := sub("^pred_", "", predictor)][predictor == "pred", predictor := "refit"]
long[, abs_err_pp := 100 * abs(p - obs)]
by_origin <- long[, .(run_mae_pp = mean(abs_err_pp), n_run_preds = .N), by = .(frac, predictor, group = fifelse(hal, "HAL paper", "other sources"))]
fwrite(dcast(by_origin, frac + group ~ predictor, value.var = "run_mae_pp")[by_origin[predictor == "refit", .(frac, group, n_run_preds)], on = .(frac, group)],
       file.path(outdir, "holdout_by_origin.csv"))
by_bench <- long[, .(run_mae_pp = mean(abs_err_pp), n_run_preds = .N), by = .(predictor, benchmark)]
fwrite(dcast(by_bench, benchmark ~ predictor, value.var = "run_mae_pp")[by_bench[predictor == "refit", .(benchmark, n_run_preds)], on = "benchmark"][order(-refit)],
       file.path(outdir, "holdout_by_benchmark.csv"))
print(fread(file.path(outdir, "holdout_by_origin.csv"))); print(fread(file.path(outdir, "holdout_by_benchmark.csv")))
