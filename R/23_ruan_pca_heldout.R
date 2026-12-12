# Do the PCs of the empirical HAL matrix (R/22) predict held-out results? Ruan et al.'s validation, applied with the expanded
# dataset as the source of held-out results (REPORT E4b). Lightweight; no GLMER.
# Test 1, new benchmarks: each target benchmark outside the HAL 8 with >= 5 of the 15 HAL models (only SWE-bench Verified);
#   target cell = pooled accuracy over the model's in-fit expanded runs (also best run, sensitivity).
#   Ruan's sigmoid y = (1 - f) plogis(w0 + w PC1) + f, f in [0, 0.2] (method 07's sig_fit; PC1 only, as method 07's rule for
#   5-9 cells). Leave one model out, and a Ruan-style backtest (train on the older models, predict the 3 newest).
#   Capability measures compared: HAL PC1 (R/22), external non-agentic PC1 and ECI (method 07, Ruan's own setting),
#   release date, and the training mean (no capability).
# Test 2, new models: models outside the 15 with >= 2 HAL benchmarks in the expanded data (HAL leaderboard runs after the paper,
#   other sources). Each observed cell is held out in turn; its prediction is the Ruan PC-1 reconstruction (pca_impute of the
#   15 x 8 matrix plus the new row with that cell masked). Baselines: benchmark mean of the 15; additive (benchmark mean + the
#   model's mean residual on its other HAL benchmarks).
# Usage: ./run_R.sh R/23_ruan_pca_heldout.R (after R/22 and related_methods/07). Output: results/ruan_pca/hal_empirical/heldout_*.csv
source("R/common.R")
suppressPackageStartupMessages(library(data.table))
out <- path("results/ruan_pca/hal_empirical")
pca_impute <- function(S, maxit = 1000, tol = 1e-4) {
  miss <- is.na(S); mu <- colMeans(S, na.rm = TRUE); sdv <- apply(S, 2, sd, na.rm = TRUE) * sqrt((colSums(!miss) - 1) / colSums(!miss))
  Z <- sweep(sweep(S, 2, mu), 2, sdv, "/"); Z[miss] <- 0
  for (it in seq_len(maxit)) {
    m <- colMeans(Z); Zc <- sweep(Z, 2, m); sv <- svd(Zc, nu = 1, nv = 1)
    R <- sweep(sv$d[1] * sv$u %*% t(sv$v), 2, m, "+")
    delta <- max(abs(R[miss] - Z[miss])); Z[miss] <- R[miss]
    if (delta < tol) break
  }
  out <- sweep(sweep(Z, 2, sdv, "*"), 2, mu, "+"); pmin(pmax(out, 0), 1)
}
sig_fit <- function(y, Z) {
  k <- ncol(Z)
  fn <- function(p) { f <- p[k + 2]; s <- plogis(p[1] + Z %*% p[2:(k + 1)]); sum(((1 - f) * s + f - y)^2) }
  gr <- function(p) { f <- p[k + 2]; s <- as.vector(plogis(p[1] + Z %*% p[2:(k + 1)])); r <- 2 * ((1 - f) * s + f - y)
                      ge <- r * (1 - f) * s * (1 - s); c(sum(ge), crossprod(Z, ge), sum(r * (1 - s))) }
  o <- optim(c(0, rep(0.03, k), 0), fn, gr, method = "L-BFGS-B", lower = c(rep(-Inf, k + 1), 0), upper = c(rep(Inf, k + 1), 0.2),
             control = list(maxit = 10000, factr = 10))
  function(Znew) as.vector((1 - o$par[k + 2]) * plogis(o$par[1] + Znew %*% o$par[2:(k + 1)]) + o$par[k + 2])
}

E <- as.matrix(fread(file.path(out, "matrix_observed.csv")), rownames = 1)
hal_sc <- fread(file.path(out, "scores.csv"))
ext <- fread(path("related_methods/07_observational_scaling/results/capabilities.csv"))
a <- fread(path("data/expanded/analysis_runs.csv"))[in_fit == TRUE]
a[, k := obs_acc_pct / 100 * n_attempts]
cells <- a[, .(acc = sum(k) / sum(n_attempts), best = max(obs_acc_pct) / 100, n_runs = .N, sources = paste(sort(unique(origin)), collapse = "")),
           by = .(model, benchmark)]
rel <- unique(a[, .(model, release = as.numeric(as.Date(release_date) - as.Date("2024-01-01")) / 365.25)])
HM <- rownames(E); HB <- colnames(E)

# ---- Test 1: new benchmarks, the 15 HAL models
caps <- merge(merge(hal_sc[, .(model, hal_pc1 = PC1)], ext[, .(model, ext_pc1 = PC1, eci = as.vector(scale(eci)))], by = "model", all.x = TRUE),
              rel, by = "model")
caps[, release := as.vector(scale(release))]
# leakage control: SWE-bench Verified Mini (an input column) is a 50-task subset of SWE-bench Verified (the main target);
# HAL PC1 recomputed from the 7 other HAL benchmarks
E7 <- E[, setdiff(colnames(E), "SWE-bench Verified Mini")]
pc7 <- prcomp(pca_impute(E7), center = TRUE, scale. = FALSE)
caps <- merge(caps, data.table(model = rownames(E7), hal_pc1_no_swe = pc7$x[, 1]), by = "model")
cat("HAL PC1 share without SWE-bench Verified Mini:", round(100 * pc7$sdev[1]^2 / sum(pc7$sdev^2), 1), "%\n")
CAPS <- c(`HAL PC1 (agent matrix, R/22)` = "hal_pc1", `HAL PC1 without SWE-bench Verified Mini` = "hal_pc1_no_swe", `External PC1 (non-agentic, method 07)` = "ext_pc1",
          `ECI (method 07)` = "eci", `Release date` = "release")
t1 <- cells[model %in% HM & !benchmark %in% HB]
cat("Test 1 targets (HAL models per benchmark):\n"); print(t1[, .N, by = benchmark])
res1 <- list()
for (b in t1[, .N, by = benchmark][N >= 5]$benchmark) for (yv in c("acc", "best")) {
  D <- merge(t1[benchmark == b, .(model, y = get(yv))], caps, by = "model")[order(release)]
  n <- nrow(D)
  schemes <- list(`leave one model out` = lapply(seq_len(n), function(i) list(tr = setdiff(seq_len(n), i), te = i)),
                  `backtest: 3 newest held out` = list(list(tr = seq_len(n - 3), te = (n - 2):n)))
  for (sn in names(schemes)) {
    pr <- data.table(model = D$model, y = D$y)
    for (cn in names(CAPS)) {
      p <- rep(NA_real_, n)
      for (s in schemes[[sn]]) { Z <- as.matrix(D[[CAPS[[cn]]]]); p[s$te] <- sig_fit(D$y[s$tr], Z[s$tr, , drop = FALSE])(Z[s$te, , drop = FALSE]) }
      pr[[cn]] <- p
    }
    pm <- rep(NA_real_, n); for (s in schemes[[sn]]) pm[s$te] <- mean(D$y[s$tr]); pr[["Training mean (no capability)"]] <- pm
    te <- sort(unique(unlist(lapply(schemes[[sn]], `[[`, "te"))))
    pr <- pr[te]
    res1[[length(res1) + 1]] <- melt(pr, id.vars = c("model", "y"), variable.name = "predictor", value.name = "pred")[
      , .(benchmark = b, target = yv, scheme = sn, n_models = n, n_pred = .N, mae_pp = 100 * mean(abs(pred - y)),
          r = if (.N > 2 && sd(pred) > 0 && !grepl("mean", predictor)) cor(pred, y) else NA_real_), by = predictor]
  }
}
res1 <- rbindlist(res1); fwrite(res1, file.path(out, "heldout_new_benchmarks.csv"))
print(res1[, .(benchmark, target, scheme, predictor, n_models, n_pred, mae_pp = round(mae_pp, 1), r = round(r, 2))])
cat("\nSWE-bench Verified cells (pooled, best):\n")
print(merge(t1[benchmark == "SWE-bench Verified", .(model, acc = round(100 * acc), best = round(100 * best), n_runs, sources)],
            caps[, .(model, hal_pc1 = round(hal_pc1, 3), ext_pc1 = round(ext_pc1, 3))], by = "model"))

# ---- Test 2: new models on the HAL benchmarks
t2 <- cells[!model %in% HM & benchmark %in% HB]
newm <- t2[, .N, by = model][N >= 2]$model
cat("\nTest 2 new models:", paste(newm, collapse = ", "), "\n")
bm <- colMeans(E, na.rm = TRUE)
res2 <- rbindlist(lapply(newm, function(m) {
  obs <- t2[model == m]
  rbindlist(lapply(seq_len(nrow(obs)), function(j) {
    b <- obs$benchmark[j]; other <- obs[-j]
    row <- matrix(NA_real_, 1, length(HB), dimnames = list(m, HB)); row[1, other$benchmark] <- other$acc
    rec <- pca_impute(rbind(E, row))[m, b]
    add <- bm[b] + mean(other$acc - bm[other$benchmark])
    data.table(model = m, benchmark = b, sources = obs$sources[j], y = obs$acc[j], `HAL PC1 reconstruction (Ruan imputation)` = rec,
               `Benchmark mean of the 15` = bm[b], `Additive (benchmark mean + model offset)` = min(max(add, 0), 1))
  }))
}))
fwrite(res2, file.path(out, "heldout_new_models.csv"))
print(res2[, lapply(.SD, function(x) round(100 * x, 1)), by = .(model, benchmark, sources), .SDcols = 4:7])
s2 <- melt(res2, id.vars = c("model", "benchmark", "sources", "y"), variable.name = "predictor", value.name = "pred")[
  , .(n_pred = .N, mae_pp = round(100 * mean(abs(pred - y)), 1), r = round(cor(pred, y), 2)), by = predictor]
fwrite(s2, file.path(out, "heldout_new_models_summary.csv")); print(s2)
