# Ruan et al. (2024) PCA of the original HAL paper data, with no GLMER component (REPORT section 5, E4).
# Matrix: model x benchmark empirical accuracy (successes / attempts, pooled over the cell's runs, scaffolds and efforts),
# HAL paper split as in Part 1 (AssistantBench excluded, UNSURE CORE-Bench zip resolved by load_analysis_data).
# Missing cells: Ruan's pca_impute (ryoungj/ObsScaling utils/data.py, copied from R/17). PCA: centred, unscaled (Ruan);
# standardised columns as a sensitivity.
# Variants: pooled accuracy (primary); best run per cell (leaderboard-style max); complete-case models only (no imputation);
# leave-one-model-out range of the primary (a row bootstrap duplicates models and inflates the top PCs); column-permutation null (observed values permuted within each
# column before imputation, 500x).
# Usage: ./run_R.sh R/22_ruan_pca_empirical.R   Output: results/ruan_pca/hal_empirical/{variance_explained.csv,matrix.csv,loadings.csv}
source("R/common.R")
suppressPackageStartupMessages(library(data.table))
out <- path("results/ruan_pca/hal_empirical"); dir.create(out, recursive = TRUE, showWarnings = FALSE)
N_PERM <- 500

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
pc_share <- function(P, scale = FALSE) { s <- prcomp(P, center = TRUE, scale. = scale)$sdev^2; s / sum(s) }

d <- load_analysis_data("paper")$d
cells <- d[, .(n_runs = uniqueN(run), succ = sum(success), att = .N), by = .(model, benchmark)]
best <- d[, .(acc = mean(success)), by = .(model, benchmark, run)][, .(best = max(acc)), by = .(model, benchmark)]
cells <- merge(cells, best, by = c("model", "benchmark"))[, acc := succ / att]
mods <- sort(unique(cells$model)); bens <- sort(unique(cells$benchmark))
to_mat <- function(v) { X <- matrix(NA_real_, length(mods), length(bens), dimnames = list(mods, bens))
                        X[cbind(match(cells$model, mods), match(cells$benchmark, bens))] <- cells[[v]]; X }
E <- to_mat("acc"); Eb <- to_mat("best")
cat(nrow(E), "models x", ncol(E), "benchmarks;", sum(!is.na(E)), "observed cells (", round(100 * mean(!is.na(E)), 1), "% )\n")
Ei <- pca_impute(E)
fwrite(cbind(data.table(model = mods), as.data.table(E)), file.path(out, "matrix_observed.csv"))
fwrite(cbind(data.table(model = mods), as.data.table(Ei)), file.path(out, "matrix_imputed.csv"))
cc <- rowSums(is.na(E)) == 0

set.seed(2207)
loo <- lapply(seq_len(nrow(E)), function(i) pca_impute(E[-i, ]))
perm <- lapply(seq_len(N_PERM), function(i) pca_impute(apply(E, 2, function(x) { o <- !is.na(x); x[o] <- x[o][sample(sum(o))]; x })))
V <- list(
  list("observed accuracy (pooled), Ruan-imputed", "all", list(Ei)),
  list("leave one model out (pooled, Ruan-imputed)", "all", loo),
  list("best run per cell, Ruan-imputed", "all", list(pca_impute(Eb))),
  list("observed accuracy (pooled), complete-case models", paste0("complete (", sum(cc), " models)"), list(E[cc, , drop = FALSE])),
  list("permutation null (observed values permuted within columns)", "all", perm),
  list("permutation null, complete-case models", paste0("complete (", sum(cc), " models)"),
       lapply(seq_len(N_PERM), function(i) apply(E[cc, , drop = FALSE], 2, sample))))
ve <- rbindlist(lapply(V, function(v) rbindlist(lapply(c(FALSE, TRUE), function(sc) {
  S <- sapply(v[[3]], pc_share, scale = sc); if (is.null(dim(S))) S <- matrix(S); C <- apply(S, 2, cumsum)
  if (is.null(dim(C))) C <- matrix(C)
  q <- function(A, p) apply(A, 1, quantile, p, type = 7)
  data.table(fit = "hal_empirical", variant = v[[1]], rows = v[[2]], n_rows = nrow(v[[3]][[1]]), n_cols = ncol(E),
             preprocessing = if (sc) "standardised (correlation PCA)" else "Ruan: centred, unscaled",
             n_mats = length(v[[3]]), pc = seq_len(nrow(S)), share = q(S, 0.5), share_lo = q(S, 0.025), share_hi = q(S, 0.975),
             cum = q(C, 0.5), cum_lo = q(C, 0.025), cum_hi = q(C, 0.975))
}))))
fwrite(ve, file.path(out, "variance_explained.csv"))
pc <- prcomp(Ei, center = TRUE, scale. = FALSE)
fwrite(data.table(benchmark = bens, mean = colMeans(Ei), sd = apply(Ei, 2, sd), n_observed = colSums(!is.na(E)), pc$rotation[, 1:3]),
       file.path(out, "loadings.csv"))
fwrite(data.table(model = mods, n_benchmarks_observed = rowSums(!is.na(E)), pc$x[, 1:3]), file.path(out, "scores.csv"))
print(dcast(ve[pc <= 3], variant + rows + preprocessing ~ pc, value.var = "cum", fun.aggregate = function(x) round(100 * x, 1)))
print(ve[pc == 3, .(variant, preprocessing, cum = round(100 * cum, 1), lo = round(100 * cum_lo, 1), hi = round(100 * cum_hi, 1))])
print(round(pc$rotation[, 1:2], 2))
