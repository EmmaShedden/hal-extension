# Ruan-style PCA of the empirical HAL paper matrix, split by harness type and reasoning effort (REPORT E4, combined bar plot).
# Same data, imputation (Ruan pca_impute) and preprocessing (centred, unscaled) as R/22's pooled primary; the matrix is
# successes / attempts per model x benchmark, restricted to:
#   harness: generalist scaffolds vs benchmark-specific scaffolds
#   effort:  "default" tier per model x benchmark x harness cell (default if run, else none = thinking off, else the lowest
#            tier run, e.g. o4-mini low) vs the highest tier run in that cell.
# Benchmarks observed for < 2 models in a split are dropped from that split.
# Usage: ./run_R.sh R/27_ruan_pca_empirical_splits.R   Output: results/ruan_pca/hal_empirical/variance_explained_splits.csv
source("R/common.R")
suppressPackageStartupMessages(library(data.table))
src <- readLines("R/22_ruan_pca_empirical.R"); i <- grep("^pca_impute", src); j <- i + which(src[i:length(src)] == "}")[1] - 1
eval(parse(text = src[i:j]))

d <- copy(load_analysis_data("paper")$d)[, effort := as.character(effort)]
ord <- c(none = 0, low = 1, default = 2, high = 3)
stopifnot(all(unique(d$effort) %in% names(ord)))
d[, rank := ord[effort]]
d[, def_pick := { e <- unique(effort); if ("default" %in% e) "default" else if ("none" %in% e) "none" else e[which.min(ord[e])] },
  by = .(model, benchmark, generalist)]
d[, hi_pick := effort[which.max(rank)], by = .(model, benchmark, generalist)]

mk <- function(x) {
  c <- x[, .(acc = sum(success) / .N), by = .(model, benchmark)]
  W <- dcast(c, model ~ benchmark, value.var = "acc"); S <- as.matrix(W[, -1]); rownames(S) <- as.character(W$model)
  S[, colSums(!is.na(S)) >= 2, drop = FALSE]
}
splits <- list(
  "pooled (all harnesses, efforts)"          = d,
  "generalist harness, default effort"        = d[generalist == TRUE & effort == def_pick],
  "generalist harness, highest effort"        = d[generalist == TRUE & effort == hi_pick],
  "benchmark-specific harness, default effort" = d[generalist == FALSE & effort == def_pick],
  "benchmark-specific harness, highest effort" = d[generalist == FALSE & effort == hi_pick])
ve <- rbindlist(lapply(names(splits), function(nm) {
  S <- mk(splits[[nm]]); s <- prcomp(pca_impute(S), center = TRUE, scale. = FALSE)$sdev^2; s <- s / sum(s)
  data.table(fit = "hal_empirical", variant = nm, n_rows = nrow(S), n_cols = ncol(S), pct_missing = 100 * mean(is.na(S)),
             benchmarks = paste(colnames(S), collapse = "; "), pc = seq_along(s), share = s, cum = cumsum(s))
}))
fwrite(ve, path("results/ruan_pca/hal_empirical/variance_explained_splits.csv"))
print(dcast(ve[pc <= 4], variant + n_rows + n_cols + round(pct_missing, 1) ~ pc, value.var = "cum", fun.aggregate = function(x) round(100 * x, 1)))
