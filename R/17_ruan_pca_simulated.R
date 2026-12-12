# Ruan et al. (2024, Observational Scaling Laws) PCA on a GLMER-simulated, noiseless model x benchmark accuracy matrix
# (DESIGN.md "Ruan et al. PCA on a GLMER-simulated, noiseless agent-eval matrix"; REPORT.md section 6.3).
# Cell = mean over the benchmark's tasks of plogis(predicted logit) from predict() with only the task, model and
# model:benchmark random effects (no run effect), effort = default, generalist = FALSE, scaffold terms at 0 (median scaffold). PCA as Ruan: accuracy,
# mean-centred, unscaled; missing cells (empirical / masked variants only) by Ruan's PC-1 imputation.
# Usage: ./run_R.sh R/17_ruan_pca_simulated.R [n_draws=500]
source("R/expanded_common.R")
args <- commandArgs(trailingOnly = TRUE)
N_DRAWS <- if (length(args) >= 1) as.integer(args[1]) else 500L
N_PERM <- 1000L; MIN_BENCH <- 3L
OUT <- path("results/ruan_pca")

# Gauss-Hermite nodes / weights for N(0, 1), used only for the scaffold-integrated sensitivity (Golub-Welsch on the probabilists' Hermite recurrence)
gh <- local({ n <- 20; e <- eigen(diag(0, n) + { J <- matrix(0, n, n); J[cbind(1:(n - 1), 2:n)] <- J[cbind(2:n, 1:(n - 1))] <- sqrt(1:(n - 1)); J },
                                   symmetric = TRUE); list(z = e$values, w = e$vectors[1, ]^2) })
stopifnot(abs(sum(gh$w) - 1) < 1e-12, abs(sum(gh$w * gh$z^2) - 1) < 1e-10)

# related_methods/07_observational_scaling/fit.R: pca_impute (ryoungj/ObsScaling utils/data.py), verbatim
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
# variance shares of all PCs (Ruan: centred, no scaling; scale = TRUE is the correlation-matrix sensitivity)
pc_share <- function(P, scale = FALSE) { s <- prcomp(P, center = TRUE, scale. = scale)$sdev^2; s / sum(s) }

run_fit <- function(tag) {
  out <- file.path(OUT, if (tag == "expanded") paste0(tag, EXP_SFX) else tag); dir.create(out, recursive = TRUE, showWarnings = FALSE)
  if (tag == "expanded") {
    d <- copy(load_expanded_data(scaling = readRDS(file.path(EXP_DIR, "scaling.Rds")))$d)
    m <- readRDS(file.path(EXP_FITS, "selected_model.Rds")); d[, `:=`(succ = k, att = n)]
  } else {
    d <- copy(load_analysis_data("paper", scaling = readRDS(path("results/scaling.Rds")))$d)
    m <- readRDS(path("fits/selected_model.Rds")); d[, `:=`(succ = success, att = 1L)]
  }
  stopifnot(nobs(m) == nrow(d))
  cat("\n====", tag, ":", deparse1(formula(m)), "\n")
  vc <- setNames(as.data.frame(VarCorr(m))$sdcor, as.data.frame(VarCorr(m))$grp)
  s_run <- vc[["run"]]
  s_scaf <- sqrt(sum(vc[intersect(c("scaffold", "model:scaffold", "scaffold:benchmark"), names(vc))]^2))

  # grid: model x benchmark with the model's covariates
  mods <- unique(d[, .(model, provider, reasoning_model, release_years_z)]); stopifnot(!anyDuplicated(mods$model))
  mods <- mods[order(model)]; bens <- unique(d[, .(benchmark, domain)])[order(benchmark)]
  M <- nrow(mods); B <- nrow(bens)
  G <- CJ(mi = seq_len(M), bi = seq_len(B))
  G <- cbind(G, mods[G$mi], bens[G$bi])
  G[, effort := factor("default", levels = levels(d$effort))]; G[, generalist := FALSE]
  key <- paste(G$model, G$benchmark, sep = ":")

  # observed coverage and empirical accuracy (attempts pooled over runs, scaffolds and efforts)
  obs <- d[, .(n_runs = uniqueN(run), succ = sum(succ), att = sum(att)), by = .(model, benchmark)]
  G <- merge(G, obs[, .(model, benchmark, n_runs, obs_acc = succ / att)], by = c("model", "benchmark"), all.x = TRUE, sort = FALSE)
  G <- G[match(key, paste(model, benchmark, sep = ":"))]; G[is.na(n_runs), n_runs := 0L]
  stopifnot(identical(G$mi, rep(seq_len(M), each = B)))   # grid order (mi, bi) from CJ: G[bi == b] is in model order
  observed <- G$n_runs > 0
  n_bench_obs <- tapply(observed, G$model, sum)[mods$model]
  cat(M, "models x", B, "benchmarks;", sum(observed), "observed cells (", round(100 * mean(observed), 1), "% )\n")

  # plug-in simulated dataset: long-form model x task logits from predict(), with only the task, model and
  # model:benchmark random effects (no run term: the simulated data has no runs; scaffold terms at 0 = median scaffold;
  # unobserved model:benchmark levels get 0 via allow.new.levels). Cell = mean over the benchmark's tasks of plogis(logit).
  tasks <- unique(d[, .(benchmark, task = as.character(task))])
  LF <- CJ(mi = seq_len(M), ti = seq_len(nrow(tasks)))
  LF <- cbind(LF, mods[LF$mi], tasks[LF$ti])
  LF[, `:=`(domain = bens$domain[match(benchmark, bens$benchmark)], effort = factor("default", levels = levels(d$effort)),
            generalist = FALSE, task = factor(task, levels = levels(d$task)))]
  RE_FORM <- ~ (1 | task) + (1 | model) + (1 | model:benchmark)
  LF[, logit := predict(m, newdata = LF, re.form = RE_FORM, allow.new.levels = TRUE, type = "link")]
  LF[, p := plogis(logit)]
  fwrite(LF[, .(model, benchmark, task, logit, p)], file.path(out, "sim_task_probs.csv.gz"))
  cp <- LF[, .(p = mean(p)), by = .(model, benchmark)]
  P_plug <- matrix(NA_real_, M, B, dimnames = list(as.character(mods$model), as.character(bens$benchmark)))
  P_plug[cbind(match(cp$model, mods$model), match(cp$benchmark, bens$benchmark))] <- cp$p
  stopifnot(!anyNA(P_plug))

  # random effects (conditional modes and variances) for the posterior draws
  re <- ranef(m, condVar = TRUE)
  rv <- function(g, lev) { r <- re[[g]]; i <- match(lev, rownames(r)); pv <- attr(r, "postVar")[1, 1, ]
                           list(mode = ifelse(is.na(i), 0, r[i, 1]), sd = ifelse(is.na(i), vc[[g]], sqrt(pv[pmax(i, 1)])), seen = !is.na(i)) }
  um <- rv("model", as.character(G$model)); stopifnot(all(um$seen))
  umb <- rv("model:benchmark", key); stopifnot(identical(umb$seen, observed))
  ut <- rv("task", tasks$task); stopifnot(all(ut$seen))
  tb <- split(seq_len(nrow(tasks)), factor(tasks$benchmark, levels = levels(bens$benchmark)))[as.character(bens$benchmark)]
  fixed_part <- function(beta) predict(m, newdata = G, re.form = NA, type = "link", newparams = list(beta = beta, theta = getME(m, "theta")))
  # the draws' construction must reproduce predict() at the plug-in values
  eta_hat <- fixed_part(fixef(m)) + um$mode + umb$mode
  chk <- eta_hat[match(paste(LF$model, LF$benchmark), paste(G$model, G$benchmark))] + ut$mode[LF$ti]
  stopifnot(max(abs(chk - LF$logit)) < 1e-8)

  # cell matrix from a cell linear predictor (grid order) and task effects; s > 0 integrates a N(0, s^2) term by GH
  cell_mat <- function(eta, u_t, s = 0) {
    P <- matrix(NA_real_, M, B, dimnames = dimnames(P_plug))
    for (b in seq_len(B)) {
      A <- outer(eta[G$bi == b], u_t[tb[[b]]], "+")
      P[, b] <- if (s == 0) rowMeans(plogis(A)) else rowMeans(Reduce(`+`, lapply(seq_along(gh$z), function(k) gh$w[k] * plogis(A + s * gh$z[k]))))
    }
    P
  }
  # noisy counterpart: one simulated run per cell (run effect drawn, one Bernoulli attempt per task)
  noisy_mat <- function(eta, u_t) {
    P <- matrix(NA_real_, M, B, dimnames = dimnames(P_plug))
    for (b in seq_len(B)) {
      A <- outer(eta[G$bi == b] + rnorm(M, 0, s_run), u_t[tb[[b]]], "+")
      P[, b] <- rowMeans(matrix(rbinom(length(A), 1, plogis(A)), nrow(A)))
    }
    P
  }
  stopifnot(max(abs(cell_mat(eta_hat, ut$mode) - P_plug)) < 1e-10)
  P_plug_scaf <- cell_mat(eta_hat, ut$mode, s_scaf)   # sensitivity: scaffold terms integrated over their fitted distribution

  # posterior draws (+ the noisy counterpart from each draw)
  set.seed(1717)
  Vb <- as.matrix(vcov(m)); Lb <- chol(Vb)
  draws <- vector("list", N_DRAWS); draws_scaf <- draws; noisy <- draws
  for (r in seq_len(N_DRAWS)) {
    beta <- fixef(m) + as.vector(rnorm(length(fixef(m))) %*% Lb)
    umr <- rnorm(nlevels(G$model), um$mode[match(levels(G$model), G$model)], um$sd[match(levels(G$model), G$model)])
    eta <- fixed_part(beta) + umr[match(G$model, levels(G$model))] + rnorm(nrow(G), umb$mode, umb$sd)
    u_t <- rnorm(nrow(tasks), ut$mode, ut$sd)
    draws[[r]] <- cell_mat(eta, u_t); draws_scaf[[r]] <- cell_mat(eta, u_t, s_scaf); noisy[[r]] <- noisy_mat(eta, u_t)
  }
  dsum <- function(L) { a <- simplify2array(L); list(med = apply(a, 1:2, median), lo = apply(a, 1:2, quantile, 0.025), hi = apply(a, 1:2, quantile, 0.975)) }
  Dq <- dsum(draws)

  # simulated cell table
  cells <- data.table(model = G$model, benchmark = G$benchmark, domain = G$domain, observed, n_runs = G$n_runs, obs_acc = G$obs_acc,
                      p_plugin = P_plug[cbind(G$mi, G$bi)], p_draw_median = Dq$med[cbind(G$mi, G$bi)],
                      p_draw_lo = Dq$lo[cbind(G$mi, G$bi)], p_draw_hi = Dq$hi[cbind(G$mi, G$bi)],
                      p_plugin_scaffold_integrated = P_plug_scaf[cbind(G$mi, G$bi)])
  fwrite(cells, file.path(out, "sim_cells.csv"))
  cat("plug-in vs observed accuracy (observed cells): MAE", round(100 * cells[observed == TRUE, mean(abs(p_plugin - obs_acc))], 2),
      "pp, cor", round(cells[observed == TRUE, cor(p_plugin, obs_acc)], 3), "\n")

  # PCA variants
  E <- matrix(NA_real_, M, B, dimnames = dimnames(P_plug)); E[cbind(G$mi, G$bi)] <- G$obs_acc
  Pm <- P_plug; Pm[is.na(E)] <- NA
  keep <- n_bench_obs >= MIN_BENCH
  set.seed(1718)
  perm <- lapply(seq_len(N_PERM), function(i) apply(P_plug, 2, sample))
  V <- list(
    list("plug-in", "all", list(P_plug)),
    list("posterior draws", "all", draws),
    list("noisy (one simulated run per cell)", "all", noisy),
    list("plug-in, scaffold integrated", "all", list(P_plug_scaf)),
    list("posterior draws, scaffold integrated", "all", draws_scaf),
    list("plug-in, observed cells + Ruan imputation", "all", list(pca_impute(Pm))),
    list("empirical, observed cells + Ruan imputation", "all", list(pca_impute(E))),
    list("permutation null (columns permuted)", "all", perm),
    list("plug-in", paste0(">= ", MIN_BENCH, " benchmarks"), list(P_plug[keep, ])),
    list("posterior draws", paste0(">= ", MIN_BENCH, " benchmarks"), lapply(draws, function(P) P[keep, ])),
    list("noisy (one simulated run per cell)", paste0(">= ", MIN_BENCH, " benchmarks"), lapply(noisy, function(P) P[keep, ])))
  ve <- rbindlist(lapply(V, function(v) rbindlist(lapply(c(FALSE, TRUE), function(sc) {
    S <- sapply(v[[3]], pc_share, scale = sc); if (is.null(dim(S))) S <- matrix(S); C <- apply(S, 2, cumsum)
    if (is.null(dim(C))) C <- matrix(C)
    q <- function(A, p) apply(A, 1, quantile, p)
    data.table(fit = tag, variant = v[[1]], rows = v[[2]], n_rows = nrow(v[[3]][[1]]), n_cols = B,
               preprocessing = if (sc) "standardised (correlation PCA)" else "Ruan: centred, unscaled",
               n_mats = length(v[[3]]), pc = seq_len(nrow(S)), share = q(S, 0.5), share_lo = q(S, 0.025), share_hi = q(S, 0.975),
               cum = q(C, 0.5), cum_lo = q(C, 0.025), cum_hi = q(C, 0.975))
  }))))
  fwrite(ve, file.path(out, "variance_explained.csv"))
  pc <- prcomp(P_plug, center = TRUE, scale. = FALSE)
  fwrite(data.table(benchmark = rownames(pc$rotation), sd = apply(P_plug, 2, sd), pc$rotation[, 1:3]), file.path(out, "loadings_plugin.csv"))
  fwrite(data.table(model = rownames(pc$x), n_benchmarks_observed = n_bench_obs, pc$x[, 1:3]), file.path(out, "scores_plugin.csv"))
  print(ve[pc %in% c(1, 3), .(variant, rows, preprocessing, pc, share = round(100 * share, 1), cum = round(100 * cum, 1),
                             cum_lo = round(100 * cum_lo, 1), cum_hi = round(100 * cum_hi, 1))])
  invisible(ve)
}

ve <- rbindlist(lapply(c("expanded", "part1"), run_fit))
s <- dcast(ve[pc <= 3], fit + variant + rows + n_rows + n_cols + preprocessing ~ pc, value.var = c("share", "cum", "cum_lo", "cum_hi"))
s <- s[, .(fit, variant, rows, n_rows, n_cols, preprocessing, pc1 = share_1, pc2 = share_2, pc3 = share_3,
           pc1_3 = cum_3, pc1_3_lo = cum_lo_3, pc1_3_hi = cum_hi_3)]
fwrite(s, file.path(OUT, "summary_top3.csv"))
print(s[, lapply(.SD, function(x) if (is.numeric(x) && max(x) <= 1) round(100 * x, 1) else x)], nrows = 100)
