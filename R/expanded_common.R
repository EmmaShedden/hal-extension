# Expanded dataset (REPORT.md section 6): loader for data/expanded/analysis_{runs,tasks} built by
# scripts/expanded/build_expanded.py. Same predictors and coding as load_analysis_data() in R/common.R, except:
#  * the unit is run x task with binomial counts (k successes of n attempts): Terminal-Bench, tau2, MLE-bench, CORE v1.1
#    and tau-bench sources have repeated trials. With n = 1 (all HAL rows) the likelihood is the Bernoulli one of Part 1.
#  * provider has extra levels (providers with >= 2 fitted models; the rest pooled as "Other").
#  * benchmark has 16 levels (reference GAIA); domain keeps the 4 Part 1 levels.
source("R/common.R")
# EXP_VARIANT (env): "" = all sources (expanded_dataset/incidental_sources/runs.csv, a superset of the dedicated list);
#   "dedicated" = dedicated sources only (expanded_dataset/dedicated_sources/runs.csv; REPORT section 6). Selects the data / results / fits folders.
EXP_VARIANT <- Sys.getenv("EXP_VARIANT"); stopifnot(EXP_VARIANT %in% c("", "dedicated"))
EXP_SFX <- if (EXP_VARIANT == "dedicated") "_dedicated" else ""
EXP_DATA <- path(paste0("data/expanded", EXP_SFX))
EXP_DIR <- path(paste0("results/expanded", EXP_SFX)); dir.create(EXP_DIR, showWarnings = FALSE, recursive = TRUE)
EXP_FITS <- path(paste0("fits/expanded", EXP_SFX)); dir.create(EXP_FITS, showWarnings = FALSE, recursive = TRUE)
RESP <- "cbind(k, n - k)"

load_expanded_data <- function(origins = NULL, scaling = NULL) {
  runs <- fread(file.path(EXP_DATA, "analysis_runs.csv"))[in_fit == TRUE]
  if (!is.null(origins)) runs <- runs[origin %in% origins]
  tasks <- fread(file.path(EXP_DATA, "analysis_tasks.csv.gz"))
  d <- merge(tasks, runs[, .(run_key, origin, benchmark, domain, scaffold, generalist, model, provider = provider_f,
                             reasoning_model, effort, release_date)], by = "run_key")
  d[, run := run_key]
  d[, cell := paste(model, scaffold, benchmark, effort, sep = "|")]
  d[, release_years := as.numeric(as.Date(release_date) - as.Date("2024-01-01")) / 365.25]
  if (is.null(scaling)) scaling <- list(min_days = min(as.numeric(as.Date(runs$release_date) - as.Date("2024-01-01"))))
  d[, log_release_age := log(as.numeric(as.Date(release_date) - as.Date("2024-01-01")) - scaling$min_days + 30)]
  for (v in c("release_years", "log_release_age")) {
    if (is.null(scaling[[v]])) {
      ur <- unique(d[, c("model", v), with = FALSE])[[v]]
      scaling[[v]] <- c(center = mean(ur), scale = 2 * sd(ur))
    }
    d[[paste0(v, "_z")]] <- (d[[v]] - scaling[[v]][["center"]]) / scaling[[v]][["scale"]]
  }
  pl <- c("OpenAI", "Anthropic", "Google", "DeepSeek")
  d[, provider := factor(provider, levels = c(pl, sort(setdiff(unique(provider), pl))))]
  d[, effort := factor(effort, levels = c("none", "default", "low", "high"))]
  d[, reasoning_model := as.logical(reasoning_model)]
  d[, generalist := as.logical(generalist)]
  d[, benchmark := factor(benchmark, levels = c("GAIA", setdiff(sort(unique(benchmark)), "GAIA")))]
  d[, domain := factor(domain)]
  for (v in c("model", "scaffold", "task", "cell", "run")) d[[v]] <- factor(d[[v]])
  list(d = d, scaling = scaling)
}

# metrics on attempts (each run x task row expanded to its n Bernoulli attempts)
attempt_metrics <- function(p, k, n) {
  y <- c(rep(1, sum(k)), rep(0, sum(n - k))); pp <- c(rep(p, k), rep(p, n - k))
  task_metrics(pp, y)
}
run_level_bin <- function(dt, pcol = "p") {
  r <- dt[, .(obs = sum(k) / sum(n), pred = sum(get(pcol) * n) / sum(n), n = sum(n)), by = .(run, cell, benchmark, origin)]
  r[, abs_err_pp := 100 * abs(pred - obs)]
  r
}
