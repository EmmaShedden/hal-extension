# Part 1: profile-likelihood 95 % CIs for every random-effect SD of the selected model (c028), lme4::profile + confint,
# one SD per core. First run from a scratch script on 2026-11-13 against an earlier Part 1 fit; rerun here on the current one.
# (For the expanded c023, lme4::profile ran > 4 h for the task SD alone; see R/25 for the hand-computed profile.)
# Usage: ./run_R.sh R/26_part1_profile_re_sd.R   (writes results/part1/random_effects_sd_profile_ci.csv)
suppressPackageStartupMessages({ library(lme4); library(parallel); library(data.table) })
out <- "results/part1"
m <- readRDS("fits/selected_model.Rds")
th <- getME(m, "theta"); k <- length(th)
grp <- sub("\\.\\(Intercept\\)$", "", names(th))
cat("profiling", k, "SDs\n")

res <- mclapply(seq_len(k), function(i) {
  t0 <- Sys.time()
  warns <- character()
  r <- tryCatch(withCallingHandlers({
    p <- profile(m, which = i, signames = FALSE, alphamax = 0.01, maxpts = 100, delta.cutoff = 1/8)
    ci <- confint(p, level = 0.95)
    list(lo = ci[1, 1], hi = ci[1, 2], npts = nrow(p))
  }, warning = function(w) { warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") }),
  error = function(e) list(lo = NA, hi = NA, npts = NA, err = conditionMessage(e)))
  r$status <- if (!is.null(r$err)) paste("error:", r$err) else if (length(warns))
    paste("ok; warnings:", paste(unique(substr(warns, 1, 80)), collapse = " | ")) else "ok"
  r$err <- NULL
  r$secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  cat(sprintf("[%s] %s: %s (%.0fs)\n", format(Sys.time(), "%H:%M:%S"), grp[i], r$status, r$secs))
  r
}, mc.cores = k, mc.preschedule = FALSE)

tab <- data.table(grp = grp, sd = unname(th),
  sd_lo = sapply(res, `[[`, "lo"), sd_hi = sapply(res, `[[`, "hi"),
  status = sapply(res, `[[`, "status"), npts = sapply(res, `[[`, "npts"), secs = sapply(res, `[[`, "secs"))
tab[, `:=`(var = sd^2, var_lo = sd_lo^2, var_hi = sd_hi^2)]
fwrite(tab, file.path(out, "random_effects_sd_profile_ci.csv"))
print(tab)
