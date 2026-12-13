# Expanded dataset: profile-likelihood 95 % CI for the task random-effect SD of the selected model (c023).
# lme4::profile() (as used for Part 1 c028 on 2026-11-13) ran > 4 h on c023 without output and was stopped, so the
# profile is computed by hand: the Laplace deviance from glmer(devFunOnly = TRUE) (the fitted model's -2 logLik),
# minimised over the other SDs and the fixed effects (nloptwrap, warm start at the fit) with the task SD held at
# each grid value. The CI is where the signed root deviance zeta = sign(s - s_hat) * sqrt(dev(s) - dev_min) crosses
# +/- 1.96 (interpolation spline of zeta on s, as lme4's confint.thpr). Each grid point is logged as it finishes.
# Usage: [EXP_VARIANT=dedicated] ./run_R.sh R/25_expanded_profile_task_sd.R [n_cores] [offsets, comma-separated]
source("R/expanded_common.R")
suppressPackageStartupMessages(library(parallel))
args <- commandArgs(TRUE)
ncores <- if (length(args) >= 1) as.integer(args[1]) else 6
offs <- if (length(args) >= 2) as.numeric(strsplit(args[2], ",")[[1]]) else c(-0.18, -0.12, -0.06, 0.06, 0.12, 0.18)
d <- load_expanded_data(scaling = readRDS(file.path(EXP_DIR, "scaling.Rds")))$d
m <- readRDS(file.path(EXP_FITS, "selected_model.Rds"))
th <- getME(m, "theta"); b <- fixef(m); it <- which(names(th) == "task.(Intercept)"); stopifnot(length(it) == 1)
dev_hat <- -2 * as.numeric(logLik(m)); s_hat <- unname(th[it])
out <- file.path(EXP_DIR, "part1"); logf <- file.path(out, "task_sd_profile_points.log")
cat(sprintf("[%s] s_hat %.4f dev_hat %.3f; %d points on %d cores\n", format(Sys.time(), "%T"), s_hat, dev_hat, length(offs), ncores),
    file = logf)

pts <- mclapply(offs, function(o) {
  t0 <- Sys.time(); s <- s_hat + o
  df <- glmer(formula(m), data = d, family = binomial, control = CTRL, devFunOnly = TRUE)
  par0 <- c(th[-it], b); lo <- c(rep(0, length(th) - 1), rep(-Inf, length(b)))
  f <- function(p) df(c(append(p[seq_len(length(th) - 1)], s, after = it - 1), p[-seq_len(length(th) - 1)]))
  r <- lme4::nloptwrap(par0, f, lower = lo, upper = rep(Inf, length(par0)), control = list(maxeval = 1e5))
  secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  row <- data.table(offset = o, sd = s, dev = r$fval, ddev = r$fval - dev_hat, evals = r$feval, conv = r$conv, secs = secs)
  cat(sprintf("[%s] sd %.4f  dev - dev_hat %.4f  evals %d  conv %s  %.0f s\n", format(Sys.time(), "%T"), s, row$ddev,
              r$feval, r$conv, secs), file = logf, append = TRUE)
  row
}, mc.cores = ncores, mc.preschedule = FALSE)

P <- rbind(data.table(offset = 0, sd = s_hat, dev = dev_hat, ddev = 0, evals = NA_integer_, conv = NA_real_, secs = NA_real_),
           rbindlist(pts))[order(sd)]
dev_min <- min(P$dev)
if (dev_min < dev_hat - 1e-3) cat(sprintf("NOTE: a profile point is below the fitted deviance by %.4f\n", dev_hat - dev_min))
s_min <- P$sd[which.min(P$dev)]
P[, zeta := sign(sd - s_min) * sqrt(pmax(dev - dev_min, 0))]
sp <- splinefun(P$zeta, P$sd, method = "monoH.FC")
ci <- if (min(P$zeta) < -1.96 && max(P$zeta) > 1.96) sp(c(-1.96, 1.96)) else c(NA, NA)
fwrite(P, file.path(out, "task_sd_profile_points.csv"))
res <- data.table(grp = "task", sd = s_hat, sd_lo = ci[1], sd_hi = ci[2], var = s_hat^2, var_lo = ci[1]^2, var_hi = ci[2]^2,
                  n_points = nrow(P), dev_min_minus_dev_hat = dev_min - dev_hat)
print(P); print(res)
fwrite(res, file.path(out, "task_sd_profile_ci.csv"))
