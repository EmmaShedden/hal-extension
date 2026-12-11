# Expanded dataset, Part 1a (REPORT.md section 6): the Part 1 candidate class (R/candidates.R, 64 formulas), validity
# filter and PF-3 selection (lowest AIC among converged fits; heredity; zero components kept), on the expanded data.
# Usage: ./run_R.sh R/13_expanded_fit.R [n_cores]
source("R/expanded_common.R"); source("R/candidates.R"); source("R/metrics.R")
suppressPackageStartupMessages(library(parallel))
args <- commandArgs(TRUE); ncores <- if (length(args)) as.integer(args[1]) else 64
unlink(file.path(EXP_FITS, "candidates"), recursive = TRUE); dir.create(file.path(EXP_FITS, "candidates"), showWarnings = FALSE)

L <- load_expanded_data(); d <- L$d
saveRDS(L$scaling, file.path(EXP_DIR, "scaling.Rds"))
cat("run-task rows", nrow(d), "attempts", sum(d$n), "runs", nlevels(d$run), "cells", nlevels(d$cell), "tasks", nlevels(d$task),
    "models", nlevels(d$model), "scaffolds", nlevels(d$scaffold), "benchmarks", nlevels(d$benchmark), "\n")

base_fx <- sprintf(FIXED_BASE, RD_OPTS[["linear"]])
X <- model.matrix(as.formula(paste("k ~", base_fx)), d)
q <- qr(X); aliased <- if (q$rank < ncol(X)) colnames(X)[q$pivot[(q$rank + 1):ncol(X)]] else character(0)
cat("aliased base columns:", if (length(aliased)) paste(aliased, collapse = ", ") else "none", "\n")
stopifnot(!length(aliased))

cands <- enumerate_candidates(RESP)
cands <- validity_filter(cands, d)
cands <- cands[!duplicated(cands$formula), ]
cands$id <- sprintf("c%03d", seq_len(nrow(cands)))
fwrite(cands, file.path(EXP_DIR, "candidates.csv"))
cat("candidates:", nrow(cands), "valid:", sum(cands$valid), "\n"); print(table(cands$reason[!cands$valid]))

v <- cands[cands$valid, ]
t0 <- Sys.time()
FR <- fit_and_reduce(setNames(v$formula, v$id), function(f) glmer(f, data = d, family = binomial, control = CTRL),
                     mapper = function(x, f) mclapply(x, f, mc.cores = min(ncores, length(x)), mc.preschedule = FALSE),
                     save_dir = file.path(EXP_FITS, "candidates"), reduce = FALSE, allow_singular = TRUE)
cat("fitting wall time (min):", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "\n")
met <- merge(FR$metrics, cands[, c("id", "rd", "bench", "re_opt")], by = "id", all.x = TRUE)
met <- met[order(met$AIC), ]
fwrite(met, file.path(EXP_DIR, "candidate_metrics.csv"))
cat("fits:", nrow(met), "singular:", sum(met$singular, na.rm = TRUE), "conv warnings:", sum(met$conv_warning), "eligible:", sum(met$eligible), "\n")
sel <- met[met$eligible, ][1, ]
cat("SELECTED:", sel$id, "\n", sel$formula, "\nAIC", sel$AIC, "BIC", sel$BIC, "\n")
writeLines(c(sel$id, sel$formula), file.path(EXP_DIR, "selected_formula.txt"))
file.copy(file.path(EXP_FITS, "candidates", paste0(sel$id, ".Rds")), file.path(EXP_FITS, "selected_model.Rds"), overwrite = TRUE)
