# Expanded dataset: Tukey-adjusted pairwise benchmark contrasts (logit scale) from the saved selected model, as R/03's Part 1
# contrasts (emmeans pairwise, equal weights over the other factors, release date at its centre z = 0; contrasts between
# benchmarks of different domains depend on that date because of the domain release slopes). R/14 omitted this step;
# run separately so the drop-one LRT refits are not repeated. Usage: [EXP_VARIANT=dedicated] ./run_R.sh R/24_expanded_benchmark_contrasts.R
source("R/expanded_common.R")
suppressPackageStartupMessages(library(emmeans))
emm_options(rg.limit = 1e5)  # all-sources grid exceeds the default 10,000 rows (as R/14)
d <- load_expanded_data(scaling = readRDS(file.path(EXP_DIR, "scaling.Rds")))$d
m <- readRDS(file.path(EXP_FITS, "selected_model.Rds"))
stopifnot(nobs(m) == nrow(d))
emm <- emmeans(m, ~ benchmark, at = list(release_years_z = 0), data = d, nesting = NULL)
e0 <- fread(file.path(EXP_DIR, "part1", "emmeans_benchmark.csv"))  # R/14's marginal means: same reference grid
stopifnot(all.equal(as.data.frame(summary(emm))$emmean, e0$emmean, tolerance = 1e-6))
pc <- as.data.frame(summary(pairs(emm, adjust = "tukey"), infer = TRUE))
pc$contrast <- gsub("[()]", "", pc$contrast); pc$OR <- exp(pc$estimate)
cat(nrow(pc), "contrasts,", sum(pc$p.value < 0.05), "with Tukey p < 0.05\n")
fwrite(pc, file.path(EXP_DIR, "part1", "contrasts_benchmark_tukey.csv"))
