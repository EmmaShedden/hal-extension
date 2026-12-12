# Expanded dataset: release-date slope per domain (logits per year) with Wald 95 % CIs from the selected model's vcov,
# and the release-date range of the models observed in each domain (figures: scripts/make_domain_slope_figures.py);
# Tukey-adjusted pairwise contrasts of the domain slopes (emmeans::emtrends + pairs, as R/03's benchmark contrasts).
# Usage: [EXP_VARIANT=dedicated] ./run_R.sh R/21_expanded_domain_slopes.R
source("R/expanded_common.R")
sc <- readRDS(file.path(EXP_DIR, "scaling.Rds"))
d <- load_expanded_data(scaling = sc)$d
m <- readRDS(file.path(EXP_FITS, "selected_model.Rds"))
stopifnot(nobs(m) == nrow(d))
b <- fixef(m); V <- as.matrix(vcov(m)); per_year <- 1 / sc$release_years[["scale"]]
doms <- levels(d$domain)
out <- rbindlist(lapply(doms, function(dm) {
  w <- setNames(numeric(length(b)), names(b)); w["release_years_z"] <- 1
  ia <- paste0("release_years_z:domain", dm); if (ia %in% names(b)) w[ia] <- 1
  est <- sum(w * b); se <- sqrt(drop(t(w) %*% V %*% w))
  r <- unique(d[domain == dm, .(model, release_date)])
  data.table(domain = dm, est_per_year = est * per_year, se_per_year = se * per_year,
             lo = (est - 1.96 * se) * per_year, hi = (est + 1.96 * se) * per_year,
             n_models = nrow(r), release_min = as.character(min(as.Date(r$release_date))), release_max = as.character(max(as.Date(r$release_date))))
}))
out[, center_date := as.character(as.Date("2024-01-01") + sc$release_years[["center"]] * 365.25)]
out[, all_min := as.character(min(as.Date(d$release_date)))][, all_max := as.character(max(as.Date(d$release_date)))]
print(out)
fwrite(out, file.path(EXP_DIR, "part1", "domain_slopes.csv"))

# pairwise slope differences between domains, Tukey-adjusted over the 4 domains (logit scale; per_year = per z unit / scale)
suppressPackageStartupMessages(library(emmeans)); emm_options(rg.limit = 1e5)  # all-sources grid exceeds the default 10,000 rows (as R/14)
et <- emtrends(m, ~ domain, var = "release_years_z", data = d, nesting = NULL)
es <- as.data.frame(summary(et))
stopifnot(all.equal(es$release_years_z.trend[match(out$domain, es$domain)] * per_year, out$est_per_year, tolerance = 1e-6))
pc <- as.data.frame(summary(pairs(et, adjust = "tukey"), infer = TRUE))
pc$contrast <- gsub("[()]", "", pc$contrast)
for (v in c("estimate", "SE", "asymp.LCL", "asymp.UCL")) pc[[paste0(v, "_per_year")]] <- pc[[v]] * per_year
print(pc, digits = 4)
fwrite(pc, file.path(EXP_DIR, "part1", "domain_slope_contrasts_tukey.csv"))
