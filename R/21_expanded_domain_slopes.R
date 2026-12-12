# Expanded dataset: release-date slope per domain (logits per year) with Wald 95 % CIs from the selected model's vcov,
# and the release-date range of the models observed in each domain (figures: scripts/make_domain_slope_figures.py).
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
