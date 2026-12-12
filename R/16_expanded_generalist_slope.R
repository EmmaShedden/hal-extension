# Expanded dataset, post-selection exploratory check (not part of the pre-registered candidate class):
# does the release-date slope differ for generalist harnesses? Refit the selected model (c023) with
# + release_years_z:generalist and compare by LRT (1 df) and AIC.
# Usage: ./run_R.sh R/16_expanded_generalist_slope.R
source("R/expanded_common.R")
out <- file.path(EXP_DIR, "generalist_slope"); dir.create(out, showWarnings = FALSE)
sc <- readRDS(file.path(EXP_DIR, "scaling.Rds"))
d <- load_expanded_data(scaling = sc)$d
m0 <- readRDS(file.path(EXP_FITS, "selected_model.Rds"))
stopifnot(nobs(m0) == nrow(d))

# release spread among generalist vs non-generalist models (identification of the slope difference)
rs <- unique(d[, .(model, generalist, release_years)])[, .(n_models = .N, min = min(release_years), median = median(release_years),
                                                          max = max(release_years), sd = sd(release_years)), by = generalist]
print(rs); fwrite(rs, file.path(out, "release_spread_by_generalist.csv"))

t0 <- Sys.time()
m1 <- update(m0, . ~ . + release_years_z:generalist, start = list(theta = getME(m0, "theta")), control = CTRL)
cat("fit time (min):", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "\n")
saveRDS(m1, file.path(EXP_FITS, "generalist_slope_model.Rds"))
cat("singular:", isSingular(m1), " conv msgs:", paste(m1@optinfo$conv$lme4$messages, collapse = "; "), "\n")

a <- anova(m0, m1)
print(a)
lrt <- data.frame(model = { s <- readLines(file.path(EXP_DIR, "selected_formula.txt"))[1]; c(s, paste(s, "+ release_years_z:generalist")) }, AIC = AIC(m0, m1)$AIC, BIC = BIC(m0, m1)$BIC,
                  logLik = c(logLik(m0), logLik(m1)), chisq = c(NA, a$Chisq[2]), df = c(NA, a$Df[2]), p = c(NA, a$`Pr(>Chisq)`[2]))
fwrite(lrt, file.path(out, "lrt.csv"))

fe <- data.frame(term = names(fixef(m1)), estimate = fixef(m1), se = sqrt(diag(as.matrix(vcov(m1)))))
fe$z <- fe$estimate / fe$se; fe$p <- 2 * pnorm(-abs(fe$z))
fe$lo <- fe$estimate - 1.96 * fe$se; fe$hi <- fe$estimate + 1.96 * fe$se
fwrite(fe, file.path(out, "fixed_effects.csv"))
s <- sc$release_years[["scale"]]
key <- fe[grepl("release|generalist", fe$term), ]
key_py <- transform(key, est_per_year = estimate / s, lo_per_year = lo / s, hi_per_year = hi / s)
print(key_py[, c("term", "estimate", "se", "p", "est_per_year", "lo_per_year", "hi_per_year")], digits = 3)

# variance components side by side
vc <- merge(as.data.frame(VarCorr(m0))[, c("grp", "sdcor")], as.data.frame(VarCorr(m1))[, c("grp", "sdcor")],
            by = "grp", suffixes = c("_c023", "_plus_slope"))
print(vc, digits = 3); fwrite(vc, file.path(out, "variance_components.csv"))
