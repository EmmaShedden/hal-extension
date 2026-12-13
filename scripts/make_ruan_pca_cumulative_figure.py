"""Combined Ruan-style PCA figure: cumulative variance share (PC1, PC1-2, ..., PC1-5), one colour per matrix.
  HAL empirical, pooled + 4 harness x effort splits : R/22 / R/27 (no GLMER), Ruan-imputed, centred unscaled
  HAL GLMER c028 simulated                          : R/17 part1, posterior draws (median, 95 % interval as error bar)
  Ruan et al. non-agentic baseline                  : method 07 external benchmark PCA (Ruan replication)
No permutation null. Writes results/ruan_pca/figures/pc_cumulative_combined.png and the plotted values as
results/ruan_pca/pc_cumulative_combined.csv.
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

K = 5
INK, INK2 = "#191919", "#666666"
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]  # dataviz reference slots 1-7

sp = pd.read_csv("results/ruan_pca/hal_empirical/variance_explained_splits.csv")
series = []
for v, lab in [("pooled (all harnesses, efforts)", "HAL empirical, pooled"),
               ("generalist harness, default effort", "HAL empirical, generalist, default effort"),
               ("generalist harness, highest effort", "HAL empirical, generalist, highest effort"),
               ("benchmark-specific harness, default effort", "HAL empirical, benchmark-specific, default effort"),
               ("benchmark-specific harness, highest effort", "HAL empirical, benchmark-specific, highest effort")]:
    s = sp[sp.variant == v].sort_values("pc")
    series.append((f"{lab} ({s.n_rows.iloc[0]}×{s.n_cols.iloc[0]})", s.pc.values, s.cum.values, None, None))
ve = pd.read_csv("results/ruan_pca/part1/variance_explained.csv")
g = ve[(ve.variant == "posterior draws") & (ve.rows == "all") & ve.preprocessing.str.startswith("Ruan")].sort_values("pc")
series.append((f"HAL GLMER c028 simulated, posterior draws ({g.n_rows.iloc[0]}×{g.n_cols.iloc[0]})",
               g.pc.values, g.cum.values, g.cum_lo.values, g.cum_hi.values))
pv = pd.read_csv("related_methods/07_observational_scaling/results/pca_variance.csv")
nrow = len(pd.read_csv("related_methods/07_observational_scaling/results/external_scores.csv"))
series.append((f"Ruan et al. non-agentic baseline ({nrow}×{len(pv)})", range(1, len(pv) + 1), pv.var_share.cumsum().values, None, None))

rows = []
for lab, pcs, cum, lo, hi in series:
    for i, (p, c) in enumerate(zip(pcs, cum)):
        if p <= K:
            rows.append(dict(series=lab, pcs=f"PC1–{p}" if p > 1 else "PC1", cum_pct=round(100 * c, 1),
                             lo_pct=None if lo is None else round(100 * lo[i], 1), hi_pct=None if hi is None else round(100 * hi[i], 1)))
tab = pd.DataFrame(rows)
tab.to_csv("results/ruan_pca/pc_cumulative_combined.csv", index=False)

fig, ax = plt.subplots(figsize=(11, 5.2))
n = len(series); gw = 0.84; w = gw / n
for j, ((lab, pcs, cum, lo, hi), col) in enumerate(zip(series, COLORS)):
    pcs = list(pcs)[:K]; cum = 100 * pd.Series(cum[:K])
    x = [p - gw / 2 + w * (j + 0.5) for p in pcs]
    err = None if lo is None else [cum - 100 * pd.Series(lo[:K]), 100 * pd.Series(hi[:K]) - cum]
    ax.bar(x, cum, w * 0.9, color=col, label=lab, yerr=err, error_kw=dict(ecolor=INK, lw=0.9, capsize=1.5))
    ax.text(x[0], cum.iloc[0] + (100 * hi[0] - cum.iloc[0] if hi is not None else 0) + 1, f"{cum.iloc[0]:.0f}",
            ha="center", va="bottom", fontsize=7, color=INK)
ax.set_xticks(range(1, K + 1)); ax.set_xticklabels(["PC1"] + [f"PC1–{k}" for k in range(2, K + 1)])
ax.set_ylabel("cumulative variance explained (%)", color=INK); ax.set_ylim(0, 105)
ax.set_title("Ruan-style PCA: cumulative variance share, HAL paper matrices vs Ruan et al. non-agentic baseline\n"
             "(centred, unscaled; missing cells by Ruan PC-1 imputation; labels on PC1 bars = PC1 %; error bars = 95 % over posterior draws)",
             fontsize=10, color=INK)
ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.tick_params(colors=INK2)
ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.savefig("results/ruan_pca/figures/pc_cumulative_combined.png", dpi=160, bbox_inches="tight")
print(tab.pivot(index="series", columns="pcs", values="cum_pct").to_string())
