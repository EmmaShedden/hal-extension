"""Ruan-style PCA figures: cumulative variance share (PC1, PC1-2, ..., PC1-5), one colour per matrix.
  HAL empirical, pooled + 4 harness x effort splits : R/22 / R/27 (no GLMER), Ruan-imputed, centred unscaled
  HAL GLMER c028 simulated                          : R/17 part1, plug-in matrix from predict() (task, model, model:benchmark REs; default effort, median scaffold)
  Expanded GLMER c023 simulated                      : R/17 expanded (all sources), plug-in matrix from predict()
  Ruan et al. non-agentic baseline                  : method 07 external benchmark PCA (Ruan replication)
Ruan baseline first, in light gray (#b0b0b0); left-panel bars use matplotlib's default colours, the splits panel a mix of default-cycle, seaborn husl and seaborn colorblind colours. No permutation null. Writes results/ruan_pca/figures/pc_cumulative.png (and pc_cumulative_nodims.png, legend without matrix
dimensions), two panels:
left = baseline, pooled HAL data and the 2 GLMER predict() matrices; right = the 4 harness x effort splits only;
colours are shared across panels. Plotted values (all series) in
results/ruan_pca/pc_cumulative_combined.csv.
"""
import re
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

K = 5

sp = pd.read_csv("results/ruan_pca/hal_empirical/variance_explained_splits.csv")
series = []
for v, lab in [("pooled (all harnesses, efforts)", "HAL data, pooled"),
               ("generalist harness, default effort", "HAL data, generalist, default effort"),
               ("generalist harness, highest effort", "HAL data, generalist, highest effort"),
               ("benchmark-specific harness, default effort", "HAL data, specialist, default effort"),
               ("benchmark-specific harness, highest effort", "HAL data, specialist, highest effort")]:
    s = sp[sp.variant == v].sort_values("pc")
    series.append((f"{lab} ({s.n_rows.iloc[0]}×{s.n_cols.iloc[0]})", s.pc.values, s.cum.values, None, None))
series[1:5] = sorted(series[1:5], key=lambda s: s[2][0])  # the 4 harness x effort splits: PC1 lowest to highest
ve = pd.read_csv("results/ruan_pca/part1/variance_explained.csv")
g = ve[(ve.variant == "plug-in") & (ve.rows == "all") & ve.preprocessing.str.startswith("Ruan")].sort_values("pc")
series.append((f"GLMER (HAL dataset), simulated ({g.n_rows.iloc[0]}×{g.n_cols.iloc[0]})", g.pc.values, g.cum.values, None, None))
ve = pd.read_csv("results/ruan_pca/expanded/variance_explained.csv")
g = ve[(ve.variant == "plug-in") & (ve.rows == "all") & ve.preprocessing.str.startswith("Ruan")].sort_values("pc")
series.append((f"GLMER (expanded dataset), simulated ({g.n_rows.iloc[0]}×{g.n_cols.iloc[0]})", g.pc.values, g.cum.values, None, None))
pv = pd.read_csv("related_methods/07_observational_scaling/results/pca_variance.csv")
nrow = len(pd.read_csv("related_methods/07_observational_scaling/results/external_scores.csv"))
series.insert(0, (f"Ruan et al. non-agentic baseline ({nrow}×{len(pv)})", range(1, len(pv) + 1), pv.var_share.cumsum().values, None, None))
# matplotlib default colour cycle, one colour per matrix in its pre-sorting order (pooled C0, generalist default C1,
# generalist highest C2, specialist default C3, specialist highest C4); baseline gray
ORDER = ["HAL data, pooled", "HAL data, generalist, default", "HAL data, generalist, highest", "HAL data, specialist, default",
         "HAL data, specialist, highest"]
COLOR = {s[0]: next((f"C{i}" for i, k in enumerate(ORDER) if s[0].startswith(k)), "#b0b0b0") for s in series}
# GLMER panel reuses the splits panel's colours: GLMER (HAL dataset) orange (C1), GLMER (expanded dataset) green (C2)
for s in series:
    if s[0].startswith("GLMER (HAL dataset)"): COLOR[s[0]] = "C1"
    if s[0].startswith("GLMER (expanded dataset)"): COLOR[s[0]] = "C2"
# splits panel (right), in bar order: matplotlib default-cycle purple (C4), seaborn husl teal, light pink (#f49ad6,
# a slightly darker seaborn colorblind #fbafe4), matplotlib default-cycle red (C3) (seaborn hex from seaborn 0.13.2; seaborn not needed here)
CB = ["C4", "#36ada4", "#f49ad6", "C3"]
for i, s in enumerate(series[2:6]):  # bar order: PC1 lowest to highest
    COLOR[s[0]] = CB[i]

rows = []
for lab, pcs, cum, lo, hi in series:
    for i, (p, c) in enumerate(zip(pcs, cum)):
        if p <= K:
            rows.append(dict(series=lab, pcs=f"PC1–{p}" if p > 1 else "PC1", cum_pct=round(100 * c, 1),
                             lo_pct=None if lo is None else round(100 * lo[i], 1), hi_pct=None if hi is None else round(100 * hi[i], 1)))
tab = pd.DataFrame(rows)
tab.to_csv("results/ruan_pca/pc_cumulative_combined.csv", index=False)

def draw(ax, sub, title, colors, dims=True, title_fs=15, legend_fs=12):
    n = len(sub); gw = 0.84; w = gw / n
    for j, (lab, pcs, cum, lo, hi) in enumerate(sub):
        pcs = list(pcs)[:K]; cum = 100 * pd.Series(cum[:K])
        x = [p - gw / 2 + w * (j + 0.5) for p in pcs]
        err = None if lo is None else [cum - 100 * pd.Series(lo[:K]), 100 * pd.Series(hi[:K]) - cum]
        ax.bar(x, cum, w, label=lab if dims else re.sub(r" \(\d+×\d+\)$", "", lab).replace("highest effort", "high effort"), yerr=err, color=colors[lab], alpha=0.9, zorder=2)
    ax.set_xticks(range(1, K + 1)); ax.set_xticklabels(["PC1"] + [f"PC1–{k}" for k in range(2, K + 1)])
    ax.tick_params(labelsize=12)
    ax.set_ylim(60, 101)
    ax.set_title(title, fontsize=title_fs)
    ax.grid(axis="y", zorder=0)
    h, l = ax.get_legend_handles_labels()
    idx = list(range(0, len(h), 2)) + list(range(1, len(h), 2))  # matplotlib fills legend columns first: reorder so entries read row-wise
    ax.legend([h[i] for i in idx], [l[i] for i in idx], loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=legend_fs,
              **({} if legend_fs <= 12 else dict(columnspacing=1.0, handlelength=1.5, handletextpad=0.5)))


# series: 0 baseline, 1 HAL data pooled, 2-5 harness x effort splits, 6-7 GLMER predict() matrices; colours shared across panels
# pc_cumulative.png: legend entries with matrix dimensions; pc_cumulative_nodims.png: same figure without them
# nodims copy: shared y-axis (tick labels on the left panel only), narrow gap, larger main title, a)/b) panel labels,
# larger legend text, "high effort" for "highest effort"
for fname, dims, wspace, ylab_fs, title_fs, sup_fs, sup_y, shared_labels, tags, width, legend_fs in [
        ("pc_cumulative.png", True, 0.38, 15, 15, 17, None, False, ("", ""), 20, 12),
        ("pc_cumulative_nodims.png", False, 0.03, 18, 17, 21, 1.01, True, ("a) ", "b) "), 19, 13)]:
    fig, axes = plt.subplots(1, 2, figsize=(width, 6), sharey=True, gridspec_kw=dict(wspace=wspace))
    draw(axes[0], series[:2] + series[6:], tags[0] + "GLMER simulated", COLOR, dims, title_fs, legend_fs)
    draw(axes[1], series[2:6], tags[1] + "HAL data: harness and effort splits", COLOR, dims, title_fs, legend_fs)
    axes[0].set_ylabel("Cumulative variance explained (%)", fontsize=ylab_fs)
    axes[1].tick_params(labelleft=not shared_labels)
    fig.suptitle("Variance shares of agent benchmark principal components", fontsize=sup_fs, **({} if sup_y is None else dict(y=sup_y)))
    fig.savefig(f"results/ruan_pca/figures/{fname}", bbox_inches="tight")
    plt.close(fig)
print(tab.pivot(index="series", columns="pcs", values="cum_pct").to_string())
