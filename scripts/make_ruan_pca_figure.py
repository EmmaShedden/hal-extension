"""Section 6.3 figure: cumulative variance explained by the top PCs of the model x benchmark accuracy matrix
(Ruan et al. preprocessing: centred, unscaled), for the GLMER-simulated noiseless matrix (plug-in and posterior draws),
its noisy counterpart (one simulated run per cell) and the column-permutation null; one panel per fit (Part 1; expanded, dedicated sources only; expanded, all sources; whichever exist).
Ruan et al.'s reported values for pretrained base LMs x 8 non-agentic benchmarks (PC1 ~80 %, PC1-3 ~97 %) are drawn as reference.
Reads results/ruan_pca/{part1,expanded_dedicated,expanded}/variance_explained.csv (R/17_ruan_pca_simulated.R); writes results/ruan_pca/figures/top_pcs.png.
Default matplotlib styling.
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "results/ruan_pca/figures"
os.makedirs(OUT, exist_ok=True)
VARIANTS = ["plug-in", "posterior draws", "noisy (one simulated run per cell)", "permutation null (columns permuted)"]
LABELS = ["GLMER plug-in (conditional means)", "GLMER posterior draws (noiseless)", "one simulated run per cell (noisy)",
          "columns permuted (null)"]
K = 5
FITS = [(f, t) for f, t in [("expanded", "Expanded, all sources"), ("expanded_dedicated", "Expanded, dedicated sources"),
                            ("part1", "HAL paper data, c028")] if os.path.exists(f"results/ruan_pca/{f}/variance_explained.csv")]
fig, axes = plt.subplots(1, len(FITS), figsize=(5 * len(FITS), 4.2), sharey=True)
for ax, (fit, title) in zip(axes, FITS):
    ve = pd.read_csv(f"results/ruan_pca/{fit}/variance_explained.csv")
    ve = ve[(ve.rows == "all") & ve.preprocessing.str.startswith("Ruan") & (ve.pc <= K)]
    for v, lab in zip(VARIANTS, LABELS):
        s = ve[ve.variant == v].sort_values("pc")
        line, = ax.plot(s.pc, 100 * s.cum, marker="o", label=lab)
        if s.n_mats.iloc[0] > 1:
            ax.fill_between(s.pc, 100 * s.cum_lo, 100 * s.cum_hi, color=line.get_color(), alpha=0.2, lw=0)
    ax.plot([1, 3], [80, 97], "k*", ms=11, ls="none", label="Ruan et al.: base LMs x 8 LM benchmarks")
    n_rows, n_cols = ve.n_rows.iloc[0], ve.n_cols.iloc[0]
    ax.set_title(f"{title}:\n{n_rows} models x {n_cols} benchmarks", fontsize=10)
    ax.set_xlabel("number of principal components")
    ax.set_xticks(range(1, K + 1))
    ax.grid(alpha=0.3)
axes[0].set_ylabel("cumulative variance explained (%)")
axes[0].set_ylim(0, 101)
axes[-1].legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/top_pcs.png", dpi=150)
print(f"wrote {OUT}/top_pcs.png")
