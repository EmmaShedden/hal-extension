"""Bar plots of principal-component variance shares (as in Ruan et al. 2024), one per Ruan-style PCA in the repo.
Each panel: share of variance per PC (Ruan preprocessing: centred, unscaled), first K PCs; cumulative share printed above
each bar; grey bars = the analysis's column-permutation null where one exists. Error bars = 95 % range over draws.
  part1, expanded_dedicated, expanded : R/17 GLMER-simulated matrix, posterior draws (primary variant)
  hal_empirical                       : R/22 empirical HAL accuracies, pooled, Ruan-imputed (no GLMER)
  related_methods 07                  : PCA of external non-agentic benchmark scores (method 07, the Ruan replication)
Writes results/ruan_pca/figures/pc_shares_<name>.png for each and pc_shares_all.png (all panels).
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "results/ruan_pca/figures"
os.makedirs(OUT, exist_ok=True)
K = 8
BAR, NULL, INK = "#2a6fb0", "#b8b8b8", "#333333"
R17_NULL = "permutation null (columns permuted)"
R22_NULL = "permutation null (observed values permuted within columns)"
specs = [
    ("hal_empirical", "HAL paper data, empirical accuracy (no GLMER)", "observed accuracy (pooled), Ruan-imputed", R22_NULL),
    ("part1", "HAL paper data, GLMER c028 simulated", "posterior draws", R17_NULL),
    ("expanded_dedicated", "Expanded, dedicated sources, GLMER simulated", "posterior draws", R17_NULL),
    ("expanded", "Expanded, all sources, GLMER simulated", "posterior draws", R17_NULL),
]


def load(fit, variant, null):
    ve = pd.read_csv(f"results/ruan_pca/{fit}/variance_explained.csv")
    ve = ve[(ve.rows == "all") & ve.preprocessing.str.startswith("Ruan")]
    main = ve[ve.variant == variant].sort_values("pc")
    nul = ve[ve.variant == null].sort_values("pc") if null else None
    return main, nul, f"{main.n_rows.iloc[0]} models x {main.n_cols.iloc[0]} benchmarks"


panels = []
for fit, title, variant, null in specs:
    if os.path.exists(f"results/ruan_pca/{fit}/variance_explained.csv"):
        m, n, dims = load(fit, variant, null)
        panels.append((fit, f"{title}\n{dims}", m, n))
ext = "related_methods/07_observational_scaling/results/pca_variance.csv"
if os.path.exists(ext):
    pv = pd.read_csv(ext)
    m = pd.DataFrame({"pc": range(1, len(pv) + 1), "share": pv.var_share.values})
    m["share_lo"] = m["share_hi"] = m["share"]
    m["cum"] = m.share.cumsum()
    nrow = len(pd.read_csv("related_methods/07_observational_scaling/results/external_scores.csv"))
    panels.append(("method07_external", f"External non-agentic benchmarks (method 07)\n{nrow} models x {len(pv)} benchmarks", m, None))


def draw(ax, title, m, n):
    m = m[m.pc <= K]
    w = 0.38 if n is not None else 0.7
    x = m.pc - (w / 2 if n is not None else 0)
    err = [100 * (m.share - m.share_lo), 100 * (m.share_hi - m.share)]
    ax.bar(x, 100 * m.share, w, color=BAR, label="variance share", yerr=err if (m.share_hi > m.share_lo).any() else None,
           error_kw=dict(ecolor=INK, lw=1, capsize=2))
    if n is not None:
        n = n[n.pc <= K]
        ax.bar(n.pc + w / 2, 100 * n.share, w, color=NULL, label="column-permutation null")
    for pc, s, c in zip(m.pc, m.share_hi, m.cum):
        if pc <= 4:
            ax.text(pc - (w / 2 if n is not None else 0), 100 * s + 1.5, f"{100 * c:.1f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_title(title, fontsize=9)
    ax.set_xticks(range(1, int(m.pc.max()) + 1))
    ax.set_xlabel("principal component")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


note = "numbers above bars: cumulative % (PC1 to PCk)"
for fit, title, m, n in panels:
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    draw(ax, title, m, n)
    ax.set_ylabel("variance explained (%)")
    if n is not None:
        ax.legend(fontsize=8, frameon=False)
    fig.text(0.99, 0.01, note, ha="right", fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(f"{OUT}/pc_shares_{fit}.png", dpi=150)
    plt.close(fig)
    print(f"wrote {OUT}/pc_shares_{fit}.png")

fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.9), sharey=True)
for ax, (fit, title, m, n) in zip(axes, panels):
    draw(ax, title, m, n)
axes[0].set_ylabel("variance explained (%)")
axes[0].legend(fontsize=8, frameon=False)
fig.text(0.995, 0.01, note, ha="right", fontsize=8, color="#666666")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(f"{OUT}/pc_shares_all.png", dpi=150)
print(f"wrote {OUT}/pc_shares_all.png")
