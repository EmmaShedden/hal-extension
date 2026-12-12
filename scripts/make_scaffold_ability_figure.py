"""Expanded dataset (section 6 of REPORT.md): scaffold abilities of the selected model (c023) on one axis.
Reads results/expanded/part1/blup_scaffold.csv (ranef(m, condVar = TRUE) from R/14_expanded_report.R) and the scaffold
domains and generalist flags in data/expanded/analysis_runs.csv; writes results/expanded/figures/scaffold_ability.png.
Ability = the (1|scaffold) BLUP, logit scale, relative to the average scaffold and conditional on the fixed effects
(benchmark, release date, provider, ...) and the other random effects. Error bars are BLUP +/- 1.96 conditional SD
(95 % prediction intervals, conditional on the estimated variance components). Specialist scaffolds are colored by the
domain of their benchmark(s) (each is single-domain), generalists share one neutral color; scaffolds not in the original
HAL data are drawn with open markers.
With --by-domain: one panel per domain (2 x 2, shared x axis), each scaffold in every domain it has runs in, so the
multi-domain generalists (HAL Generalist, Claude Code, Codex CLI) appear in several panels with the same BLUP;
writes scaffold_ability_by_domain.png.
The original-data model is not plotted: its scaffold SD is ~0 (every BLUP < 1e-8).
Same conventions as scripts/make_benchmark_difficulty_figure.py: default matplotlib styling (color cycle, background,
text); only sizes, markers, label positions and the domain colors are set.
"""
import os
import sys
import pandas as pd
import matplotlib
import matplotlib.lines
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BYDOM = "--by-domain" in sys.argv[1:]
SFX = "_dedicated" if os.environ.get("EXP_VARIANT", "") == "dedicated" else ""  # EXP_VARIANT as in R/expanded_common.R
IN, OUT, RUNS = f"results/expanded{SFX}/part1", f"results/expanded{SFX}/figures", f"data/expanded{SFX}/analysis_runs.csv"
os.makedirs(OUT, exist_ok=True)

bl = pd.read_csv(f"{IN}/blup_scaffold.csv").set_index("level")
ab = bl.blup.sort_values(ascending=False)
lo, hi = (ab - 1.96 * bl.se[ab.index]), (ab + 1.96 * bl.se[ab.index])

runs = pd.read_csv(RUNS)
runs = runs[runs.in_fit]
g = runs.groupby("scaffold").agg(generalist=("generalist", "max"), ndom=("domain", "nunique"), domain=("domain", "first"))
assert set(g.index) == set(ab.index) and (g.ndom[~g.generalist] == 1).all()
orig = {s.lower() for s in pd.read_csv("data/processed/runs.csv").scaffold}  # Scicode/SciCode spelling differs
print(pd.DataFrame({"ability": ab, "lo": lo, "hi": hi, "generalist": g.generalist[ab.index],
                    "domain": g.domain[ab.index]}).round(3).to_string())

# domain colors exactly as in the benchmark figure (default cycle, alphabetical over the 4 domains); generalists gray
COL = {d: f"C{i}" for i, d in enumerate(sorted(runs.domain.unique()))}
GEN = "C7"
LABEL = {"coding": "Coding", "customer_service": "Customer Service", "science": "Scientific Research", "web": "Web Navigation"}
col = {s: GEN if g.generalist[s] else COL[g.domain[s]] for s in ab.index}

HANDLES_SHAPE = [matplotlib.lines.Line2D([], [], color=GEN, marker="o", ms=8, lw=1.8, label="Generalist"),
                 matplotlib.lines.Line2D([], [], color="C7", marker="o", ms=8, lw=0, label="In original data"),
                 matplotlib.lines.Line2D([], [], color="C7", marker="o", ms=8, lw=0, mfc="white", label="New in expanded")]
if BYDOM:
    doms = runs.groupby("scaffold").domain.unique()
    members = {d: [s for s in ab.index if d in doms[s]] for d in COL}
    # larger domains on top so each row of panels is about as tall as its contents
    layout = [["coding", "web"], ["science", "customer_service"]]
    nrow = [max(len(members[d]) for d in r) for r in layout]
    fig, axs = plt.subplots(2, 2, figsize=(17, 13), sharex=True, gridspec_kw=dict(height_ratios=nrow))
    pad = 0.4
    for r, row in enumerate(layout):
        for c, dname in enumerate(row):
            ax, m = axs[r, c], members[dname]
            ax.axvline(0, color="C7", ls="--", lw=1.2, zorder=1)
            ys = range(nrow[r], nrow[r] - len(m), -1)  # top-aligned, same row spacing as the taller panel
            for y, name in zip(ys, m):
                x, cc = ab[name], (GEN if g.generalist[name] else COL[dname])
                ax.errorbar([x], [y], xerr=[[x - lo[name]], [hi[name] - x]], fmt="o", color=cc, ms=8, elinewidth=1.8,
                            capsize=4, zorder=3, mfc=cc if name.lower() in orig else "white")
                ax.annotate(f"{x:+.2f}".replace("-", "\u2212"), (hi[name], y), xytext=(8, 0), textcoords="offset points",
                            ha="left", va="center", fontsize=10, zorder=4)
            ax.set_yticks(list(ys)); ax.set_yticklabels(m)
            ax.set_ylim(0.5, nrow[r] + 0.5)
            ax.set_xlim(lo.min() - pad, hi.max() + 2 * pad)
            ax.tick_params(labelsize=12)
            ax.set_title(f"{LABEL[dname]} ({len(m)} scaffolds)", fontsize=14)
            ax.grid(True, axis="x")
    for ax in axs[1]:
        ax.set_xlabel("Scaffold ability (logit; random-intercept BLUP)  →  better", fontsize=13)
        ax.tick_params(labelbottom=True)
    axs[1, 1].legend(handles=HANDLES_SHAPE, loc="lower right", fontsize=11)  # empty lower part of the 3-row panel
    fig.suptitle("Estimated scaffold ability by domain (expanded dataset)", fontsize=16)
    fig.tight_layout()
    fig.savefig(f"{OUT}/scaffold_ability_by_domain.png", dpi=160)
    sys.exit()

fig, ax = plt.subplots(figsize=(12, 9.5))
ax.axvline(0, color="C7", ls="--", lw=1.2, zorder=1)
# one row per scaffold, strongest at the top; the value sits right of each error bar
ys = range(len(ab), 0, -1)
for y, (name, x) in zip(ys, ab.items()):
    ax.errorbar([x], [y], xerr=[[x - lo[name]], [hi[name] - x]], fmt="o", color=col[name], ms=8, elinewidth=1.8,
                capsize=4, zorder=3, mfc=col[name] if name.lower() in orig else "white")
    ax.annotate(f"{x:+.2f}".replace("-", "−"), (hi[name], y), xytext=(8, 0), textcoords="offset points",
                ha="left", va="center", fontsize=10, zorder=4)
handles = [matplotlib.lines.Line2D([], [], color=c, marker="o", ms=8, lw=1.8, label=LABEL[d]) for d, c in COL.items()]
handles += [matplotlib.lines.Line2D([], [], color=GEN, marker="o", ms=8, lw=1.8, label="Generalist (any domain)"),
            matplotlib.lines.Line2D([], [], color="C7", marker="o", ms=8, lw=0, label="In original data"),
            matplotlib.lines.Line2D([], [], color="C7", marker="o", ms=8, lw=0, mfc="white", label="New in expanded")]
ax.legend(handles=handles, title="Domain", loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=10)
ax.set_yticks(list(ys)); ax.set_yticklabels(ab.index)
ax.set_ylim(0.5, len(ab) + 0.5)
pad = 0.4
ax.set_xlim(lo.min() - pad, hi.max() + 2 * pad)
ax.tick_params(labelsize=12)
ax.set_xlabel("Scaffold ability (logit; random-intercept BLUP)  →  better", fontsize=14)
ax.set_title("Estimated scaffold ability (expanded dataset)", fontsize=16)
ax.grid(True, axis="x")
fig.tight_layout()
fig.savefig(f"{OUT}/scaffold_ability.png", dpi=160)
