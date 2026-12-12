"""Part 1 figure: benchmark difficulties of the selected model on one axis.
With --expanded, the same figure for the expanded-data model (section 6 of REPORT.md): reads results/expanded/part1/,
benchmark domains from data/expanded/analysis_runs.csv, writes results/expanded/figures/benchmark_difficulty.png;
benchmarks not in the original 8 are drawn with open markers.
Reads results/part1/benchmark_effects_centered.csv and the benchmark domains in data/processed/runs.csv (emmeans "eff" contrasts from R/03_report_selected.R) and checks its
estimates against results/part1/fixed_effects.csv; writes results/figures/benchmark_difficulty.png.
Difficulty = -(benchmark effect), logit scale, centered at the mean over the 8 benchmarks instead of the reference
level (GAIA, coefficient 0). Error bars are 95 % CIs from the model's vcov. The effects are at release_years_z = 0,
where the domain slopes vanish.
Default matplotlib styling (color cycle, background, text); only sizes, markers, label positions and the domain colors are set.
"""
import os
import sys
import pandas as pd
import matplotlib
import matplotlib.lines
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP = "--expanded" in sys.argv[1:]
SFX = "_dedicated" if os.environ.get("EXP_VARIANT", "") == "dedicated" else ""  # EXP_VARIANT as in R/expanded_common.R
if EXP:
    IN, OUT, RUNS = f"results/expanded{SFX}/part1", f"results/expanded{SFX}/figures", f"data/expanded{SFX}/analysis_runs.csv"
else:
    IN, OUT, RUNS = "results/part1", "results/figures", "data/processed/runs.csv"
os.makedirs(OUT, exist_ok=True)

ef = pd.read_csv(f"{IN}/benchmark_effects_centered.csv").set_index("benchmark")
diff = (-ef.estimate).sort_values()
lo, hi = -ef["asymp.UCL"][diff.index], -ef["asymp.LCL"][diff.index]
# the centered estimates must equal the fixed-effect coefficients minus their mean (GAIA = 0)
fe = pd.read_csv(f"{IN}/fixed_effects.csv")
b = fe[fe.term.str.startswith("benchmark")].set_index("term").est
b.index = b.index.str.removeprefix("benchmark")
b["GAIA"] = 0.0
assert len(b) == (16 if EXP else 8) and ((-(b - b.mean()))[diff.index] - diff).abs().max() < 1e-6
print(pd.DataFrame({"difficulty": diff, "lo": lo, "hi": hi}).round(3).to_string())

# domain of each benchmark (as used by the model's domain slopes), colored with the default cycle in alphabetical order
runs = pd.read_csv(RUNS)
if EXP:
    runs = runs[runs.in_fit]
dom = runs.drop_duplicates("benchmark").set_index("benchmark").domain[diff.index]
ORIG = set(pd.read_csv("results/part1/benchmark_effects_centered.csv").benchmark)  # the 8 Part 1 benchmarks
COL = {d: f"C{i}" for i, d in enumerate(sorted(dom.unique()))}
LABEL = {"coding": "Coding", "customer_service": "Customer Service", "science": "Scientific Research", "web": "Web Navigation"}

fig, ax = plt.subplots(figsize=(10, 3.6 if not EXP else 6.2))
ax.axvline(0, color="C7", ls="--", lw=1.2, zorder=1)
# one row per benchmark, easiest (leftmost) at the top, descending rightward; the value sits right of each error bar
ys = range(len(diff), 0, -1)
for y, (name, x) in zip(ys, diff.items()):
    ax.errorbar([x], [y], xerr=[[x - lo[name]], [hi[name] - x]], fmt="o", color=COL[dom[name]], ms=8, elinewidth=1.8,
                capsize=4, zorder=3, mfc=COL[dom[name]] if name in ORIG else "white")
    ax.annotate(f"{x:+.2f}".replace("-", "\u2212"), (hi[name], y), xytext=(8, 0), textcoords="offset points",
                ha="left", va="center", fontsize=10, zorder=4)
handles = [matplotlib.lines.Line2D([], [], color=c, marker="o", ms=8, lw=1.8, label=LABEL[d]) for d, c in COL.items()]
if EXP:
    handles += [matplotlib.lines.Line2D([], [], color="C7", marker="o", ms=8, lw=0, label="In original 8"),
                matplotlib.lines.Line2D([], [], color="C7", marker="o", ms=8, lw=0, mfc="white", label="New in expanded")]
ax.legend(handles=handles, title="Domain", loc="upper right", fontsize=10)
ax.set_yticks(list(ys)); ax.set_yticklabels(diff.index)
ax.set_ylim(0.5, len(diff) + 0.5)
pad = 0.4
ax.set_xlim(lo.min() - pad, hi.max() + 2 * pad)  # room for SciCode's value
ax.tick_params(labelsize=12)
ax.set_xlabel("Benchmark difficulty (logit; −coefficient, centered at the mean)  →  harder", fontsize=14)
ax.set_title("Estimated benchmark difficulty" + (" (expanded dataset)" if EXP else ""), fontsize=16)
ax.grid(True, axis="x")
fig.tight_layout()
fig.savefig(f"{OUT}/benchmark_difficulty.png", dpi=160)
