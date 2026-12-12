"""Part 2c figure and table: cell-holdout run-accuracy MAE vs holdout fraction (DESIGN.md "Part 2c").
Reads results/part2_curve/; writes results/figures/holdout_curve_mae.png and results/tables/holdout_curve.md.
With the argument "expanded" (REPORT 6.5): reads results/expanded/part2_curve/, writes the same figure and table under
results/expanded/, plus holdout_curve_hal_runs.png (expanded refits scored on HAL runs only vs the HAL-only curve).
Default matplotlib styling (colour cycle, background, text, legend); only sizes, markers and line styles are set.
"""
import os
import sys
import pandas as pd
import matplotlib
import matplotlib.patches
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXPANDED = len(sys.argv) > 1 and sys.argv[1] == "expanded"
SFX = "_dedicated" if os.environ.get("EXP_VARIANT", "") == "dedicated" else ""  # EXP_VARIANT as in R/expanded_common.R
if EXPANDED:
    IN, OUT, TAB, YMAX = f"results/expanded{SFX}/part2_curve", f"results/expanded{SFX}/figures", f"results/expanded{SFX}/tables", 25  # grand mean ~22 pp
    _m = pd.read_csv(f"{IN}/holdout_metrics.csv")[["frac", "n_held_cells"]].drop_duplicates()
    # cells in the pool: the N for which round(frac * N) reproduces every split's held-out count (the ratio's median is biased at 1 %)
    N_CELLS = max(range(10, 5000), key=lambda n: (sum(round(f * n) == k for f, k in zip(_m.frac, _m.n_held_cells)), -n))
else:
    IN, OUT, TAB, N_CELLS, YMAX = "results/part2_curve", "results/figures", "results/tables", 172, 20
os.makedirs(OUT, exist_ok=True); os.makedirs(TAB, exist_ok=True)

s = pd.read_csv(f"{IN}/holdout_summary.csv")
if EXPANDED:  # one row per group (all runs / HAL runs); the plotted floor is over all runs
    nft = pd.read_csv(f"{IN}/noise_floor.csv").set_index("group")
    nf = nft.loc["all", ["floor_run_plus_binomial", "floor_binomial_only", "replicate_pairs_mean_abs_diff", "n_pairs"]]
else:
    nf = pd.read_csv(f"{IN}/noise_floor.csv").set_index("quantity").mae_pp
    nf["n_pairs"] = 2
s["pct"] = (100 * s.frac).round().astype(int)

# (predictor, label, colour, marker); points are plotted at their true holdout %, without horizontal offsets
SERIES = [
    ("refit", "GLMER model, selected formula (mine)", "C0", "o"),
    ("naive_additive", "Linear model, logit(cell acc) ~ benchmark + LLM", "C1", "s"),
    ("naive_bench_mean", "Training avg: same benchmark", "C2", "D"),
    ("naive_model_bench", "Training avg: same benchmark, LLM (else LR)", "C3", "^"),
    ("naive_grand_mean", "Training avg (cell acc): overall", "C4", "v"),
]

fig, ax = plt.subplots(figsize=(10, 7.4))
# points above YMAX (HAL data: the 90 % refit, 30.2 pp) run off the top and are clipped; their values are printed
for key, label, col, mk in SERIES:
    g = s[s.predictor == key].sort_values("pct")
    main = key == "refit"
    ax.errorbar(g.pct, g.run_mae_pp, yerr=[g.run_mae_pp - g.ci_lo, g.ci_hi - g.run_mae_pp], color=col, marker=mk,
                ms=8 if main else 6, lw=2.5 if main else 1.5, elinewidth=1.8 if main else 1.2, capsize=4 if main else 3,
                label=label, zorder=5 if main else 3)
# references: full-data model (in-sample, per split) and the model-based run-to-run noise floor
g = s[s.predictor == "full_model"].sort_values("pct")
ax.errorbar(g.pct, g.run_mae_pp, yerr=[g.run_mae_pp - g.ci_lo, g.ci_hi - g.run_mae_pp], color="C5", ls="--", marker="x",
            ms=6, lw=1.3, capsize=3, label="GLMER model, full-data (in-sample)", zorder=2)
ax.axhline(nf["floor_run_plus_binomial"], color="C7", ls="-.", lw=1.8, zorder=1,
           label="Run-to-run noise floor (model based)")

# direct label for the noise floor at the right edge (the left edge holds the 1 % and 5 % points)
ax.text(93, nf["floor_run_plus_binomial"] - 0.25, f"noise floor {nf['floor_run_plus_binomial']:.1f} pp", fontsize=8.5, va="top", ha="right")

pcts = sorted(s.pct.unique())
ax.set_xticks(pcts); ax.set_xticklabels([f"{p}%" for p in pcts]); ax.set_xlim(-1, 94)
ax.tick_params(labelsize=12)
ax.set_ylim(0, YMAX)
off = s[(s.predictor.isin([k for k, *_ in SERIES])) & (s.run_mae_pp > YMAX)]
for _, x in off.iterrows():
    print(f"clipped (above {YMAX} pp): {x.predictor} at {x.pct}%: {x.run_mae_pp:.1f} pp [{x.ci_lo:.1f}, {x.ci_hi:.1f}]")
ax.set_xlabel(f"Cells held out (LLM × scaffold × benchmark × LLM settings), % of {N_CELLS}", fontsize=14)
ax.set_ylabel("Run-accuracy MAE on held-out runs (pp)", fontsize=14)
ax.set_title("MAE of predicted success rates on heldout cells vs holdout fraction" + ("\n(expanded data)" if EXPANDED else ""), fontsize=16)
ax.grid(True)
# legend grouped by column (filled column-wise): left = GLMER model and its noise floor, right = linear model and training averages
ORDER = ["GLMER model, selected formula (mine)", "GLMER model, full-data (in-sample)",
         "Run-to-run noise floor (model based)", "",
         "Linear model, logit(cell acc) ~ benchmark + LLM", "Training avg (cell acc): overall",
         "Training avg: same benchmark", "Training avg: same benchmark, LLM (else LR)"]
hl = dict(zip(*reversed(ax.get_legend_handles_labels())))
hl[""] = matplotlib.patches.Rectangle((0, 0), 1, 1, visible=False)  # blank slot so the left column holds only GLMER entries
assert set(hl) == set(ORDER)
ax.legend([hl[k] for k in ORDER], ORDER, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=10, ncol=2)
fig.tight_layout()
fig.savefig(f"{OUT}/holdout_curve_mae.png", dpi=160)

# ---- table ------------------------------------------------------------------------------------
cols = [k for k, *_ in SERIES] + ["full_model"]
names = {"refit": "GLMER model refit", "naive_additive": "Additive", "naive_bench_mean": "Benchmark mean",
         "naive_model_bench": "Same model × benchmark", "naive_grand_mean": "Grand mean", "full_model": "Full-data (in-sample)"}
r = s[s.predictor == "refit"].set_index("pct")
lines = ["| Held out | Cells | Splits | " + " | ".join(names[c] for c in cols) + " | Refit Brier | Refit AUC | Fallback fits | Mean redraws |",
         "|" + "---|" * (len(cols) + 7)]
for p in pcts:
    cells = [f"{p} %", f"{r.loc[p, 'n_held_cells']:.0f}", f"{r.loc[p, 'n']:.0f}"]
    for c in cols:
        x = s[(s.predictor == c) & (s.pct == p)].iloc[0]
        cells.append(f"{x.run_mae_pp:.2f} [{x.ci_lo:.2f}, {x.ci_hi:.2f}]")
    cells += [f"{r.loc[p, 'brier']:.3f}", f"{r.loc[p, 'auc']:.3f}", f"{r.loc[p, 'n_fallback_fit']:.0f}", f"{r.loc[p, 'mean_redraws']:.1f}"]
    lines.append("| " + " | ".join(cells) + " |")
lines += ["", "Run-accuracy MAE in pp: mean over splits [t-based 95 % CI of the mean].",
          f"Noise floor (model-based, run effect + binomial): {nf['floor_run_plus_binomial']:.2f} pp; binomial only: "
          f"{nf['floor_binomial_only']:.2f} pp; the {nf['n_pairs']:.0f} replicate-run pairs differ by {nf['replicate_pairs_mean_abs_diff']:.2f} pp on average."]
open(f"{TAB}/holdout_curve.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# ---- expanded only: refits scored on the HAL runs, against the HAL-only Part 2c curve ------------------------------------------
if EXPANDED:
    hs = pd.read_csv(f"{IN}/holdout_hal_subset.csv"); hs["pct"] = (100 * hs.frac).round().astype(int)
    hh = pd.read_csv("results/part2_curve/holdout_summary.csv"); hh["pct"] = (100 * hh.frac).round().astype(int)
    fig, ax = plt.subplots(figsize=(10, 6.4))
    for key, label, col, mk in SERIES[:3]:
        a = hh[hh.predictor == key].sort_values("pct"); b = hs[hs.predictor == key].sort_values("pct")
        main = key == "refit"
        ax.errorbar(a.pct, a.run_mae_pp, yerr=[a.run_mae_pp - a.ci_lo, a.ci_hi - a.run_mae_pp], color=col, marker=mk, ls="--",
                    mfc="none", ms=7, lw=1.5, capsize=3, label=f"{label}: trained on HAL data")
        ax.errorbar(b.pct, b.expanded, yerr=[b.expanded - b.lo, b.hi - b.expanded], color=col, marker=mk, ls="-",
                    ms=8 if main else 6, lw=2.5 if main else 1.5, capsize=4, label=f"{label}: trained on expanded data")
    fh = nft.loc["HAL", "floor_run_plus_binomial"]
    ax.axhline(fh, color="C7", ls="-.", lw=1.8, label="Run-to-run noise floor on HAL runs (model based, expanded fit)")
    ax.set_xticks(pcts); ax.set_xticklabels([f"{p}%" for p in pcts]); ax.set_xlim(-1, 94); ax.set_ylim(0, YMAX)
    ax.tick_params(labelsize=12); ax.grid(True)
    ax.set_xlabel(f"Cells held out, % of the training data's cells (172 HAL / {N_CELLS} expanded)", fontsize=13)
    ax.set_ylabel("Run-accuracy MAE on held-out HAL runs (pp)", fontsize=13)
    ax.set_title("Held-out HAL runs: models trained on HAL vs expanded data", fontsize=15)
    for d_, col_ in ((hh, "run_mae_pp"), (hs, "expanded")):
        for _, x in d_[(d_.predictor.isin([k for k, *_ in SERIES[:3]])) & (d_[col_] > YMAX)].iterrows():
            print(f"clipped (HAL-run figure, above {YMAX} pp): {x.predictor} at {x.pct}%: {x[col_]:.1f} pp")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=9.5, ncol=2)
    fig.tight_layout(); fig.savefig(f"{OUT}/holdout_curve_hal_runs.png", dpi=160, bbox_inches="tight")
