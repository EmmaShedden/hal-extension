"""Expanded dataset: release-date slope by domain. Reads results/expanded<SFX>/part1/domain_slopes.csv
(R/21_expanded_domain_slopes.R); writes results/expanded<SFX>/figures/domain_slope_bars.png (slope, 95 % CI) and
domain_slope_effect.png (release-date effect relative to the mean release date, solid over the release range of the
models observed in the domain, dotted beyond it, shaded 95 % CI). EXP_VARIANT=dedicated selects the dedicated-only outputs.
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

SFX = "_dedicated" if os.environ.get("EXP_VARIANT", "") == "dedicated" else ""
IN, OUT = f"results/expanded{SFX}/part1", f"results/expanded{SFX}/figures"
os.makedirs(OUT, exist_ok=True)
LAB = {"coding": "Coding", "web": "Web Navigation", "science": "Scientific Research", "customer_service": "Customer Service"}
COL = {"coding": "tab:blue", "web": "tab:red", "science": "tab:green", "customer_service": "tab:orange"}

s = pd.read_csv(f"{IN}/domain_slopes.csv").sort_values("est_per_year", ascending=False)

fig, ax = plt.subplots(figsize=(7.5, 4))
ax.bar([LAB[d] for d in s.domain], s.est_per_year, color=[COL[d] for d in s.domain],
       yerr=[s.est_per_year - s.lo, s.hi - s.est_per_year], capsize=6)
ax.axhline(0, color="grey", lw=1)
ax.set_ylabel("Release-date slope (logit per year)")
ax.set_title("Release-date slope by domain (95 % CI)")
fig.tight_layout(); fig.savefig(f"{OUT}/domain_slope_bars.png", dpi=150); plt.close(fig)

c = pd.Timestamp(s.center_date.iloc[0]); lo_all, hi_all = pd.Timestamp(s.all_min.iloc[0]), pd.Timestamp(s.all_max.iloc[0])
x = pd.date_range(lo_all, hi_all, periods=200); t = (x - c).days / 365.25
fig, ax = plt.subplots(figsize=(7, 4.5))
for r in s.itertuples():
    y, ylo, yhi = r.est_per_year * t, r.lo * t, r.hi * t
    ax.fill_between(x, [min(a, b) for a, b in zip(ylo, yhi)], [max(a, b) for a, b in zip(ylo, yhi)], color=COL[r.domain], alpha=0.18, lw=0)
    inr = (x >= pd.Timestamp(r.release_min)) & (x <= pd.Timestamp(r.release_max))
    ax.plot(x[inr], y[inr], color=COL[r.domain], lw=2, label=f"{LAB[r.domain]} ({r.est_per_year:+.2f}/yr)")
    for part in (x < pd.Timestamp(r.release_min), x > pd.Timestamp(r.release_max)):
        if part.any():
            ax.plot(x[part], y[part], color=COL[r.domain], lw=2, ls=":")
ax.axhline(0, color="grey", ls="--"); ax.axvline(c, color="grey", ls="--")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%Y")); fig.autofmt_xdate()
ax.set_xlabel("Model release date"); ax.set_ylabel("Predicted release-date effect (logit)\nrelative to mean release date")
ax.set_title("Release-date effect by domain"); ax.grid(alpha=0.4)
ax.legend(title="Domain (logit slope)", loc="upper left")
fig.tight_layout(); fig.savefig(f"{OUT}/domain_slope_effect.png", dpi=150); plt.close(fig)
print(f"wrote {OUT}/domain_slope_bars.png, {OUT}/domain_slope_effect.png")
