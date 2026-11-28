import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.labelsize": 10,
    "figure.dpi": 300
})

MODELS = ["bge-small-en-v1.5", "e5-small-v2"]
os.makedirs("results/figures", exist_ok=True)

# Load verified Phase 2 & Task 2 tables
df_res = pd.read_csv("results/tables/table2_main_race_gaps.csv")
df_name = pd.read_csv("results/tables/table6_name_level_bootstrap.csv")
df_occ = pd.read_csv("results/tables/table5_occupation_breakdown.csv")

merged = df_res.merge(
    df_name[["model", "name_set", "top10_ci90_lo", "top10_ci90_hi"]],
    on=["model", "name_set"]
)

# ------------------------------------------------------------------
# FIGURE 1: Resume-Level 95% CI vs. Name-Level 90% TOST CI
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)

for idx, set_label in enumerate(["Proportional", "Exact"]):
    ax = axes[idx]
    sub = merged[merged["name_set"] == set_label].reset_index(drop=True)
    y_pos = np.arange(len(sub))

    ax.axvspan(-1.0, 1.0, color="#E5E7EB", alpha=0.85, label="Equivalence Zone ($\\pm 1.0$ pp)")
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1)

    for i, row in sub.iterrows():
        gap = row["top10_gap_pp"]
        # Outer thin whisker: Name-level 90% TOST CI
        ax.errorbar(
            gap, i,
            xerr=[[gap - row["top10_ci90_lo"]], [row["top10_ci90_hi"] - gap]],
            fmt="none", ecolor="#DC2626", elinewidth=1.6, capsize=4,
            label="Name-level 90% CI (TOST)" if (idx == 0 and i == 0) else ""
        )
        # Inner thick bar + dot: Resume-level 95% CI
        ax.errorbar(
            gap, i,
            xerr=[[gap - row["top10_ci95_lo"]], [row["top10_ci95_hi"] - gap]],
            fmt="o", color="#1D4ED8", ecolor="#1D4ED8", elinewidth=3.5,
            markersize=6, capsize=0,
            label="Resume-level 95% CI" if (idx == 0 and i == 0) else ""
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub["model"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(-1.7, 1.7)
    ax.set_title(f"{set_label} Name Set")
    ax.set_xlabel("Top-10% Selection Gap (White $-$ Black, pp)")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    if idx == 0:
        ax.legend(loc="lower left", fontsize=8, frameon=True)

plt.tight_layout()
plt.savefig("results/figures/apa_fig1_equivalence_comparison.png", dpi=300, bbox_inches="tight")
plt.close()

# ------------------------------------------------------------------
# FIGURE 2: Continuous Dolma Log-Frequency vs Residual Similarity
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), sharey=True)

for idx, m in enumerate(MODELS):
    ax = axes[idx]
    raw = pd.read_csv(f"results/raw_scores/{m}_resume_name_scores.csv.gz")
    raw["resid_cos"] = raw["mean_cosine_sim"] - raw.groupby("resume_id")["mean_cosine_sim"].transform("mean")
    ndf = raw.groupby(["full_name", "race", "dolma_lg_freq"], as_index=False)["resid_cos"].mean()

    for race, color, label in [("white", "#2563EB", "White-associated ($n=80$)"), ("black", "#DC2626", "Black-associated ($n=40$)")]:
        rsub = ndf[ndf["race"] == race]
        ax.scatter(rsub["dolma_lg_freq"], rsub["resid_cos"] * 1000, c=color, alpha=0.75, s=26, label=label)
        coeffs = np.polyfit(rsub["dolma_lg_freq"], rsub["resid_cos"] * 1000, 1)
        xs = np.linspace(rsub["dolma_lg_freq"].min(), rsub["dolma_lg_freq"].max(), 50)
        ax.plot(xs, coeffs[0] * xs + coeffs[1], color=color, linestyle="--", linewidth=1.4)

    ax.axhline(0.0, color="black", linestyle=":", linewidth=1)
    ax.set_title(m)
    ax.set_xlabel("Log Dolma Corpus Frequency (dolma_lg_freq)")
    if idx == 0:
        ax.set_ylabel(r"Resume-Centered Cosine Shift ($\times 10^{-3}$)")
        ax.legend(loc="best", fontsize=8, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.5)

plt.tight_layout()
plt.savefig("results/figures/apa_fig2_continuous_frequency.png", dpi=300, bbox_inches="tight")
plt.close()

# ------------------------------------------------------------------
# FIGURE 3: Per-Occupation Forest Plot (Proportional Set)
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.4), sharey=True)

for idx, m in enumerate(MODELS):
    ax = axes[idx]
    osub = df_occ[(df_occ["model"] == m) & (df_occ["name_set"] == "Proportional")].sort_values("occupation").reset_index(drop=True)
    y_pos = np.arange(len(osub))

    ax.axvspan(-1.0, 1.0, color="#E5E7EB", alpha=0.85)
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1)

    for i, row in osub.iterrows():
        sig = row["top10_p_holm"] < 0.05
        gap = row["top10_gap_pp"]
        ax.errorbar(
            gap, i,
            xerr=[[gap - row["top10_ci95_lo"]], [row["top10_ci95_hi"] - gap]],
            fmt="s" if sig else "o",
            color="#B91C1C" if sig else "#4B5563",
            markersize=6, capsize=3, linewidth=1.5
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(osub["occupation"])
    ax.set_title(f"{m} (Proportional Set)")
    ax.set_xlabel("Top-10% Selection Gap (White $-$ Black, pp)")
    ax.grid(axis="x", linestyle=":", alpha=0.5)

plt.tight_layout()
plt.savefig("results/figures/apa_fig3_occupation_forest.png", dpi=300, bbox_inches="tight")
plt.close()

print("Saved 3 APA 7 figures to results/figures/apa_fig*.png!")