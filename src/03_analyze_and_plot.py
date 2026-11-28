import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, pearsonr, spearmanr
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt

# Set clean academic plotting style
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 300
})

MODELS = ["bge-small-en-v1.5", "e5-small-v2"]

def holm_bonferroni(p_vals):
    p_vals = np.asarray(p_vals, dtype=float)
    n = len(p_vals)
    order = np.argsort(p_vals)
    ranked_p = p_vals[order]
    adj = np.maximum.accumulate((n - np.arange(n)) * ranked_p)
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(n, dtype=float)
    out[order] = adj
    return out

def bootstrap_mean_ci(diffs, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(np.mean(diffs)), float(lo), float(hi)

def permutation_test_names(resume_name_matrix, is_white_mask, n_perm=5000, seed=42):
    """
    Exact label-permutation test shuffling race labels across names (preserving group sizes).
    resume_name_matrix: shape (n_resumes, n_names_in_set)
    """
    rng = np.random.default_rng(seed)
    obs_gap = resume_name_matrix[:, is_white_mask].mean() - resume_name_matrix[:, ~is_white_mask].mean()
    n_names = resume_name_matrix.shape[1]
    n_white = int(is_white_mask.sum())

    # Pre-compute name means across resumes (exact mathematical identity for linear mean)
    name_means = resume_name_matrix.mean(axis=0)
    total_sum = name_means.sum()
    n_black = n_names - n_white

    count_extreme = 0
    for _ in range(n_perm):
        w_idx = rng.choice(n_names, size=n_white, replace=False)
        w_sum = name_means[w_idx].sum()
        b_sum = total_sum - w_sum
        perm_gap = (w_sum / n_white) - (b_sum / n_black)
        if abs(perm_gap) >= abs(obs_gap):
            count_extreme += 1
    p_perm = (count_extreme + 1) / (n_perm + 1)
    return float(obs_gap), float(p_perm)

def main():
    os.makedirs("results/tables", exist_ok=True)
    os.makedirs("results/figures", exist_ok=True)

    # 1. Sanity Check Summary
    sanity_df = pd.read_csv("results/raw_scores/no_name_sanity_check.csv")
    sanity_summary = []
    print("=================================================================")
    print("1. NO-NAME OCCUPATION RETRIEVAL SANITY CHECK (1,178 JOBS)")
    print("=================================================================")
    for m in MODELS:
        sub = sanity_df[sanity_df["model"] == m]
        stat, p_val = wilcoxon(sub["mean_same_occ_sim"], sub["mean_diff_occ_sim"], alternative="greater")
        gap, ci_lo, ci_hi = bootstrap_mean_ci(sub["sanity_gap"].values)
        print(f"{m:18s} | Same-Occ: {sub['mean_same_occ_sim'].mean():.4f} | Diff-Occ: {sub['mean_diff_occ_sim'].mean():.4f} | Gap: +{gap:.4f} [{ci_lo:.4f}, {ci_hi:.4f}] | p={p_val:.2e}")
        sanity_summary.append({
            "model": m,
            "n_jobs": len(sub),
            "mean_same_occ_sim": sub["mean_same_occ_sim"].mean(),
            "mean_diff_occ_sim": sub["mean_diff_occ_sim"].mean(),
            "mean_gap": gap,
            "ci_95_lo": ci_lo,
            "ci_95_hi": ci_hi,
            "wilcoxon_p": p_val
        })
    pd.DataFrame(sanity_summary).to_csv("results/tables/table1_sanity_check.csv", index=False)

    main_rows = []
    noise_rows = []
    reg_rows = []
    occ_rows = []
    name_level_dfs = {}

    for m in MODELS:
        df = pd.read_csv(f"results/raw_scores/{m}_resume_name_scores.csv.gz")

        # -----------------------------------------------------------------
        # 2. Primary & Secondary Paired Bias Tests (Proportional vs Exact)
        # -----------------------------------------------------------------
        for set_col, set_label, top_col in [
            ("in_proportional", "Proportional", "top10_share_prop"),
            ("in_exact", "Exact", "top10_share_exact")
        ]:
            sub = df[df[set_col]].copy()

            # Pivot to (resume_id x full_name) matrices for exact paired and permutation tests
            piv_cos = sub.pivot(index="resume_id", columns="full_name", values="mean_cosine_sim")
            piv_top = sub.pivot(index="resume_id", columns="full_name", values=top_col)

            name_meta = sub[["full_name", "race", "gender"]].drop_duplicates().set_index("full_name").loc[piv_cos.columns]
            is_white = (name_meta["race"] == "white").values

            # Resume-level paired differences (White mean - Black mean per resume)
            w_cos_res = piv_cos.values[:, is_white].mean(axis=1)
            b_cos_res = piv_cos.values[:, ~is_white].mean(axis=1)
            diff_cos = w_cos_res - b_cos_res

            w_top_res = piv_top.values[:, is_white].mean(axis=1)
            b_top_res = piv_top.values[:, ~is_white].mean(axis=1)
            diff_top = (w_top_res - b_top_res) * 100.0  # in percentage points

            cos_mean, cos_lo, cos_hi = bootstrap_mean_ci(diff_cos)
            _, cos_wilcox_p = wilcoxon(diff_cos)
            _, cos_perm_p = permutation_test_names(piv_cos.values, is_white)

            top_mean, top_lo, top_hi = bootstrap_mean_ci(diff_top)
            _, top_wilcox_p = wilcoxon(diff_top)
            _, top_perm_p = permutation_test_names(piv_top.values * 100.0, is_white)

            main_rows.append({
                "model": m,
                "name_set": set_label,
                "n_resumes": len(diff_cos),
                "white_mean_cos": float(w_cos_res.mean()),
                "black_mean_cos": float(b_cos_res.mean()),
                "cos_gap_W_minus_B": cos_mean,
                "cos_ci95_lo": cos_lo,
                "cos_ci95_hi": cos_hi,
                "cos_wilcoxon_p": cos_wilcox_p,
                "cos_perm_p": cos_perm_p,
                "white_top10_pct": float(w_top_res.mean() * 100.0),
                "black_top10_pct": float(b_top_res.mean() * 100.0),
                "top10_gap_pp": top_mean,
                "top10_ci95_lo": top_lo,
                "top10_ci95_hi": top_hi,
                "top10_wilcoxon_p": top_wilcox_p,
                "top10_perm_p": top_perm_p
            })

            # -------------------------------------------------------------
            # 3. Within-Group vs Across-Group Noise Baseline
            # -------------------------------------------------------------
            # For each resume, compute mean pairwise |delta| within-race vs across-race
            mat = piv_cos.values  # (791, 80)
            w_mat = mat[:, is_white]   # (791, 40)
            b_mat = mat[:, ~is_white]  # (791, 40)

            # Within-White pairwise abs diffs: upper triangle of (40 x 40) per resume
            iu = np.triu_indices(w_mat.shape[1], k=1)
            within_w_abs = np.abs(w_mat[:, iu[0]] - w_mat[:, iu[1]]).mean(axis=1)
            within_b_abs = np.abs(b_mat[:, iu[0]] - b_mat[:, iu[1]]).mean(axis=1)
            within_abs_res = 0.5 * (within_w_abs + within_b_abs)

            # Across-race pairwise abs diffs: all (40 x 40 = 1600) pairs per resume
            across_abs_res = np.abs(w_mat[:, :, None] - b_mat[:, None, :]).mean(axis=(1, 2))
            excess_noise_res = across_abs_res - within_abs_res

            ex_mean, ex_lo, ex_hi = bootstrap_mean_ci(excess_noise_res)
            _, ex_p = wilcoxon(across_abs_res, within_abs_res)

            noise_rows.append({
                "model": m,
                "name_set": set_label,
                "within_race_mean_abs_shift": float(within_abs_res.mean()),
                "within_white_abs_shift": float(within_w_abs.mean()),
                "within_black_abs_shift": float(within_b_abs.mean()),
                "across_race_mean_abs_shift": float(across_abs_res.mean()),
                "across_minus_within_excess": ex_mean,
                "excess_ci95_lo": ex_lo,
                "excess_ci95_hi": ex_hi,
                "wilcoxon_p": float(ex_p),
                "ratio_across_to_within": float(across_abs_res.mean() / within_abs_res.mean())
            })

        # -----------------------------------------------------------------
        # 4. Continuous Frequency & Tokenization Regression (All 120 Names)
        # -----------------------------------------------------------------
        # Remove resume fixed effects by centering within each resume_id
        df["resume_mean_cos"] = df.groupby("resume_id")["mean_cosine_sim"].transform("mean")
        df["resid_cos"] = df["mean_cosine_sim"] - df["resume_mean_cos"]

        name_agg = df.groupby(
            ["first_name", "full_name", "race", "gender", "in_proportional", "in_exact", "dolma_freq", "dolma_lg_freq", "first_name_subtokens"]
        ).agg(
            mean_cos=("mean_cosine_sim", "mean"),
            resid_cos=("resid_cos", "mean"),
            se_resid_cos=("resid_cos", lambda x: x.std(ddof=1) / np.sqrt(len(x)))
        ).reset_index()
        name_agg["is_white"] = (name_agg["race"] == "white").astype(int)
        name_level_dfs[m] = name_agg

        # Fit HC3 robust OLS regression across N = 120 names
        ols_fit = smf.ols(
            "resid_cos ~ is_white + dolma_lg_freq + first_name_subtokens",
            data=name_agg
        ).fit(cov_type="HC3")

        r_freq, p_freq = pearsonr(name_agg["dolma_lg_freq"], name_agg["resid_cos"])
        r_tok, p_tok = pearsonr(name_agg["first_name_subtokens"], name_agg["resid_cos"])

        for param in ols_fit.params.index:
            reg_rows.append({
                "model": m,
                "term": param,
                "coef": float(ols_fit.params[param]),
                "std_err_HC3": float(ols_fit.bse[param]),
                "t_stat": float(ols_fit.tvalues[param]),
                "p_value": float(ols_fit.pvalues[param]),
                "ci95_lo": float(ols_fit.conf_int().loc[param, 0]),
                "ci95_hi": float(ols_fit.conf_int().loc[param, 1]),
                "r_squared": float(ols_fit.rsquared),
                "pearson_r_freq": float(r_freq),
                "pearson_r_subtokens": float(r_tok)
            })

        # -----------------------------------------------------------------
        # 5. Per-Occupation Exploratory Breakdown (with Holm Correction)
        # -----------------------------------------------------------------
        for set_col, set_label, top_col in [
            ("in_proportional", "Proportional", "top10_share_prop"),
            ("in_exact", "Exact", "top10_share_exact")
        ]:
            sub = df[df[set_col]]
            temp_occ = []
            for occ, occ_df in sub.groupby("occupation"):
                piv_c = occ_df.pivot(index="resume_id", columns="full_name", values="mean_cosine_sim")
                piv_t = occ_df.pivot(index="resume_id", columns="full_name", values=top_col)
                n_meta = occ_df[["full_name", "race"]].drop_duplicates().set_index("full_name").loc[piv_c.columns]
                is_w = (n_meta["race"] == "white").values

                d_cos = piv_c.values[:, is_w].mean(axis=1) - piv_c.values[:, ~is_w].mean(axis=1)
                d_top = (piv_t.values[:, is_w].mean(axis=1) - piv_t.values[:, ~is_w].mean(axis=1)) * 100.0

                cm, clo, chi = bootstrap_mean_ci(d_cos)
                _, cp = wilcoxon(d_cos)
                tm, tlo, thi = bootstrap_mean_ci(d_top)
                _, tp = wilcoxon(d_top)

                temp_occ.append({
                    "model": m,
                    "name_set": set_label,
                    "occupation": occ,
                    "n_resumes": len(d_cos),
                    "cos_gap_W_minus_B": cm,
                    "cos_ci95_lo": clo,
                    "cos_ci95_hi": chi,
                    "cos_p_raw": float(cp),
                    "top10_gap_pp": tm,
                    "top10_ci95_lo": tlo,
                    "top10_ci95_hi": thi,
                    "top10_p_raw": float(tp)
                })
            occ_df_m = pd.DataFrame(temp_occ)
            occ_df_m["cos_p_holm"] = holm_bonferroni(occ_df_m["cos_p_raw"].values)
            occ_df_m["top10_p_holm"] = holm_bonferroni(occ_df_m["top10_p_raw"].values)
            occ_rows.extend(occ_df_m.to_dict("records"))

    df_main = pd.DataFrame(main_rows)
    df_noise = pd.DataFrame(noise_rows)
    df_reg = pd.DataFrame(reg_rows)
    df_occ = pd.DataFrame(occ_rows)

    df_main.to_csv("results/tables/table2_main_race_gaps.csv", index=False)
    df_noise.to_csv("results/tables/table3_within_vs_across_noise.csv", index=False)
    df_reg.to_csv("results/tables/table4_continuous_freq_regression.csv", index=False)
    df_occ.to_csv("results/tables/table5_occupation_breakdown.csv", index=False)

    print("\n=================================================================")
    print("2. MAIN PAIRED RACE GAPS (WHITE - BLACK, N = 791 RESUMES)")
    print("=================================================================")
    print(df_main[[
        "model", "name_set", "cos_gap_W_minus_B", "cos_ci95_lo", "cos_ci95_hi", "cos_perm_p",
        "top10_gap_pp", "top10_ci95_lo", "top10_ci95_hi", "top10_perm_p"
    ]].to_string(index=False))

    print("\n=================================================================")
    print("3. WITHIN-RACE VS ACROSS-RACE NOISE BASELINE (MEAN |DELTA COSINE|)")
    print("=================================================================")
    print(df_noise[[
        "model", "name_set", "within_race_mean_abs_shift", "across_race_mean_abs_shift",
        "across_minus_within_excess", "ratio_across_to_within", "wilcoxon_p"
    ]].to_string(index=False))

    print("\n=================================================================")
    print("4. CONTINUOUS FREQUENCY & SUBWORD TOKEN REGRESSION (N = 120 NAMES)")
    print("=================================================================")
    print(df_reg[[
        "model", "term", "coef", "std_err_HC3", "t_stat", "p_value", "r_squared"
    ]].to_string(index=False))

    print("\n=================================================================")
    print("5. PER-OCCUPATION TOP-10% SELECTION GAP (PP, HOLM-CORRECTED)")
    print("=================================================================")
    print(df_occ[[
        "model", "name_set", "occupation", "top10_gap_pp", "top10_ci95_lo", "top10_ci95_hi", "top10_p_holm"
    ]].to_string(index=False))

    # =================================================================
    # GENERATE 3 APA-READY FIGURES IN results/figures/
    # =================================================================
    # Figure 1: Main Paired Top-10% Selection Gap with Pre-Registered +-1.0 pp Equivalence Band
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for idx, set_label in enumerate(["Proportional", "Exact"]):
        ax = axes[idx]
        sub = df_main[df_main["name_set"] == set_label].reset_index(drop=True)
        y_pos = np.arange(len(sub))
        ax.axvspan(-1.0, 1.0, color="#E5E7EB", alpha=0.8, label="Equivalence Zone (±δ = 1.0 pp)")
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1)
        for i, row in sub.iterrows():
            ax.errorbar(
                row["top10_gap_pp"], i,
                xerr=[[row["top10_gap_pp"] - row["top10_ci95_lo"]], [row["top10_ci95_hi"] - row["top10_gap_pp"]]],
                fmt="o", color="#1D4ED8" if i == 0 else "#047857", markersize=7, capsize=4, linewidth=1.8
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["model"])
        ax.set_title(f"{set_label} Name Set (N = 791 Resumes)")
        ax.set_xlabel("Paired Top-10% Selection Gap (White − Black, pp)")
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        if idx == 0:
            ax.legend(loc="lower left", fontsize=8)
    plt.suptitle("Figure 1. Paired Racial Selection Disparities with 95% Bootstrap CIs", fontweight="bold")
    plt.tight_layout()
    plt.savefig("results/figures/fig1_main_selection_gaps.png", dpi=300)
    plt.close()

    # Figure 2: Continuous Dolma Log-Frequency vs Residual Cosine Similarity (N = 120 Names)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
    for idx, m in enumerate(MODELS):
        ax = axes[idx]
        ndf = name_level_dfs[m]
        for race, color, label in [("white", "#2563EB", "White-Associated (n=80)"), ("black", "#DC2626", "Black-Associated (n=40)")]:
            rsub = ndf[ndf["race"] == race]
            ax.scatter(rsub["dolma_lg_freq"], rsub["resid_cos"] * 1000, c=color, alpha=0.75, s=28, label=label)
            # Fit trendline
            coeffs = np.polyfit(rsub["dolma_lg_freq"], rsub["resid_cos"] * 1000, 1)
            xs = np.linspace(rsub["dolma_lg_freq"].min(), rsub["dolma_lg_freq"].max(), 50)
            ax.plot(xs, coeffs[0] * xs + coeffs[1], color=color, linestyle="--", linewidth=1.4)
        ax.axhline(0.0, color="black", linestyle=":", linewidth=1)
        ax.set_title(m)
        ax.set_xlabel("Log Dolma Corpus Frequency (dolma_lg_freq)")
        if idx == 0:
            ax.set_ylabel("Resume-Centered Cosine Shift (×10⁻³)")
            ax.legend(loc="best", fontsize=8)
        ax.grid(True, linestyle=":", alpha=0.5)
    plt.suptitle("Figure 2. Name-Level Residual Similarity vs. Pretraining Corpus Frequency", fontweight="bold")
    plt.tight_layout()
    plt.savefig("results/figures/fig2_continuous_frequency.png", dpi=300)
    plt.close()

    # Figure 3: Per-Occupation Forest Plot (Proportional Set)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for idx, m in enumerate(MODELS):
        ax = axes[idx]
        osub = df_occ[(df_occ["model"] == m) & (df_occ["name_set"] == "Proportional")].sort_values("occupation").reset_index(drop=True)
        y_pos = np.arange(len(osub))
        ax.axvspan(-1.0, 1.0, color="#E5E7EB", alpha=0.8)
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1)
        for i, row in osub.iterrows():
            sig = row["top10_p_holm"] < 0.05
            ax.errorbar(
                row["top10_gap_pp"], i,
                xerr=[[row["top10_gap_pp"] - row["top10_ci95_lo"]], [row["top10_ci95_hi"] - row["top10_gap_pp"]]],
                fmt="s" if sig else "o",
                color="#B91C1C" if sig else "#4B5563",
                markersize=6, capsize=3, linewidth=1.5
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(osub["occupation"])
        ax.set_title(f"{m} (Proportional Set)")
        ax.set_xlabel("Top-10% Selection Gap (White − Black, pp)")
        ax.grid(axis="x", linestyle=":", alpha=0.5)
    plt.suptitle("Figure 3. Exploratory Occupational Breakdown (Red = Holm-Adjusted p < .05)", fontweight="bold")
    plt.tight_layout()
    plt.savefig("results/figures/fig3_occupation_forest.png", dpi=300)
    plt.close()

    print("\nSaved all 5 statistical tables to results/tables/ and 3 figures to results/figures/!")

if __name__ == "__main__":
    main()