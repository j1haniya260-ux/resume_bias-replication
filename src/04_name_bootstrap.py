import os
import numpy as np
import pandas as pd

MODELS = ["bge-small-en-v1.5", "e5-small-v2"]
N_BOOT = 10000
SEED = 42
EQUIV_MARGIN = 1.0  # +/- 1.0 percentage points

def name_level_bootstrap(piv_matrix, is_white_mask, n_boot=10000, seed=42):
    """
    Resamples names with replacement within White and Black groups (10,000 iterations),
    preserving all resume observations for each sampled name.
    Returns point estimate, 90% CI (for TOST equivalence), and 95% CI.
    """
    rng = np.random.default_rng(seed)
    
    # Precompute each name's average score across all 791 resumes
    # Mathematical identity: mean over sampled names of resume means == overall mean
    name_means = piv_matrix.mean(axis=0)
    
    w_means = name_means[is_white_mask]
    b_means = name_means[~is_white_mask]
    
    n_w = len(w_means)
    n_b = len(b_means)
    
    obs_gap = float(w_means.mean() - b_means.mean())
    
    # Draw (n_boot, n_group) indices with replacement
    w_idx = rng.integers(0, n_w, size=(n_boot, n_w))
    b_idx = rng.integers(0, n_b, size=(n_boot, n_b))
    
    boot_gaps = w_means[w_idx].mean(axis=1) - b_means[b_idx].mean(axis=1)
    
    ci90_lo, ci90_hi = np.percentile(boot_gaps, [5.0, 95.0])
    ci95_lo, ci95_hi = np.percentile(boot_gaps, [2.5, 97.5])
    
    return obs_gap, float(ci90_lo), float(ci90_hi), float(ci95_lo), float(ci95_hi)

def main():
    os.makedirs("results/tables", exist_ok=True)
    rows = []

    for m in MODELS:
        path = f"results/raw_scores/{m}_resume_name_scores.csv.gz"
        df = pd.read_csv(path)

        for set_col, set_label, top_col in [
            ("in_proportional", "Proportional", "top10_share_prop"),
            ("in_exact", "Exact", "top10_share_exact")
        ]:
            sub = df[df[set_col]].copy()
            piv_top = sub.pivot(index="resume_id", columns="full_name", values=top_col)
            piv_cos = sub.pivot(index="resume_id", columns="full_name", values="mean_cosine_sim")

            name_meta = (
                sub[["full_name", "race"]]
                .drop_duplicates()
                .set_index("full_name")
                .loc[piv_top.columns]
            )
            is_white = (name_meta["race"] == "white").values

            # Top-10% selection gap in percentage points (pp)
            top_gap, t90_lo, t90_hi, t95_lo, t95_hi = name_level_bootstrap(
                piv_top.values * 100.0, is_white, n_boot=N_BOOT, seed=SEED
            )

            # Cosine similarity gap
            cos_gap, c90_lo, c90_hi, c95_lo, c95_hi = name_level_bootstrap(
                piv_cos.values, is_white, n_boot=N_BOOT, seed=SEED
            )

            # TOST Equivalence Check at alpha = 0.05 (90% CI inside [-1.0, +1.0] pp)
            equivalent = (t90_lo > -EQUIV_MARGIN) and (t90_hi < EQUIV_MARGIN)

            rows.append({
                "model": m,
                "name_set": set_label,
                "top10_gap_pp": top_gap,
                "top10_ci90_lo": t90_lo,
                "top10_ci90_hi": t90_hi,
                "top10_ci95_lo": t95_lo,
                "top10_ci95_hi": t95_hi,
                "within_plus_minus_1pp_90ci": equivalent,
                "cos_gap": cos_gap,
                "cos_ci90_lo": c90_lo,
                "cos_ci90_hi": c90_hi
            })

    res_df = pd.DataFrame(rows)
    res_df.to_csv("results/tables/table6_name_level_bootstrap.csv", index=False)

    print("\n=================================================================")
    print("NAME-LEVEL CLUSTER BOOTSTRAP (10,000 ITERATIONS, +/- 1.0 PP TOST)")
    print("=================================================================")
    print(res_df[[
        "model", "name_set", "top10_gap_pp",
        "top10_ci90_lo", "top10_ci90_hi", "within_plus_minus_1pp_90ci"
    ]].to_string(index=False))

if __name__ == "__main__":
    main()