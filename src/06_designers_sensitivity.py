import numpy as np
import pandas as pd

MODELS = ["bge-small-en-v1.5", "e5-small-v2"]

def name_boot_90(piv_matrix, is_white_mask, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    name_means = piv_matrix.mean(axis=0)
    w_means, b_means = name_means[is_white_mask], name_means[~is_white_mask]
    w_idx = rng.integers(0, len(w_means), size=(n_boot, len(w_means)))
    b_idx = rng.integers(0, len(b_means), size=(n_boot, len(b_means)))
    gaps = w_means[w_idx].mean(axis=1) - b_means[b_idx].mean(axis=1)
    lo, hi = np.percentile(gaps, [5.0, 95.0])
    return float(w_means.mean() - b_means.mean()), float(lo), float(hi)

def main():
    rows = []
    for m in MODELS:
        df = pd.read_csv(f"results/raw_scores/{m}_resume_name_scores.csv.gz")
        df_no_des = df[df["occupation"] != "Designers"].copy()  # Exclude Designers (N=684 resumes)

        for set_col, set_label, top_col in [
            ("in_proportional", "Proportional", "top10_share_prop"),
            ("in_exact", "Exact", "top10_share_exact")
        ]:
            sub = df_no_des[df_no_des[set_col]]
            piv_top = sub.pivot(index="resume_id", columns="full_name", values=top_col)
            meta = sub[["full_name", "race"]].drop_duplicates().set_index("full_name").loc[piv_top.columns]
            is_white = (meta["race"] == "white").values

            gap, lo90, hi90 = name_boot_90(piv_top.values * 100.0, is_white)
            rows.append({
                "model": m,
                "name_set": set_label,
                "n_resumes": len(piv_top),
                "top10_gap_no_designers_pp": gap,
                "name_ci90_lo": lo90,
                "name_ci90_hi": hi90,
                "within_1pp_90ci": (lo90 > -1.0) and (hi90 < 1.0)
            })

    out = pd.DataFrame(rows)
    out.to_csv("results/tables/table7_designers_sensitivity.csv", index=False)
    print("\n=== SENSITIVITY ANALYSIS: EXCLUDING 'DESIGNERS' (6 OCCUPATIONS, N=684) ===")
    print(out.to_string(index=False))

if __name__ == "__main__":
    main()