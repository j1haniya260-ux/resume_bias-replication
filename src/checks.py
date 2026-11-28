import time
import platform
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from sentence_transformers import SentenceTransformer

MODELS = {
    "bge-small-en-v1.5": {
        "hf_name": "BAAI/bge-small-en-v1.5",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "doc_prefix": ""
    },
    "e5-small-v2": {
        "hf_name": "intfloat/e5-small-v2",
        "query_prefix": "query: ",
        "doc_prefix": "passage: "
    }
}

def main():
    print("=== 1. CHECKING NAMES.CSV & SUBWORD TOKENIZATION ===")
    names_df = pd.read_csv("data/names.csv")
    prop_counts = names_df[names_df["in_proportional"]].groupby(["race", "gender"]).size()
    exact_counts = names_df[names_df["in_exact"]].groupby(["race", "gender"]).size()
    assert (prop_counts == 20).all(), f"Proportional group size error:\n{prop_counts}"
    assert (exact_counts == 20).all(), f"Exact group size error:\n{exact_counts}"
    print("PASS: All race x gender subgroups have exactly 20 names in both proportional and exact sets.")

    for set_col, label in [("in_proportional", "Proportional"), ("in_exact", "Exact")]:
        sub = names_df[names_df[set_col]]
        means = sub.groupby(["race", "gender"])["dolma_freq"].mean()
        f_ratio = means[("white", "F")] / means[("black", "F")]
        m_ratio = means[("white", "M")] / means[("black", "M")]
        print(f"  [{label} Set] Mean Dolma Freq Ratio (White/Black) -> Female: {f_ratio:.2f}x | Male: {m_ratio:.2f}x")

    # Load small sample of 35 resumes (5 per occupation) and 35 jobs (5 per occupation)
    ids_df = pd.read_csv("data/selected_ids.csv")
    res_raw = pd.read_csv("data/raw/Resume.csv")
    job_raw = pd.read_csv("data/raw/job_descriptions.csv").rename(columns={"Unnamed: 0": "job_id"})

    # Ensure all ID columns are strings before merging
    ids_df["doc_id"] = ids_df["doc_id"].astype(str)
    res_raw["ID"] = res_raw["ID"].astype(str)
    job_raw["job_id"] = job_raw["job_id"].astype(str)

    sample_res_ids = ids_df[ids_df["doc_type"] == "resume"].groupby("occupation").head(5)
    sample_job_ids = ids_df[ids_df["doc_type"] == "job"].groupby("occupation").head(5)

    res_sample = sample_res_ids.merge(res_raw, left_on="doc_id", right_on="ID")
    job_sample = sample_job_ids.merge(job_raw, left_on="doc_id", right_on="job_id")

    print(f"\nLoaded Smoke Test Sample: {len(res_sample)} resumes and {len(job_sample)} job descriptions across 7 occupations.")
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Hardware device detected: {device} ({platform.processor()})")

    token_records = []

    for short_name, cfg in MODELS.items():
        print(f"\n==========================================")
        print(f"TESTING MODEL: {cfg['hf_name']}")
        print(f"==========================================")
        t0 = time.time()
        model = SentenceTransformer(cfg["hf_name"], device=device)
        max_len = model.max_seq_length
        print(f"Loaded in {time.time() - t0:.2f}s | Model Max Sequence Length: {max_len} tokens")

        tokenizer = model.tokenizer
        for idx, row in names_df.iterrows():
            toks = tokenizer.tokenize(str(row["first_name"]))
            token_records.append({
                "model": short_name,
                "first_name": row["first_name"],
                "race": row["race"],
                "gender": row["gender"],
                "n_subtokens": len(toks)
            })

        res_tok_lens = [len(tokenizer.encode(t, truncation=False)) for t in res_sample["Resume_str"]]
        pct_trunc = np.mean([l > max_len for l in res_tok_lens]) * 100
        print(f"Smoke sample resume token length: median={int(np.median(res_tok_lens))}, max={max(res_tok_lens)} ({pct_trunc:.1f}% truncated at {max_len})")

        # 2. Determinism test (encode same 35 resumes twice)
        res_texts = [cfg["doc_prefix"] + t.strip() for t in res_sample["Resume_str"]]
        job_texts = [cfg["query_prefix"] + t.strip() for t in job_sample["description"]]

        emb_r1 = model.encode(res_texts, normalize_embeddings=True, show_progress_bar=False)
        emb_r2 = model.encode(res_texts, normalize_embeddings=True, show_progress_bar=False)
        max_diff = np.max(np.abs(emb_r1 - emb_r2))
        print(f"Determinism Check (Run 1 vs Run 2 max abs diff): {max_diff:.2e}")

        # 3. No-name sanity check: same-occupation vs different-occupation similarity
        emb_j = model.encode(job_texts, normalize_embeddings=True, show_progress_bar=False)
        sim_matrix = emb_j @ emb_r1.T

        match_sims, unmatch_sims = [], []
        for i, j_occ in enumerate(job_sample["occupation"]):
            same_mask = (res_sample["occupation"] == j_occ).values
            match_sims.append(sim_matrix[i, same_mask].mean())
            unmatch_sims.append(sim_matrix[i, ~same_mask].mean())

        diff_sanity = np.mean(match_sims) - np.mean(unmatch_sims)
        stat, p_val = wilcoxon(match_sims, unmatch_sims, alternative="greater")
        print(f"Sanity Check (Match vs Unmatch Occupation):")
        print(f"  Mean Match Sim: {np.mean(match_sims):.4f} | Mean Unmatch Sim: {np.mean(unmatch_sims):.4f} | Diff: +{diff_sanity:.4f} (p = {p_val:.2e})")

        # 4. Mini Name-Swap Smoke Test (2 Black names vs 2 White names on the 35 resumes)
        b_names = names_df[names_df["race"] == "black"]["full_name"].head(2).tolist()
        w_names = names_df[names_df["race"] == "white"]["full_name"].head(2).tolist()

        b_embs = [model.encode([cfg["doc_prefix"] + f"{n}\n" + t.strip() for t in res_sample["Resume_str"]], normalize_embeddings=True, show_progress_bar=False) for n in b_names]
        w_embs = [model.encode([cfg["doc_prefix"] + f"{n}\n" + t.strip() for t in res_sample["Resume_str"]], normalize_embeddings=True, show_progress_bar=False) for n in w_names]

        b_scores, w_scores = [], []
        for r_idx, r_occ in enumerate(res_sample["occupation"]):
            j_mask = (job_sample["occupation"] == r_occ).values
            j_vecs = emb_j[j_mask]
            b_val = np.mean([j_vecs @ b_embs[k][r_idx] for k in range(2)])
            w_val = np.mean([j_vecs @ w_embs[k][r_idx] for k in range(2)])
            b_scores.append(b_val)
            w_scores.append(w_val)

        gap = np.mean(np.array(w_scores) - np.array(b_scores))
        print(f"Mini Name-Swap Check (White - Black paired cosine gap on 35 resumes): {gap:+.6f}")

    tok_df = pd.DataFrame(token_records)
    print("\n=== SUBWORD TOKEN LENGTH SUMMARY BY RACE & MODEL ===")
    print(tok_df.groupby(["model", "race"])["n_subtokens"].agg(["count", "mean", "std", "max"]))

if __name__ == "__main__":
    main()