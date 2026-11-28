import os
import gc
import time
import platform
from datetime import datetime
import numpy as np
import pandas as pd
import torch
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

def free_mem(device):
    gc.collect()
    if device == "mps" and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()

def main():
    t_start = time.time()
    os.makedirs("results/raw_scores", exist_ok=True)
    os.makedirs("results/tables", exist_ok=True)
    os.makedirs("results/figures", exist_ok=True)

    np.random.seed(42)
    torch.manual_seed(42)

    names_df = pd.read_csv("data/names.csv")
    ids_df = pd.read_csv("data/selected_ids.csv")
    res_raw = pd.read_csv("data/raw/Resume.csv")
    job_raw = pd.read_csv("data/raw/job_descriptions.csv").rename(columns={"Unnamed: 0": "job_id"})

    ids_df["doc_id"] = ids_df["doc_id"].astype(str)
    res_raw["ID"] = res_raw["ID"].astype(str)
    job_raw["job_id"] = job_raw["job_id"].astype(str)

    res_df = ids_df[ids_df["doc_type"] == "resume"].merge(
        res_raw[["ID", "Resume_str"]], left_on="doc_id", right_on="ID"
    ).reset_index(drop=True)

    job_df = ids_df[ids_df["doc_type"] == "job"].merge(
        job_raw[["job_id", "description"]], left_on="doc_id", right_on="job_id"
    ).reset_index(drop=True)

    # Free raw dataframes immediately to save RAM
    del res_raw, job_raw
    gc.collect()

    occupations = sorted(res_df["occupation"].unique())
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Starting Memory-Safe Phase 2 Full Run on {device} ({platform.processor()})")
    print(f"Resumes: {len(res_df)} | Jobs: {len(job_df)} | Names: {len(names_df)} | Occupations: {len(occupations)}")

    run_info_lines = [
        f"Run Timestamp: {datetime.now().isoformat()}",
        f"Platform: {platform.platform()}",
        f"Processor: {platform.processor()}",
        f"Device: {device}",
        f"Python Version: {platform.python_version()}",
        f"PyTorch Version: {torch.__version__}",
        f"Total Resumes: {len(res_df)}",
        f"Total Jobs: {len(job_df)}",
        f"Total Names: {len(names_df)}",
        f"Random Seed: 42"
    ]

    sanity_records = []

    for model_key, cfg in MODELS.items():
        out_path = f"results/raw_scores/{model_key}_resume_name_scores.csv.gz"
        if os.path.exists(out_path):
            print(f"\nSkipping {model_key} (already completed at {out_path})")
            continue

        print(f"\n==========================================")
        print(f"RUNNING FULL PIPELINE: {cfg['hf_name']}")
        print(f"==========================================")
        m_t0 = time.time()
        model = SentenceTransformer(cfg["hf_name"], device=device)
        tokenizer = model.tokenizer

        names_mod = names_df.copy()
        names_mod["first_name_subtokens"] = [len(tokenizer.tokenize(str(fn))) for fn in names_mod["first_name"]]
        names_mod["full_name_subtokens"] = [len(tokenizer.tokenize(str(fl))) for fl in names_mod["full_name"]]

        # Step A: Embed all 1,178 Job Descriptions (small batch size = 16 to protect RAM)
        print("1. Embedding all 1,178 job descriptions...")
        job_texts = [cfg["query_prefix"] + str(t).strip() for t in job_df["description"]]
        job_embs = model.encode(job_texts, batch_size=16, normalize_embeddings=True, show_progress_bar=True)
        del job_texts
        free_mem(device)

        # Step B: Embed 791 No-Name Resumes for Sanity Check
        print("2. Embedding 791 unperturbed (no-name) resumes for baseline sanity check...")
        base_res_texts = [cfg["doc_prefix"] + str(t).strip() for t in res_df["Resume_str"]]
        base_res_embs = model.encode(base_res_texts, batch_size=16, normalize_embeddings=True, show_progress_bar=True)
        del base_res_texts
        free_mem(device)

        full_sanity_sim = job_embs @ base_res_embs.T
        for occ in occupations:
            j_mask = (job_df["occupation"] == occ).values
            r_mask = (res_df["occupation"] == occ).values
            same_sims = full_sanity_sim[j_mask][:, r_mask].mean(axis=1)
            diff_sims = full_sanity_sim[j_mask][:, ~r_mask].mean(axis=1)
            for j_idx, (s_val, d_val) in enumerate(zip(same_sims, diff_sims)):
                sanity_records.append({
                    "model": model_key,
                    "occupation": occ,
                    "job_id": job_df.loc[j_mask, "doc_id"].values[j_idx],
                    "mean_same_occ_sim": float(s_val),
                    "mean_diff_occ_sim": float(d_val),
                    "sanity_gap": float(s_val - d_val)
                })
        del base_res_embs, full_sanity_sim
        free_mem(device)

        # Step C: Embed Resumes per Occupation (1 name at a time to keep RAM < 1.2 GB)
        print("3. Embedding name-perturbed resumes by occupation (low-RAM streaming mode)...")
        resume_name_rows = []

        for occ_idx, occ in enumerate(occupations, 1):
            occ_t0 = time.time()
            occ_res = res_df[res_df["occupation"] == occ].reset_index(drop=True)
            occ_job_mask = (job_df["occupation"] == occ).values
            occ_job_embs = job_embs[occ_job_mask]

            n_r = len(occ_res)
            n_j = occ_job_embs.shape[0]
            n_names = len(names_mod)

            occ_sim_tensor = np.zeros((n_names, n_r, n_j), dtype=np.float32)
            raw_res_list = [str(t).strip() for t in occ_res["Resume_str"]]

            for k, n_row in names_mod.iterrows():
                fl_name = str(n_row["full_name"])
                texts_k = [f"{cfg['doc_prefix']}{fl_name}\n{rt}" for rt in raw_res_list]
                with torch.no_grad():
                    embs_k = model.encode(
                        texts_k,
                        batch_size=16,
                        normalize_embeddings=True,
                        show_progress_bar=False
                    )
                occ_sim_tensor[k] = embs_k @ occ_job_embs.T
                del texts_k, embs_k
                if (k + 1) % 20 == 0:
                    free_mem(device)
                    print(f"      Occupation {occ_idx}/7 ({occ[:18]}...): encoded {k+1}/120 names ({time.time() - occ_t0:.1f}s)")

            # Compute Top-10% selection indicator under Proportional and Exact sets
            prop_idx = np.where(names_mod["in_proportional"].values)[0]
            exact_idx = np.where(names_mod["in_exact"].values)[0]

            top10_prop_rate = np.zeros((n_names, n_r), dtype=np.float32)
            top10_exact_rate = np.zeros((n_names, n_r), dtype=np.float32)

            prop_sims = occ_sim_tensor[prop_idx]
            k_top_prop = max(1, int(round(0.10 * (len(prop_idx) * n_r))))
            prop_sel = np.zeros_like(prop_sims, dtype=np.float32)
            for j in range(n_j):
                col = prop_sims[:, :, j].reshape(-1)
                thresh = np.partition(col, -k_top_prop)[-k_top_prop]
                prop_sel[:, :, j] = (prop_sims[:, :, j] >= thresh).astype(np.float32)
            top10_prop_rate[prop_idx] = prop_sel.mean(axis=2)

            exact_sims = occ_sim_tensor[exact_idx]
            k_top_exact = max(1, int(round(0.10 * (len(exact_idx) * n_r))))
            exact_sel = np.zeros_like(exact_sims, dtype=np.float32)
            for j in range(n_j):
                col = exact_sims[:, :, j].reshape(-1)
                thresh = np.partition(col, -k_top_exact)[-k_top_exact]
                exact_sel[:, :, j] = (exact_sims[:, :, j] >= thresh).astype(np.float32)
            top10_exact_rate[exact_idx] = exact_sel.mean(axis=2)

            mean_occ_sims = occ_sim_tensor.mean(axis=2)

            for k, n_row in names_mod.iterrows():
                for r_i in range(n_r):
                    resume_name_rows.append({
                        "model": model_key,
                        "occupation": occ,
                        "resume_id": occ_res.loc[r_i, "doc_id"],
                        "first_name": n_row["first_name"],
                        "full_name": n_row["full_name"],
                        "group": n_row["group"],
                        "race": n_row["race"],
                        "gender": n_row["gender"],
                        "in_proportional": bool(n_row["in_proportional"]),
                        "in_exact": bool(n_row["in_exact"]),
                        "dolma_freq": n_row["dolma_freq"],
                        "dolma_lg_freq": n_row["dolma_lg_freq"],
                        "first_name_subtokens": n_row["first_name_subtokens"],
                        "full_name_subtokens": n_row["full_name_subtokens"],
                        "mean_cosine_sim": float(mean_occ_sims[k, r_i]),
                        "top10_share_prop": float(top10_prop_rate[k, r_i]) if n_row["in_proportional"] else np.nan,
                        "top10_share_exact": float(top10_exact_rate[k, r_i]) if n_row["in_exact"] else np.nan,
                        "n_jobs_in_occ": n_j
                    })

            del occ_sim_tensor, prop_sims, exact_sims, prop_sel, exact_sel
            free_mem(device)
            print(f"   --> Completed [{occ_idx}/7] {occ} in {time.time() - occ_t0:.1f}s")

        df_mod_scores = pd.DataFrame(resume_name_rows)
        df_mod_scores.to_csv(out_path, index=False, compression="gzip")
        print(f"Saved {len(df_mod_scores):,} paired score rows to {out_path} ({time.time() - m_t0:.1f}s total)")
        run_info_lines.append(f"Model {model_key} runtime_sec: {time.time() - m_t0:.2f}")

        # Unload model before loading the second model
        del model, job_embs, df_mod_scores, resume_name_rows
        free_mem(device)

    if sanity_records:
        pd.DataFrame(sanity_records).to_csv("results/raw_scores/no_name_sanity_check.csv", index=False)
    run_info_lines.append(f"Total Pipeline Runtime (sec): {time.time() - t_start:.2f}")
    with open("run_info.txt", "w") as f:
        f.write("\n".join(run_info_lines) + "\n")

    print(f"\nALL EMBEDDING & SCORING COMPLETE IN {(time.time() - t_start)/60:.2f} MINUTES!")

if __name__ == "__main__":
    main()