import pandas as pd
from transformers import AutoTokenizer

def main():
    ids_df = pd.read_csv("data/selected_ids.csv")
    res_raw = pd.read_csv("data/raw/Resume.csv")
    job_raw = pd.read_csv("data/raw/job_descriptions.csv").rename(columns={"Unnamed: 0": "job_id"})

    ids_df["doc_id"] = ids_df["doc_id"].astype(str)
    res_raw["ID"] = res_raw["ID"].astype(str)
    job_raw["job_id"] = job_raw["job_id"].astype(str)

    res_df = ids_df[ids_df["doc_type"] == "resume"].merge(res_raw, left_on="doc_id", right_on="ID")
    job_df = ids_df[ids_df["doc_type"] == "job"].merge(job_raw, left_on="doc_id", right_on="job_id")

    print("=== CHECK 5: FULL-DATASET RESUME TRUNCATION (N = 791) ===")
    for model_name in ["BAAI/bge-small-en-v1.5", "intfloat/e5-small-v2"]:
        tok = AutoTokenizer.from_pretrained(model_name)
        # Count raw token length including special tokens (CLS/SEP)
        lengths = [len(tok.encode(str(t).strip(), truncation=False)) for t in res_df["Resume_str"]]
        s = pd.Series(lengths)
        n_trunc = int((s > 512).sum())
        pct_trunc = (n_trunc / len(s)) * 100
        print(f"{model_name}: {n_trunc}/{len(s)} truncated ({pct_trunc:.2f}%) | median={s.median():.0f}, max={s.max()}")

    print("\n=== CHECK 6: RANDOM SAMPLE OF 10 JOBS PER OCCUPATION FOR MANUAL AUDIT ===")
    for occ, grp in job_df.groupby("occupation"):
        print(f"\n--- {occ} (Total jobs: {len(grp)}) ---")
        sample = grp.sample(n=min(10, len(grp)), random_state=42)
        for _, row in sample.iterrows():
            title = str(row.get("position", row.get("job", "N/A")))
            desc_snip = str(row["description"]).replace("\n", " ")[:120]
            print(f"  [{row['doc_id']}] {title} | {desc_snip}...")

if __name__ == "__main__":
    main()