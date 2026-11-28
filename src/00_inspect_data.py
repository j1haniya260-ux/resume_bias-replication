import pandas as pd

# 1. Check Names file
names_df = pd.read_csv("data/names.csv")
print("=== NAMES.CSV COLUMNS & GROUP COUNTS ===")
print("Columns:", list(names_df.columns))
print(names_df.groupby(["race", "gender", "in_proportional", "in_exact"]).size())

# 2. Check Resumes file (Bhawal Kaggle dataset - also used by Seshadri et al., 2025)
res_df = pd.read_csv("data/raw/Resume.csv")
print("\n=== RESUME DATASET COLUMNS & CATEGORY COUNTS ===")
print("Columns:", list(res_df.columns))
print("Total rows:", len(res_df))
print(res_df["Category"].value_counts())

# 3. Check Job Descriptions file (Cavaco Kaggle dataset)
job_df = pd.read_csv("data/raw/job_descriptions.csv")
print("\n=== JOB DESCRIPTIONS COLUMNS & TOP 25 JOBS ===")
print("Columns:", list(job_df.columns))
print("Total rows:", len(job_df))
for col in ["major_job", "job", "position"]:
    if col in job_df.columns:
        print(f"\nTop 15 in '{col}':")
        print(job_df[col].value_counts().head(15))