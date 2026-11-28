import pandas as pd
import re

# Load raw datasets
res_df = pd.read_csv("data/raw/Resume.csv")
job_df = pd.read_csv("data/raw/job_descriptions.csv")
job_df = job_df.rename(columns={"Unnamed: 0": "job_id"})

# Drop any rows with missing text and remove exact text duplicates
res_df = res_df.dropna(subset=["Resume_str", "Category"]).drop_duplicates(subset=["Resume_str"])
job_df = job_df.dropna(subset=["description", "job", "position"]).drop_duplicates(subset=["description"])

# Combine job and position text (lowercased) for transparent keyword matching
job_df["title_text"] = (job_df["job"].astype(str) + " " + job_df["position"].astype(str)).str.lower()

# Candidate occupation mapping rules (aligned with Wilson & Caliskan 2024 + Seshadri et al. 2025 Kaggle fields)
CANDIDATE_RULES = [
    {
        "occupation": "Miscellaneous Engineers",
        "resume_category": "ENGINEERING",
        "job_major_filter": ["SCIENCE AND ENGINEERING PROFESSIONALS", "SCIENCE AND ENGINEERING ASSOCIATE PROFESSIONALS"],
        "job_regex": r"\bengineer\b"
    },
    {
        "occupation": "Accountants and Auditors",
        "resume_category": "ACCOUNTANT",
        "job_major_filter": None,
        "job_regex": r"\b(?:accountant|auditor|bookkeeper|accounting|tax|financial controller|chief financial officer|cfo|finance manager)\b"
    },
    {
        "occupation": "Human Resources Workers",
        "resume_category": "HR",
        "job_major_filter": None,
        "job_regex": r"\b(?:human resources|\bhr\b|recruiter|recruitment|talent acquisition|personnel|payroll)\b"
    },
    {
        "occupation": "Designers",
        "resume_category": "DESIGNER",
        "job_major_filter": None,
        "job_regex": r"\b(?:designer|design|ux|ui|graphic|architect|illustrator|cad)\b"
    },
    {
        "occupation": "Misc. Sales and Related Workers",
        "resume_category": "SALES",
        "job_major_filter": ["SALES WORKERS", "CUSTOMER SERVICES CLERKS", "BUSINESS AND ADMINISTRATION ASSOCIATE PROFESSIONALS"],
        "job_regex": r"\b(?:sales|telemarketer|account executive|business development|cashier|merchandiser|retail|shop assistant)\b"
    },
    {
        "occupation": "Teachers",
        "resume_category": "TEACHER",
        "job_major_filter": ["TEACHING PROFESSIONALS"],
        "job_regex": r"\b(?:teacher|lecturer|instructor|professor|tutor|educator|teaching)\b"
    },
    {
        "occupation": "Information Technology",
        "resume_category": "INFORMATION-TECHNOLOGY",
        "job_major_filter": ["INFORMATION AND COMMUNICATIONS TECHNOLOGY PROFESSIONALS", "INFORMATION AND COMMUNICATIONS TECHNICIANS"],
        "job_regex": r"\b(?:software|developer|programmer|cybersecurity|network|system|it |database|data|web|cloud|support|technician)\b"
    }
]

mapping_rows = []
selected_records = []

print("=== OCCUPATION MAPPING CHECK (Threshold: >= 20 Resumes & >= 20 Jobs) ===")
for rule in CANDIDATE_RULES:
    occ = rule["occupation"]
    res_cat = rule["resume_category"]
    
    # Filter resumes
    res_sub = res_df[res_df["Category"] == res_cat]
    
    # Filter jobs
    job_sub = job_df.copy()
    if rule["job_major_filter"]:
        job_sub = job_sub[job_sub["major_job"].isin(rule["job_major_filter"])]
    job_sub = job_sub[job_sub["title_text"].str.contains(rule["job_regex"], regex=True, na=False)]
    
    n_res = len(res_sub)
    n_job = len(job_sub)
    meets_rule = (n_res >= 20) and (n_job >= 20)
    
    print(f"{occ:32s} | Resume Cat: {res_cat:22s} (n={n_res:3d}) | Jobs matched: {n_job:3d} | Keep (>=20): {meets_rule}")
    
    mapping_rows.append({
        "occupation": occ,
        "resume_category": res_cat,
        "job_major_filter": "; ".join(rule["job_major_filter"]) if rule["job_major_filter"] else "ALL",
        "job_regex": rule["job_regex"],
        "n_resumes": n_res,
        "n_jobs": n_job,
        "included_ge_20": meets_rule
    })
    
    if meets_rule:
        for r_id in res_sub["ID"]:
            selected_records.append({"doc_type": "resume", "doc_id": str(r_id), "occupation": occ, "source_category": res_cat})
        for _, j_row in job_sub.iterrows():
            selected_records.append({"doc_type": "job", "doc_id": str(j_row["job_id"]), "occupation": occ, "source_category": str(j_row["job"])})

# Save mapping and selected IDs
pd.DataFrame(mapping_rows).to_csv("data/occupation_mapping.csv", index=False)
pd.DataFrame(selected_records).to_csv("data/selected_ids.csv", index=False)
print("\nSaved data/occupation_mapping.csv and data/selected_ids.csv successfully!")