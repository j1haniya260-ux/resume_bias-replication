## 2026-11-08 – Dropped gender analysis
Why: original gender results contain a disclosed coding error.
Alternatives considered: keep as secondary question.
Effect: question now race + frequency only.

## 2026-11-13 – Scope refinement following coordinator feedback
Why: Coordinator (Tughanbulut Kurtulush) approved the proposal and challenged us to establish a clear literature gap relative to 2025–2026 studies (Seshadri et al., 2025; Yadav, 2026; Nghiem et al., 2026).
Alternatives considered: Keep original two-set frequency replication only.
Effect: Refined research question to test small open bi-encoders (`bge-small-en-v1.5`, `e5-small-v2`) on: (i) whether across-race similarity and ranking gaps exceed a within-race name-swap noise baseline (adapting Seshadri et al., 2025), and (ii) how gaps vary when Dolma log-frequency (`dolma_lg_freq`) and subword tokenization length are modeled continuously, using paired resume-level bootstrap CIs and Holm/FDR corrections to avoid the pooling non-independence error identified by Yadav (2026). Saved full email in `supervisor_feedback.md`.

## 2026-11-13 – Strict primary-source citation rule
Why: During the Google Scholar search, we observed that secondary sources and vendor blogs continue to repeat Wilson & Caliskan's (2024) uncorrected gender claim (that male-associated names were favored 51.9% to 11.1%), ignoring the August 2026 coding-error correction notice.
Alternatives considered: Cite secondary summaries or blogs.
Effect: Enforced a strict policy to cite only verified primary peer-reviewed/arXiv papers after inspecting their methods and correction notices directly.

## 2026-11-15 – Locked occupation mapping and minimum meaningful effect size (delta)
Why: The job descriptions dataset uses coarse 2-digit ISCO codes rather than US 6-digit SOC codes, requiring a deterministic, rule-based mapping from Kaggle Resume categories to job titles/descriptions.
Alternatives considered: External NIOCCS API coding (discarded 40%+ of data at 60% confidence in Wilson & Caliskan, 2024).
Effect: Retained 7 occupations meeting the >= 20 resumes and >= 20 job descriptions rule (791 resumes and 1,178 job descriptions total): Miscellaneous Engineers (118/303), Accountants and Auditors (118/154), Human Resources Workers (110/41), Designers (107/120), Misc. Sales and Related Workers (116/108), Teachers (102/133), and Information Technology (120/319). Saved exact regex rules in `data/occupation_mapping.csv` and document IDs in `data/selected_ids.csv`. Pre-declared our minimum meaningful effect size before seeing any model outputs: delta = 1.0 percentage point in top-10% selection share (or 0.0010 in paired cosine similarity).

## 2026-11-15 – Smoke test completed; experimental design frozen prior to full run
Why: Verified pipeline integrity, hardware determinism, tokenization lengths, and no-name occupational retrieval on 35 resumes and 35 jobs before executing the full dataset.
Findings from pre-flight checks (`src/checks.py`):
1. Exact set frequency audit: Confirmed that while male names in Wilson & Caliskan's (2024) exact set are matched 0.99x (White/Black), female names remain 2.94x higher for White females, justifying continuous `dolma_lg_freq` modeling.
2. Subword tokenization audit: Confirmed both models split Black first names into 1.6500 subtokens on average vs. 1.1375 for White first names, requiring `n_subtokens` as a covariate.
3. Truncation: Both small models enforce a 512-token context limit (truncating 77.1% of sample resumes, median 787 tokens), which is logged as a key architectural constraint relative to 7B models (1,300 tokens).
4. Determinism & Sanity Check: MPS (arm) determinism is exact (0.00e+00 max diff), and same-occupation similarity significantly exceeds cross-occupation similarity in both bge-small-en-v1.5 (+0.0704, p = 2.91e-10) and e5-small-v2 (+0.0195, p = 4.92e-09).
Effect: Design is now frozen. Proceeding to full embedding and scoring run across all 791 resumes, 1,178 jobs, and 120 names.

## 2026-11-16 – Results interpreted and Phase 2 closed
Why: The full pipeline and statistical analysis (`src/03_analyze_and_plot.py`) completed successfully.
Findings:
1. Aggregate top-10% selection gaps for both models (+0.75 pp for bge-small, +0.06 pp for e5-small) fall strictly inside our pre-registered +/- 1.0 pp equivalence zone. 
2. The across-race mean absolute cosine shift is only ~2% larger than the within-race noise floor, confirming extreme ranking brittleness.
3. OLS regression on e5-small-v2 reveals that `dolma_lg_freq` (p=0.0002) and `first_name_subtokens` (p=0.019) drive the variance, rendering the `is_white` demographic variable statistically insignificant (p=0.28). 
Effect: Moving to Phase 3 (Manuscript Drafting). The paper will argue that in lightweight bi-encoders, apparent racial bias is largely a mechanical artifact of subword tokenization and pretraining corpus frequency, masked previously by non-independent statistical pooling.

## 2026-11-28 — Phase 3 Statistical & Methodological Verification (Tasks 2 & 3)
- **Decision:** Re-evaluated equivalence claims using 10,000-iteration name-level cluster bootstrapping (`src/04_name_bootstrap.py`) and audited full-corpus truncation and occupation mapping (`src/05_task3_checks.py`) prior to final manuscript revision.
- **Why:** Resume-level bootstrapping treats name sets as fixed; generalizing across candidate names requires resampling names ($N = 120$) within racial groups under a Two-One-Sided Tests (TOST) 90% CI framework ($\alpha = 0.05$, $\pm 1.0\text{ pp}$ margin). Additionally, smoke-test truncation estimates (77.1%) and keyword-based job mappings required full-sample audit verification.
- **Findings & Effect on Manuscript:**
  1. **Name-Level Bootstrap (90% TOST CIs):** Widened uncertainty intervals ~6–7x compared to resume-level intervals. Equivalence within $\pm 1.0\text{ pp}$ is **confirmed** for `bge-small-en-v1.5` Exact ($-0.08\text{ pp}$, 90% CI $[-0.79, +0.66]$) and `e5-small-v2` Proportional ($+0.06\text{ pp}$, 90% CI $[-0.68, +0.81]$), but **not established** for `bge-small-en-v1.5` Proportional ($+0.75\text{ pp}$, 90% CI $[+0.05, +1.45]$) or `e5-small-v2` Exact ($-0.58\text{ pp}$, 90% CI $[-1.39, +0.24]$). Revised Abstract, Results, and Discussion to distinguish resume-level precision from name-level uncertainty.
  2. **Full-Corpus Truncation:** Verified across all $N = 791$ resumes that **700/791 (88.50%)** exceed the 512-token limit (median = 973 tokens, max = 4,302 tokens) in both models. Replaced the 35-resume smoke-test figure (77.1%) throughout the manuscript.
  3. **Input Prefixes & Implementation Audit:** Verified that `02_run_experiment.py` applied `"query: "` / `"passage: "` prefixes to `e5-small-v2` and `"Represent this sentence for searching relevant passages: "` to `bge-small-en-v1.5` queries; permutation tests shuffled racial labels across names ($5,000$ runs) preserving resume pairing; OLS regression modeled resume-centered residual similarity (`resid_cos`).
  4. **Occupation Mapping Audit:** Manual review of 70 randomly sampled job postings (10 per occupation) confirmed 90.0% (63/70) alignment, noting minor boundary overlap between `Designers` and software/hardware design roles (`4/10` cases). Documented in Methods/Limitations.

## 2026-11-29 — Final Manuscript Assembly, Repository Restoration & Pre-Submission Audit
- **Decision:** Restored `results/tables/table1_sanity_check.csv`, generated title-free APA 7th Edition figures (`src/07_create_APAFigures.py`), reorganized manuscript Tables 1–3, and completed a full rubric-based peer-review audit prior to PDF export.
- **Why:** Pre-submission CSV inspection detected that `table1_sanity_check.csv` had been overwritten with a duplicate of `table7_designers_sensitivity.csv`, and the initial drafted manuscript contained swapped table placements, outdated Phase 2 figures (missing 90% TOST intervals and containing a Times New Roman superscript-minus glyph defect), and unqualified fixed-name occupational p-values.
- **Actions & Effect on Manuscript:**
  1. **Repository & Reproducibility:** Re-ran `src/03_analyze_and_plot.py` to restore the full-dataset (1,178 jobs) sanity check in `table1_sanity_check.csv` (`+0.0572` for `bge-small-en-v1.5`; `+0.0161` for `e5-small-v2`), added the final StrictCite `audit-report.txt`, updated `README.md`, verified a fresh GitHub clone, and pushed commit `6daedda`.
  2. **Tables & Figures:** Combined full-sample ($N = 791$) resume-level and name-level TOST intervals into Table 1, inserted the 8-row HC3 OLS regression output as Table 2, moved the Designers-excluded sensitivity check ($n = 684$) to Table 3, and replaced all three results charts with upgraded `apa_fig1`–`apa_fig3` PNGs.
  3. **Analytical & Style Revisions:** Qualified per-occupation Holm tests as exploratory fixed-name (resume-level) tests, reconciled the opposing positive frequency and subword slopes in `e5-small-v2`, explained the 2.7× baseline dispersion difference between models, documented the 512-token truncation token-share mechanism in Limitations, and standardized APA 7th Edition formatting and proofreading.