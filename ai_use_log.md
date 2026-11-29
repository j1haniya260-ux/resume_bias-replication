## 2026-11-08 – Claude & Gemini
Used for: brainstorming topic, checking uploaded code for bugs, environment setup.
Verified how: ran toy tests myself, read the README notice.
Kept / rejected: rejected the README's suggested fix.

## 2026-11-13 – NotebookLM & Gemini
Used for: Structuring the 8-paper comparative literature table from uploaded PDFs/Google Scholar results and formatting `search_log.md`.
Verified how: Opened and checked the primary PDFs (Wilson & Caliskan v3, Seshadri et al. 2025, Yadav 2026, Nghiem et al. 2026) and Google Scholar snippets myself; removed NotebookLM formatting artifacts (`more_horiz`) and excluded an off-topic biology paper (Li et al., 2026).
Kept / rejected: Kept the 8 verified CS/NLP papers and paired statistical design; rejected secondary blog claims regarding uncorrected gender numbers.

## 2026-11-28 — Phase 3 Verification, Literature Synthesis & Manuscript Editing
- **Tools Used:** NotebookLM, Gemini, StrictCite (reference verification).
- **Purpose & Scope:**
  - **Literature Synthesis (Task 1):** Used NotebookLM to synthesize forward-citation searches on Wilson & Caliskan (2024) and query-specific results across tokenization and embedding fairness literature; manually verified all primary bibliographic metadata, DOIs, and exclusions before updating `search_log.md` and Appendix A.
  - **Verification Scripts (Tasks 2 & 3):** Used Gemini to draft `src/04_name_bootstrap.py` (10,000-iteration name-level TOST bootstrap) and `src/05_task3_checks.py` (full-corpus 791-resume token length audit and stratified 70-job mapping sample). Executed both scripts locally in VS Code (`.venv`) and manually inspected all CSV outputs and sampled job descriptions.
  - **Manuscript Revision & Citation Audit (Task 4):** Used Gemini for structural editing, APA 7th Edition formatting alignment, word-budget management (<3,000 words), and bibliographic cross-checking (adding Xiao et al., 2023 for BGE and correcting published venue metadata).
- **Human Verification:** Independently executed all Python scripts locally, audited all 70 sampled job descriptions by hand, verified every statistical figure against `results/tables/`, and reviewed/edited all final prose to ensure accuracy and sole-author voice.

## 2026-11-29 — Final Drafting, Peer-Review Audit & APA 7 Formatting
- **Tools Used:** NotebookLM (Google), Gemini (Google), Microsoft Word Copilot (formatting), Grammarly (spelling check only, if used).
- **Purpose & Scope:**
  - **Manuscript Drafting:** Used NotebookLM grounded strictly in verified CSV tables (`table1`–`table7`), `decision_log.md`, and `output 05_checks.py.rtf` to draft the Method, Results, Discussion, Limitations, Conclusion, and AI Declaration sections in sole-author ("I") voice.
  - **Audit & Visualization:** Used Gemini to write `src/07_create_APAFigures.py` (300-DPI APA 7 figures overlaying name-level 90% TOST CIs), audit all manuscript numbers against the exported CSVs, detect the overwritten `table1_sanity_check.csv` file, and conduct a rubric-based peer review.
  - **Formatting & Proofreading:** Used Word Copilot / manual Word styles to standardize APA 7th Edition layout (Times New Roman 12 pt, double spacing, hanging indents, horizontal-only table borders) and manually corrected all remaining proofreading typos.
- **Human Verification:** Independently re-ran `src/03_analyze_and_plot.py`, `src/04_name_bootstrap.py`, `src/06_designers_sensitivity.py`, and `src/07_create_APAFigures.py` locally and in a fresh GitHub clone, verified every table value and figure against raw CSV outputs, confirmed all 18 references match 1-to-1 with in-text citations, and inspected the final PDF before Platon submission.