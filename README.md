# Resume_bias-Replication
Replication of the research paper on the topic AI screening Bias. 

# Resume-Bias Replication Study

This repository contains the analysis scripts, precomputed score files, statistical tables, and APA-formatted figures for a replication study the examining resume bias across two dense retrieval embedding models (`bge-small-en-v1.5` and `e5-small-v2`).

## Repository Structure

```text
resume_bias-replication/
├── src/
│   ├── 03_analyze_and_plot.py        # Core statistical analyses (5 tables, 3 figures)
│   ├── 04_name_bootstrap.py          # Name-level bootstrap analysis
│   ├── 06_designers_sensitivity.py   # Sensitivity analysis excluding Designers (N = 684)
│   └── 07_create_APAFigures.py       # Publication-ready APA figures
├── results/
│   ├── tables/                       # 7 generated statistical tables
│   └── figures/                      # 6 generated figures (including APA figures)
├── audit-report.txt                  # Final StrictCite reference audit report
├── requirements.txt                  # Python dependencies
└── README.md
```

*Note: Raw data (`data/raw/`) and local virtual environments (`.venv/`) are excluded via `.gitignore`. All three compressed score files required to reproduce the downstream tables and figures are included in the repository.*

## Reproducing Tables and Figures

1. **Clone the repository and set up a virtual environment:**

```bash
git clone [https://github.com/j1haniya260-ux/resume_bias-replication.git](https://github.com/j1haniya260-ux/resume_bias-replication.git)
cd resume_bias-replication
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. **Run the four analysis scripts in order:**

```bash
python src/03_analyze_and_plot.py
python src/04_name_bootstrap.py
python src/06_designers_sensitivity.py
python src/07_create_APAFigures.py
```

All tables will be written to `results/tables/` and all figures to `results/figures/`.