# Network Intrusion Detection System: Cross-Dataset Evaluation

Course: Information Security (BS Data Science, BSE-7B)

A machine-learning Network Intrusion Detection System (NIDS) that classifies network flows as
benign or malicious, with the main emphasis on **cross-dataset evaluation**: train on one dataset,
test on another without retraining, and compare against within-dataset performance.

- Datasets: CIC-IDS2017 and UNSW-NB15
- Models: Random Forest, Logistic Regression, SVM
- Metrics: accuracy, precision, recall, F1, false positive rate, confusion matrix
- Experiments: (1) within-dataset, (2) cross-dataset in both directions

## Project structure
```
data/          datasets (NOT in git; see data/README.md)
notebooks/     EDA, cleaning, experiments
src/           reusable code (schema, cleaning scripts, models, evaluation)
results/       metrics tables and figures
report/        final report (main.tex in the FAST FYP template, fypbib.bib, Figures/)
tests/         unit tests (python tests/test_core.py)
COMMON_SCHEMA.md   the feature contract between both datasets
```

## Setup
```bash
pip install -r requirements.txt
```
Then download the datasets as described in `data/README.md`.

## Who owns what
Ownership as recorded in the commit history.

| Area | Owner |
|------|-------|
| Skeleton, `COMMON_SCHEMA.md`, `src/schema.py`, experiment protocol | M. Abdullah (22L7545); reviewed by Mehrab Sohail |
| CIC-IDS2017: EDA, cleaning (`src/clean_cic.py`), within-dataset experiment, CIC -> UNSW | M. Abdullah |
| `src/models.py`, `src/experiments.py`, `src/analysis.py` (comparison, shift, CIC -> UNSW per-attack), results notebook | M. Abdullah |
| Unit tests (`tests/`), diagram script, final report (`report/`) | M. Abdullah; reviewed by Mehrab Sohail |
| UNSW-NB15: EDA, cleaning (`src/clean_unsw.py`), within-dataset experiment, UNSW -> CIC | Mehrab Sohail (22L7513) |
| `src/evaluate.py` (metrics, confusion matrices) | Mehrab Sohail |
| UNSW -> CIC per-attack analysis | Mehrab Sohail |

## Reproducing results
From the repo root, after downloading the datasets (see `data/README.md`):
```bash
python src/clean_cic.py                  # -> data/processed/cic_common.csv
python src/clean_unsw.py                 # -> data/processed/unsw_common.csv
python src/experiments.py --source cic   # CIC within-dataset + CIC -> UNSW   (results/metrics_cic_source.csv)
python src/experiments.py --source unsw  # UNSW within-dataset + UNSW -> CIC  (results/metrics_unsw_source.csv)
python src/analysis.py compare           # within vs cross summary + figure
python src/analysis.py shift             # KS feature-shift tables + figures
python src/analysis.py per-attack --source cic
python src/analysis.py per-attack --source unsw
python src/make_diagrams.py              # architecture/protocol figures for the report
```
Run the unit tests with `python tests/test_core.py` (9 tests).
The EDA notebooks in `notebooks/` show the data exploration and cleaning summaries.
Experiment details are in `COMMON_SCHEMA.md`.

## Final report
`report/main.tex` follows the FAST-NUCES template (`FastFyp.cls`). Put the `report` folder next to the
template's `FastFyp.cls` and logo images, then run `pdflatex main`, `bibtex main`, `pdflatex main` twice.
Chapters 6 (architecture), 8 (how to run) and 9 (results and security analysis) cover the course deliverables.
