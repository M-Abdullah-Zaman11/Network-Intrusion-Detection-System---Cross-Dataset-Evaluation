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
report/        final report
COMMON_SCHEMA.md   the feature contract between both datasets
```

## Setup
```bash
pip install -r requirements.txt
```
Then download the datasets as described in `data/README.md`.

## Who owns what
| Area | Owner |
|------|-------|
| CIC-IDS2017: EDA, cleaning (`src/clean_cic.py`), within-dataset experiment, CIC -> UNSW | M. Abdullah (22L7545) |
| UNSW-NB15: EDA, cleaning (`src/clean_unsw.py`), within-dataset experiment, UNSW -> CIC | Mehrab Sohail (22L7513) |
| `src/models.py` | M. Abdullah |
| `src/evaluate.py` | Mehrab Sohail |

## Reproducing results
From the repo root, after downloading the datasets (see `data/README.md`):
```bash
python src/clean_cic.py                  # -> data/processed/cic_common.csv
python src/clean_unsw.py                 # -> data/processed/unsw_common.csv
python src/experiments.py --source cic   # CIC within-dataset + CIC -> UNSW   (results/metrics_cic_source.csv)
python src/experiments.py --source unsw  # UNSW within-dataset + UNSW -> CIC  (results/metrics_unsw_source.csv)
```
The EDA notebooks in `notebooks/` show the data exploration and cleaning summaries.
Experiment details are in `COMMON_SCHEMA.md`.
