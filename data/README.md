# Data folder (not tracked by git)

Datasets are too large for GitHub. Download them yourself and place them as below.

## CIC-IDS2017  ->  data/raw/cic/
- Official page: https://www.unb.ca/cic/datasets/ids-2017.html
- Download `MachineLearningCSV.zip` and unzip the 8 daily CSV files into `data/raw/cic/`.

## UNSW-NB15  ->  data/raw/unsw/
- Official page: https://research.unsw.edu.au/projects/unsw-nb15-dataset
- Download the CSV files and place these in `data/raw/unsw/`:
  - `UNSW_NB15_training-set.csv`
  - `UNSW_NB15_testing-set.csv`
  - `UNSW-NB15_features.csv` (feature descriptions)

## Cleaned output  ->  data/processed/
Created by `src/clean_cic.py` and `src/clean_unsw.py`:
- `cic_common.csv`
- `unsw_common.csv`
