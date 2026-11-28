# Common schema (contract between the two datasets)

Both cleaning scripts must output a CSV with **exactly** these columns, in this order.
This is what makes the cross-dataset experiments possible without either side waiting on the other.

> STATUS: DRAFT. Column names on the right were written from the dataset documentation.
> Verify them against the real files during EDA (steps 3 and 4) and fix this table if needed.

| Common name     | UNSW-NB15 column | CIC-IDS2017 column            | Note                                   |
|-----------------|------------------|-------------------------------|----------------------------------------|
| `duration_s`    | `dur`            | `Flow Duration`               | CIC is in microseconds: divide by 1e6  |
| `fwd_pkts`      | `spkts`          | `Total Fwd Packets`           | source->dest vs forward: close enough  |
| `bwd_pkts`      | `dpkts`          | `Total Backward Packets`      |                                        |
| `fwd_bytes`     | `sbytes`         | `Total Length of Fwd Packets` |                                        |
| `bwd_bytes`     | `dbytes`         | `Total Length of Bwd Packets` |                                        |
| `fwd_pkt_mean`  | `smean`          | `Fwd Packet Length Mean`      |                                        |
| `bwd_pkt_mean`  | `dmean`          | `Bwd Packet Length Mean`      |                                        |
| `label`         | `label`          | `Label`                       | 0 = benign, 1 = attack                 |

## Derived features (computed identically in both scripts)
- `bytes_per_s`  = (fwd_bytes + bwd_bytes) / duration_s   (0 if duration_s == 0)
- `pkts_per_s`   = (fwd_pkts + bwd_pkts) / duration_s     (0 if duration_s == 0)
- `byte_ratio`   = fwd_bytes / (bwd_bytes + 1)

## Cleaning rules
- Strip whitespace from column names (CIC has leading spaces).
- Replace +/-inf with NaN, then drop rows with NaN in the common features.
- Drop rows with a negative value in any base feature (CIC has negative durations/lengths).
- Drop exact duplicate rows (after selecting the common columns).
- Drop identifiers and `attack_cat` (UNSW) so the label cannot leak.
- Binary label: CIC `BENIGN` -> 0, everything else -> 1.
- UNSW: the official training-set and testing-set CSVs are merged into ONE pool (read with
  `utf-8-sig` because of a hidden BOM). Each experiment makes its own stratified split.
- Rows whose base features appear with both labels after de-duplication are kept but reported
  (`ambiguous_rows`), since only 7 base features remain.

## Known semantic differences (discuss in the report)
- CIC byte/length features count payload only; UNSW `sbytes`/`dbytes`/`smean`/`dmean` come from
  Argus/Bro and are expected to include header bytes, so absolute sizes are not identical.
- UNSW source/destination vs CIC forward/backward are similar but not identical definitions.

## Experiment protocol (both sides follow it)
- `random_state = 42` everywhere.
- Within-dataset: stratified 80/20 train/test split.
- Scaler (StandardScaler) is fitted on the TRAINING data only, then applied to test data.
- Cross-dataset: fit scaler and model on the source dataset only; apply to the target dataset unchanged.
  No tuning on target data.
- SVM is trained on a stratified subsample of the training set (size to be set in `src/models.py`).
- Metrics: accuracy, precision, recall, F1, false positive rate, confusion matrix.
