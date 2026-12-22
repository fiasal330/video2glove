# Real Data Validation

Real glove-dataset validation only. No synthetic holdout accuracy is reported.

Protocol:
- Scalers/parameters fit on training split only (no leakage).
- Grouped split by person/session/subject (no same-signer rows across train/test).
- 10 grouped splits with different random group holdouts (seeded).
- Metrics: mean ± std and min/max accuracy across splits.
- Models tried per dataset: nearest centroid, shrinkage LDA (0.05/0.1/0.2), kNN (k=1/3/5); best mean reported.

| dataset | kind | split | groups | classes | samples | runs | best classifier | mean ± std | min / max | >=90% |
|---|---|---|---:|---:|---:|---:|---|---:|---:|:---:|
| ASL_E1_all.csv | e1 | group=group | 25 | 40 | 1000 | 10 | shrinkage_lda | 86.08% ± 1.50% | 83.75% / 88.75% | no |
| static_signs.csv | signbridge_static | group=group | 7 | 24 | 168 | 10 | shrinkage_lda | 65.00% ± 9.45% | 47.92% / 75.00% | no |
| dynamic_signs.csv | signbridge_dynamic | group=group | 22 | 54 | 8345 | 10 | shrinkage_lda | 61.83% ± 9.49% | 43.68% / 75.83% | no |
| normalized_dataset.csv | a3 | group=group | 10 | 29 | 290 | 10 | shrinkage_lda | 97.41% ± 1.93% | 94.83% / 100.00% | yes |

## Notes
- `ASL_E1_all.csv`: ASL-Sensor-Dataglove E1: 25 subjects x 40 gestures, 1500-row segments aggregated to per-segment stats (flex+quat+gyro+accel body/world). Grouped by subject. Tried: shrinkage_lda=86.08%, knn_5=79.75%, knn_3=76.92%, knn_1=76.83%, nearest_centroid=71.17%.
- `static_signs.csv`: SignBridge static: 7 sessions, 24 letters. Aggregated into 100-row windows per session/label; grouped by session_id (no same-session leakage). Tried: shrinkage_lda=65.00%, nearest_centroid=41.67%, knn_5=38.12%, knn_1=37.92%, knn_3=34.17%.
- `dynamic_signs.csv`: SignBridge dynamic: 54 normalized labels, 8345 segments, highly imbalanced sessions (many labels appear in only 1 session). Grouped by session_id; labels absent from a train split are inherently unpredictable. Tried: shrinkage_lda=61.83%, nearest_centroid=36.49%, knn_5=34.89%, knn_3=34.05%, knn_1=33.35%.
- `normalized_dataset.csv`: A3 ArSL: 10 persons x 29 gestures, 100-row segments aggregated to per-segment stats. Grouped by person_id. Tried: shrinkage_lda=97.41%, knn_1=90.86%, knn_3=86.90%, knn_5=86.38%, nearest_centroid=83.28%.

## Command

```bash
python validate.py --all --runs 10 --seed 0 \
  --json-out output/validation_results.json --md-out output/REAL_VALIDATION.md
```
