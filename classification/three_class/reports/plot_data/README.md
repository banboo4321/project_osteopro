# Aggregate plotting data

These tables preserve the frozen evaluation results. They contain no patient identifiers.

| File | Content |
| --- | --- |
| `confusion_matrix.csv` | Independent-test counts; rows are true classes. |
| `roc_points.csv` | Saved one-vs-rest false-positive and true-positive rates. |
| `class_metrics.csv` | Test support, correct counts, precision, recall, F1 and AUC. |
| `overall_metrics.csv` | Accuracy, balanced accuracy, macro F1 and macro OVR AUC. |
| `validation_comparison.csv` | Strategy means and sample standard deviations for three paired seeds. |
| `provenance.json` | Original result checksums, selected checkpoint and recomputed metric checks. |

The independent test set has 42 patients: 28 Normal, 9 Osteopenia and 5 Osteoporosis. The paired strategy comparison uses a separate 42-patient validation set. The selected checkpoint remains confirmed-label training, seed 3407, epoch 37.
