# Classification figures

Concise English classification figures:

- `confusion_matrix`: integer counts; rows are true labels and columns are predicted labels.
- `roc_auc`: three one-vs-rest ROC curves, with each class AUC in the legend.
- `overall_metrics`: test accuracy, balanced accuracy, macro F1 and macro OVR AUC.
- `class_counts`: total and correctly classified patients in each test class.
- `class_performance`: test precision, recall and F1-score for each class.
- `validation_comparison`: confirmed-label and expanded-label strategies on the same validation set; error bars show sample standard deviations across seeds 42, 2026 and 3407.

The first five figures use the frozen 42-patient independent test set. The strategy comparison uses the separate 42-patient validation set. Each figure is supplied as a 600-dpi PNG and vector PDF/SVG. Counts and scores are unchanged from the saved results.

Recreate from the `classification/three_class` directory:

```bash
python plot_paper_figures.py
```

The single script `plot_paper_figures.py` reads the aggregate CSVs in `reports/plot_data`. It validates counts, class metrics, overall metrics and ROC AUC before drawing. Only NumPy and Matplotlib are required. `--data-dir` and `--output` can select other directories.
