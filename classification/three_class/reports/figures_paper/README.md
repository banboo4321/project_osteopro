# Classification figures

Concise English figures from the frozen 42-patient independent test set:

- `confusion_matrix`: integer counts; rows are true labels and columns are predicted labels.
- `roc_auc`: three one-vs-rest ROC curves, with each class AUC in the legend.

Each figure is supplied as a 600-dpi PNG and vector PDF/SVG. Titles, labels and legends are in English. Counts and ROC points are unchanged from the saved test results.

Recreate from the `classification/three_class` directory:

```bash
python plot_paper_figures.py
```

The script reads the aggregate CSVs in `reports/figures_zh` and verifies each plotted AUC against the saved class metrics. `--data-dir` and `--output` can select other directories.
