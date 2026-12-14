"""Plot six concise English classification evaluation figures.

Uses the saved aggregate CSVs; no retraining or patient identifiers are needed.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


CLASSES = ['Normal', 'Osteopenia', 'Osteoporosis']
METRICS = ['accuracy', 'balanced_accuracy', 'macro_f1', 'auc_macro_ovr']
METRIC_LABELS = ['Accuracy', 'Balanced\naccuracy', 'Macro F1', 'Macro AUC']
COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c']
BASE = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def save(fig, output, name):
    for extension in ('png', 'svg', 'pdf'):
        path = output / f'{name}.{extension}'
        fig.savefig(path, dpi=600, bbox_inches='tight', pad_inches=.06)
        if extension == 'svg':
            path.write_text('\n'.join(line.rstrip() for line in path.read_text(encoding='utf-8').splitlines()) + '\n', encoding='utf-8')
    plt.close(fig)


def bar_axes(ax, title, ylabel='Score', maximum=1.):
    ax.set(title=title, ylabel=ylabel, ylim=(0, maximum))
    ax.grid(axis='y', color='#dddddd', linewidth=.6, alpha=.6)
    ax.set_axisbelow(True)
    if ylabel == 'Score':
        ax.set_yticks(np.linspace(0, 1, 6))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))


def plot(data_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcdefaults()
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 9,
        'axes.titlesize': 11, 'axes.labelsize': 9,
        'axes.linewidth': .8, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'legend.fontsize': 8, 'lines.linewidth': 1.7,
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'savefig.facecolor': 'white', 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'svg.fonttype': 'path',
    })
    rows = read_csv(data_dir / 'confusion_matrix.csv')
    if [row['true_class'] for row in rows] != CLASSES:
        raise ValueError('Unexpected confusion-matrix class order.')
    matrix = np.array([[int(row[label]) for label in CLASSES] for row in rows])
    if matrix.shape != (3, 3) or (matrix < 0).any() or matrix.sum() == 0:
        raise ValueError('Invalid three-class confusion matrix.')

    # Integer counts only, in the same simple blue style as the reference.
    fig, ax = plt.subplots(figsize=(6.4, 5.2), layout='constrained')
    im = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=int(matrix.max()))
    ax.set(title='Confusion Matrix', xlabel='Predicted Label', ylabel='True Label',
           xticks=np.arange(3), yticks=np.arange(3),
           xticklabels=CLASSES, yticklabels=CLASSES)
    ax.tick_params(axis='both', length=0, pad=6)
    ax.tick_params(axis='y', labelrotation=90)
    for tick in ax.get_yticklabels():
        tick.set_verticalalignment('center')
    for spine in ax.spines.values():
        spine.set_visible(False)
    for row in range(3):
        for col in range(3):
            ax.text(col, row, str(matrix[row, col]), ha='center', va='center',
                    fontsize=10, color='white' if matrix[row, col] > matrix.max() / 2 else '#222222')
    colorbar = fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
    colorbar.locator = MaxNLocator(nbins=6, integer=True)
    colorbar.update_ticks()
    colorbar.outline.set_visible(False)
    save(fig, output, 'confusion_matrix')

    roc_rows = read_csv(data_dir / 'roc_points.csv')
    class_metrics = read_csv(data_dir / 'class_metrics.csv')
    if [row['class_name'] for row in class_metrics] != CLASSES:
        raise ValueError('Unexpected class-metrics order.')
    saved_auc = {row['class_name']: float(row['auc_ovr']) for row in class_metrics}
    fig, ax = plt.subplots(figsize=(6.4, 4.8), layout='constrained')
    aucs = {}
    for label, color in zip(CLASSES, COLORS):
        points = [row for row in roc_rows if row['class_name'] == label]
        x = np.array([float(row['fpr']) for row in points])
        y = np.array([float(row['tpr']) for row in points])
        if (len(x) < 2 or not np.isfinite(x).all() or not np.isfinite(y).all()
                or np.any(np.diff(x) < 0) or np.any(np.diff(y) < 0)
                or np.any(x < 0) or np.any(x > 1) or np.any(y < 0) or np.any(y > 1)
                or (x[0], y[0], x[-1], y[-1]) != (0., 0., 1., 1.)):
            raise ValueError(f'Invalid ROC points for {label}.')
        score = float(np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2))
        if not np.isclose(score, saved_auc[label], atol=1e-12, rtol=0):
            raise ValueError(f'ROC AUC disagrees with saved metrics for {label}.')
        aucs[label] = score
        ax.plot(x, y, color=color, label=f'{label} (AUC = {score:.3f})')
    ax.plot([0, 1], [0, 1], '--', color='navy', linewidth=1.3)
    ax.set(title='Receiver Operating Characteristic',
           xlabel='False Positive Rate (1-Specificity)',
           ylabel='True Positive Rate (Sensitivity)',
           xlim=(0, 1), ylim=(0, 1.05),
           xticks=np.linspace(0, 1, 6), yticks=np.linspace(0, 1, 6))
    ax.grid(True, color='#dddddd', linewidth=.6, alpha=.6)
    ax.set_axisbelow(True)
    ax.legend(loc='lower right', frameon=True, fancybox=False,
              edgecolor='#cccccc', framealpha=1)
    save(fig, output, 'roc_auc')

    # Validate the bar heights against counts and the saved final-test metrics.
    support = matrix.sum(axis=1)
    correct = matrix.diagonal()
    if (support == 0).any():
        raise ValueError('Each class must contain test patients.')
    precision = np.divide(correct, matrix.sum(axis=0),
                          out=np.zeros(3, dtype=float), where=matrix.sum(axis=0) > 0)
    recall = correct / support
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(3, dtype=float), where=precision + recall > 0)
    for index, row in enumerate(class_metrics):
        if int(row['support']) != support[index] or int(row['correct']) != correct[index]:
            raise ValueError('Class counts disagree with the confusion matrix.')
        for key, values in [('precision', precision), ('recall', recall), ('f1', f1)]:
            if not np.isclose(float(row[key]), values[index], atol=1e-12, rtol=0):
                raise ValueError(f'Class {key} disagrees with the confusion matrix.')
    overall = dict(accuracy=float(correct.sum() / support.sum()),
                   balanced_accuracy=float(recall.mean()), macro_f1=float(f1.mean()),
                   auc_macro_ovr=float(np.mean(list(aucs.values()))))
    saved_overall = read_csv(data_dir / 'overall_metrics.csv')
    if [row['metric'] for row in saved_overall] != METRICS:
        raise ValueError('Unexpected overall-metrics order.')
    for row in saved_overall:
        if (int(row['patients']) != matrix.sum()
                or not np.isclose(float(row['value']), overall[row['metric']], atol=1e-12, rtol=0)):
            raise ValueError('Overall metrics disagree with the saved test results.')

    fig, ax = plt.subplots(figsize=(6.4, 4.8), layout='constrained')
    ax.bar(np.arange(4), [overall[key] for key in METRICS], width=.6, color=COLORS[0])
    ax.set_xticks(np.arange(4), METRIC_LABELS)
    bar_axes(ax, 'Overall Performance')
    save(fig, output, 'overall_metrics')

    fig, ax = plt.subplots(figsize=(6.4, 4.8), layout='constrained')
    x, width = np.arange(3), .34
    ax.bar(x - width / 2, support, width, color='#b8c4ce', label='Total')
    ax.bar(x + width / 2, correct, width, color=COLORS[0], label='Correct')
    ax.set_xticks(x, CLASSES)
    bar_axes(ax, 'Class Counts',
             ylabel='Number of Patients', maximum=float(support.max() * 1.2))
    ax.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='#cccccc')
    save(fig, output, 'class_counts')

    fig, ax = plt.subplots(figsize=(6.4, 4.8), layout='constrained')
    width = .24
    for offset, values, name, color in zip((-1, 0, 1), (precision, recall, f1),
                                         ('Precision', 'Recall', 'F1-score'), COLORS):
        ax.bar(x + offset * width, values, width, color=color, label=name)
    ax.set_xticks(x, CLASSES)
    bar_axes(ax, 'Per-Class Performance', maximum=1.15)
    ax.legend(loc='upper center', ncol=3, frameon=True, fancybox=False, edgecolor='#cccccc')
    save(fig, output, 'class_performance')

    validation_rows = read_csv(data_dir / 'validation_comparison.csv')
    validation = {(row['strategy'], row['metric']): row for row in validation_rows}
    if len(validation) != 8:
        raise ValueError('Expected four validation metrics for two strategies.')
    fig, ax = plt.subplots(figsize=(6.4, 4.8), layout='constrained')
    x, width = np.arange(4), .34
    validation_summary = {}
    for offset, strategy, name, color in [(-.5, 'clean', 'Confirmed labels', COLORS[0]),
                                          (.5, 'all_train', 'Expanded labels', '#b8c4ce')]:
        values, deviations = [], []
        for metric in METRICS:
            row = validation[strategy, metric]
            value, deviation = float(row['mean']), float(row['sample_std'])
            if not (np.isfinite(value) and 0 <= value <= 1 and np.isfinite(deviation) and deviation >= 0):
                raise ValueError('Invalid validation mean or standard deviation.')
            values.append(value)
            deviations.append(deviation)
        ax.bar(x + offset * width, values, width, yerr=deviations, color=color,
               label=name, capsize=3, error_kw={'elinewidth': .8, 'capthick': .8})
        validation_summary[strategy] = dict(zip(METRICS, values))
    ax.set_xticks(x, METRIC_LABELS)
    bar_axes(ax, 'Validation Performance', maximum=1.15)
    ax.legend(loc='upper center', ncol=2, frameon=True, fancybox=False, edgecolor='#cccccc')
    save(fig, output, 'validation_comparison')

    summary = {
        'patients': int(matrix.sum()), 'class_order': CLASSES,
        'confusion_matrix': matrix.tolist(), 'class_auc_ovr': aucs,
        'macro_auc_ovr': float(np.mean(list(aucs.values()))),
        'test_metrics': overall, 'validation_means': validation_summary,
        'source': 'Frozen independent test results and paired validation aggregates',
        'source_files_sha256': {file.name: hashlib.sha256(file.read_bytes()).hexdigest()
                                for file in sorted(data_dir.glob('*.csv'))},
        'figures': ['confusion_matrix', 'roc_auc', 'overall_metrics', 'class_counts',
                    'class_performance', 'validation_comparison'],
        'formats': ['600-dpi PNG', 'SVG', 'PDF'],
    }
    (output / 'plot_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=BASE / 'reports' / 'plot_data')
    parser.add_argument('--output', type=Path, default=BASE / 'reports' / 'figures_paper')
    args = parser.parse_args()
    plot(args.data_dir, args.output)
