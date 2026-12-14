"""Plot concise English confusion-matrix and three-class ROC figures.

Uses the saved aggregate CSVs; no retraining or patient identifiers are needed.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


NAMES = {'正常': 'Normal', '骨量减少': 'Osteopenia', '骨质疏松': 'Osteoporosis'}
BASE = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def save(fig, output, name):
    for extension in ('png', 'svg', 'pdf'):
        fig.savefig(output / f'{name}.{extension}', dpi=600, bbox_inches='tight', pad_inches=.06)
    plt.close(fig)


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
    labels = list(NAMES)
    rows = read_csv(data_dir / '独立测试_混淆矩阵数据.csv')
    if [row['真实类别'] for row in rows] != labels:
        raise ValueError('Unexpected confusion-matrix class order.')
    matrix = np.array([[int(row[label]) for label in labels] for row in rows])
    if matrix.shape != (3, 3) or (matrix < 0).any() or matrix.sum() == 0:
        raise ValueError('Invalid three-class confusion matrix.')

    # Integer counts only, in the same simple blue style as the reference.
    fig, ax = plt.subplots(figsize=(6.4, 5.2), layout='constrained')
    im = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=int(matrix.max()))
    ax.set(title='Confusion Matrix', xlabel='Predicted Label', ylabel='True Label',
           xticks=np.arange(3), yticks=np.arange(3),
           xticklabels=list(NAMES.values()), yticklabels=list(NAMES.values()))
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

    roc_rows = read_csv(data_dir / '独立测试_ROC绘图点.csv')
    class_metrics = read_csv(data_dir / '独立测试_各类别指标.csv')
    saved_auc = {row['类别']: float(row['auc_ovr']) for row in class_metrics}
    fig, ax = plt.subplots(figsize=(6.4, 4.8), layout='constrained')
    aucs = {}
    for label, color in zip(labels, ('#1f77b4', '#ff7f0e', '#2ca02c')):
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
        aucs[NAMES[label]] = score
        ax.plot(x, y, color=color, label=f'{NAMES[label]} (AUC = {score:.3f})')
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
    summary = {
        'patients': int(matrix.sum()), 'class_order': list(NAMES.values()),
        'confusion_matrix': matrix.tolist(), 'class_auc_ovr': aucs,
        'macro_auc_ovr': float(np.mean(list(aucs.values()))),
        'source': 'Frozen independent test aggregate CSVs',
        'formats': ['600-dpi PNG', 'SVG', 'PDF'],
    }
    (output / 'plot_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=BASE / 'reports' / 'figures_zh')
    parser.add_argument('--output', type=Path, default=BASE / 'reports' / 'figures_paper')
    args = parser.parse_args()
    plot(args.data_dir, args.output)
