from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score, roc_curve, auc)
from .common import write_json

PLOT_NAMES = ['Normal', 'Osteopenia', 'Osteoporosis']


def summarize(labels, probabilities, classes):
    labels, probabilities = np.asarray(labels, dtype=int), np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(labels), len(classes)) or not np.isfinite(probabilities).all():
        raise ValueError('Invalid prediction array.')
    if len(labels) == 0 or set(labels) != set(range(len(classes))):
        raise ValueError('Evaluation split must contain every class.')
    predictions = probabilities.argmax(1)
    return {'patients': len(labels), 'accuracy': float(accuracy_score(labels, predictions)),
            'balanced_accuracy': float(balanced_accuracy_score(labels, predictions)),
            'macro_f1': float(f1_score(labels, predictions, average='macro', zero_division=0)),
            'auc_macro_ovr': float(roc_auc_score(labels, probabilities, multi_class='ovr', average='macro', labels=list(range(len(classes))))),
            'confusion_matrix': confusion_matrix(labels, predictions, labels=list(range(len(classes)))).tolist(),
            'classification_report': classification_report(labels, predictions, labels=list(range(len(classes))),
                                                           target_names=classes, output_dict=True, zero_division=0)}


def save_predictions(path, ids, labels, probabilities, classes):
    probabilities = np.asarray(probabilities)
    frame = pd.DataFrame({'patient_id': ids, 'true_label': labels,
                          'predicted_label': probabilities.argmax(1)})
    for i, name in enumerate(classes):
        frame[f'prob_{i}'] = probabilities[:, i]
    frame['true_class'] = [classes[int(i)] for i in labels]
    frame['predicted_class'] = [classes[int(i)] for i in frame.predicted_label]
    frame.to_csv(path, index=False, encoding='utf-8-sig')


def plot_evaluation(directory, labels, probabilities, metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory = Path(directory)
    matrix = np.asarray(metrics['confusion_matrix'])
    fig, axis = plt.subplots(figsize=(6, 5))
    im = axis.imshow(matrix, cmap='Blues')
    fig.colorbar(im, ax=axis)
    for i in range(3):
        for j in range(3):
            axis.text(j, i, str(matrix[i, j]), ha='center', va='center',
                      color='white' if matrix[i, j] > matrix.max() / 2 else 'black')
    axis.set(xticks=range(3), yticks=range(3), xticklabels=PLOT_NAMES, yticklabels=PLOT_NAMES,
             xlabel='Predicted class', ylabel='True class', title='Three-class confusion matrix')
    fig.tight_layout()
    fig.savefig(directory / 'confusion_matrix.png', dpi=180)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(6, 5))
    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    for i, name in enumerate(PLOT_NAMES):
        fpr, tpr, _ = roc_curve((labels == i).astype(int), probabilities[:, i])
        axis.plot(fpr, tpr, label=f'{name} vs rest (AUC={auc(fpr,tpr):.3f})')
    axis.plot([0, 1], [0, 1], '--', color='gray')
    axis.set(xlabel='False positive rate', ylabel='True positive rate', title='One-vs-rest ROC', xlim=(0, 1), ylim=(0, 1.02))
    axis.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(directory / 'roc_ovr.png', dpi=180)
    plt.close(fig)


def plot_history(history, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    epochs = [row['epoch'] for row in history]
    axes[0].plot(epochs, [r['train_loss'] for r in history], label='Train weighted CE')
    axes[0].plot(epochs, [r['val_loss'] for r in history], label='Validation CE')
    axes[0].set(xlabel='Epoch', ylabel='Loss', title='Loss history')
    axes[1].plot(epochs, [r['balanced_accuracy'] for r in history], label='Validation balanced accuracy')
    axes[1].plot(epochs, [r['macro_f1'] for r in history], label='Validation macro F1')
    axes[1].set(xlabel='Epoch', ylabel='Score', title='Validation metrics')
    for axis in axes:
        axis.legend()
        axis.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
