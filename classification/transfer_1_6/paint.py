import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix, classification_report

def plot_classification_results(asset_path):
    # 加载素材
    data = torch.load(asset_path, weights_only=False)
    targets = np.array(data['all_labels'])
    probs = np.array(data['all_probs'])
    preds = np.array(data['all_preds'])
    history = data['histories'][0]

    plt.figure(figsize=(16, 12))

    # --- 1. ROC 曲线 ---
    plt.subplot(2, 2, 1)
    fpr, tpr, _ = roc_curve(targets, probs)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color='#ff7f0e', lw=3, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1-Specificity)')
    plt.ylabel('True Positive Rate (Sensitivity)')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)

    # --- 2. 混淆矩阵 ---
    plt.subplot(2, 2, 2)
    cm = confusion_matrix(targets, preds)
    # 标注类别名称，假设 0:异常(减少/疏松), 1:正常
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Abnormal', 'Normal'], yticklabels=['Abnormal', 'Normal'])
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')

    # --- 3. 训练 & 验证 Loss 曲线 ---
    plt.subplot(2, 2, 3)
    plt.plot(history['train_loss'], label='Train Loss', lw=2)
    plt.plot(history['val_loss'], label='Val Loss', lw=2)
    plt.title('Model Loss Progress')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(alpha=0.3)

    # --- 4. 预测概率分布图 (医学论文亮点：展示模型区分度) ---
    plt.subplot(2, 2, 4)
    sns.histplot(probs[targets == 1], color="blue", label="Normal", kde=True, stat="density", alpha=0.5)
    sns.histplot(probs[targets == 0], color="red", label="Abnormal", kde=True, stat="density", alpha=0.5)
    plt.title('Probability Distribution by Class')
    plt.xlabel('Predicted Probability of Being Normal')
    plt.ylabel('Density')
    plt.legend()

    plt.tight_layout()
    save_path = '/root/autodl-tmp/classification_results.png'
    plt.savefig(save_path, dpi=300)
    plt.show()
    print(f"✅ 图表已保存至: {save_path}")

    # 额外打印详细指标
    print("\nDetailed Classification Report:")
    print(classification_report(targets, preds, target_names=['Abnormal', 'Normal']))

if __name__ == "__main__":
    plot_classification_results('/root/autodl-tmp/plot_assets_cls.pth')