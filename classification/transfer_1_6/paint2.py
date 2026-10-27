import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, precision_recall_curve

def plot_advanced_metrics(asset_path, save_path='/root/autodl-tmp/classification_metrics_report.png'):
    # 1. 安全加载绘图素材 (兼容 PyTorch 2.6+)
    data = torch.load(asset_path, weights_only=False)
    
    targets = np.array(data['all_labels'])
    probs = np.array(data['all_probs'])
    preds = np.array(data['all_preds'])
    
    # 2. 计算全局与类别的指标
    acc = accuracy_score(targets, preds)
    # 获取两类的 precision, recall, f1-score
    precision, recall, f1, _ = precision_recall_fscore_support(targets, preds, average=None)
    
    print("="*50)
    print(f"📊 全局准确率 (Accuracy): {acc:.4f}")
    print(f"🔴 异常类 (Abnormal, 0): Precision={precision[0]:.4f}, Recall={recall[0]:.4f}, F1={f1[0]:.4f}")
    print(f"🔵 正常类 (Normal, 1):   Precision={precision[1]:.4f}, Recall={recall[1]:.4f}, F1={f1[1]:.4f}")
    print("="*50)

    # 3. 开始绘图
    plt.figure(figsize=(15, 6))
    sns.set_theme(style="whitegrid") # 设置美观的背景网格
    
    # --- 图 1: 各类别核心分类指标对比柱状图 ---
    plt.subplot(1, 2, 1)
    metrics_names = ['Precision', 'Recall', 'F1-Score']
    x = np.arange(len(metrics_names))
    width = 0.35  # 柱子宽度
    
    # 绘制异常类与正常类对比柱状图
    plt.bar(x - width/2, [precision[0], recall[0], f1[0]], width, label='Abnormal (0)', color='#e74c3c', alpha=0.85)
    plt.bar(x + width/2, [precision[1], recall[1], f1[1]], width, label='Normal (1)', color='#3498db', alpha=0.85)
    
    # 画一条全局 Accuracy 的参考虚线
    plt.axhline(y=acc, color='gray', linestyle='--', linewidth=1.5, label=f'Overall Accuracy ({acc:.3f})')
    
    plt.ylabel('Score', fontsize=12)
    plt.title('Classification Metrics by Category', fontsize=14, fontweight='bold', pad=15)
    plt.xticks(x, metrics_names, fontsize=11)
    plt.ylim(0, 1.05)
    plt.legend(loc='lower right', frameon=True)
    
    # 在柱状图顶部标注具体数值
    for i in range(len(metrics_names)):
        plt.text(i - width/2, [precision[0], recall[0], f1[0]][i] + 0.01, f'{[precision[0], recall[0], f1[0]][i]:.3f}', ha='center', va='bottom', fontsize=9)
        plt.text(i + width/2, [precision[1], recall[1], f1[1]][i] + 0.01, f'{[precision[1], recall[1], f1[1]][i]:.3f}', ha='center', va='bottom', fontsize=9)

    # --- 图 2: 决策阈值变化对指标的影响曲线 (医学模型决策核心) ---
    plt.subplot(1, 2, 2)
    # 利用 sklearn 计算不同决策阈值下的 P, R 变化
    p_curve, r_curve, thresholds = precision_recall_curve(targets, probs)
    
    # 计算每一个阈值对应的 F1-Score
    # 避免分母为0
    f1_curve = 2 * (p_curve * r_curve) / (p_curve + r_curve + 1e-8)
    
    # 注意：precision_recall_curve 返回的 p, r 比 thresholds 多一个元素，绘图时需对应
    plt.plot(thresholds, p_curve[:-1], label='Precision', color='#2ecc71', lw=2.5)
    plt.plot(thresholds, r_curve[:-1], label='Recall (Sensitivity)', color='#9b59b6', lw=2.5)
    plt.plot(thresholds, f1_curve[:-1], label='F1-Score', color='#f39c12', lw=2.5)
    
    # 寻找最佳 F1 对应的阈值点并标记
    best_idx = np.argmax(f1_curve[:-1])
    best_thresh = thresholds[best_idx]
    best_f1 = f1_curve[best_idx]
    plt.axvline(x=best_thresh, color='red', linestyle=':', alpha=0.7)
    plt.plot(best_thresh, best_f1, 'ro', label=f'Max F1 Point (Thresh={best_thresh:.2f})')
    
    plt.xlabel('Classification Threshold (Probability)', fontsize=12)
    plt.ylabel('Metric Score', fontsize=12)
    plt.title('Metrics Response to Decision Threshold', fontsize=14, fontweight='bold', pad=15)
    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.legend(loc='lower left', frameon=True)

    # 4. 保存与展示
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()
    print(f"✅ 指标多维度分析图已成功保存至: {save_path}")

if __name__ == "__main__":
    plot_advanced_metrics('D:\桌面\project\26project\代码 成果\版本迭代\分类\1.6迁移学习\plot_assets_cls.pth')