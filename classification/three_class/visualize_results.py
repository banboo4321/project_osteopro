"""Render aggregate figures from one frozen model's saved test probabilities.

Patient identifiers are never copied into figure data or public outputs.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator, PercentFormatter
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support, roc_curve, auc)

CLASSES = ['正常', '骨量减少', '骨质疏松']
COLORS = ['#2764A5', '#159A93', '#E69635']
BLUE, TEAL, GRAY = '#2764A5', '#159A93', '#687788'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configure_font(font_path=None):
    candidates = [font_path] if font_path else []
    candidates += [r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\simhei.ttf',
                   '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']
    for name in candidates:
        if name and Path(name).is_file():
            font_manager.fontManager.addfont(name)
            family = font_manager.FontProperties(fname=name).get_name()
            break
    else:
        raise RuntimeError('Provide --font pointing to a Chinese-capable TTF/TTC font.')
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': [family, 'DejaVu Sans'],
                         'axes.unicode_minus': False, 'font.size': 11, 'axes.titlesize': 15,
                         'axes.labelsize': 12, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.labelcolor': '#263443', 'xtick.color': '#465666', 'ytick.color': '#465666',
                         'text.color': '#263443', 'figure.facecolor': 'white', 'axes.facecolor': 'white',
                         'savefig.facecolor': 'white', 'svg.fonttype': 'path'})
    return family


def title(fig, headline, subtitle):
    fig.suptitle(headline, x=.5, y=.975, fontsize=17, fontweight='bold')
    fig.text(.5, .919, subtitle, ha='center', fontsize=10.5, color=GRAY)


def save(fig, folder, stem):
    fig.savefig(folder / (stem + '.png'), dpi=300, bbox_inches='tight')
    fig.savefig(folder / (stem + '.svg'), bbox_inches='tight')
    plt.close(fig)


def csv_write(path, rows, columns):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def render(predictions_path, metrics_path, suite_path, output, font_path=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    family = configure_font(font_path)
    metrics = json.loads(Path(metrics_path).read_text(encoding='utf-8-sig'))
    suite = json.loads(Path(suite_path).read_text(encoding='utf-8-sig'))
    with Path(predictions_path).open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    labels = np.asarray([int(row['true_label']) for row in rows])
    probabilities = np.asarray([[float(row[f'prob_{i}']) for i in range(3)] for row in rows])
    predicted = probabilities.argmax(axis=1)
    if probabilities.shape != (len(labels), 3) or not np.isfinite(probabilities).all():
        raise ValueError('Invalid three-class probability table.')
    if not np.allclose(probabilities.sum(1), 1., atol=1e-6):
        raise ValueError('Class probabilities do not sum to one.')
    if not np.array_equal(predicted, [int(row['predicted_label']) for row in rows]):
        raise ValueError('Saved predictions do not match probability argmax.')
    matrix = confusion_matrix(labels, predicted, labels=[0, 1, 2])
    values = {'accuracy': accuracy_score(labels, predicted),
              'balanced_accuracy': balanced_accuracy_score(labels, predicted),
              'macro_f1': f1_score(labels, predicted, average='macro')}
    roc_data = []
    class_aucs = []
    curves = []
    for i, name in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve((labels == i).astype(int), probabilities[:, i])
        score = float(auc(fpr, tpr))
        curves.append((fpr, tpr))
        class_aucs.append(score)
        roc_data.extend({'class_name': name, 'fpr': float(x), 'tpr': float(y)} for x, y in zip(fpr, tpr))
    values['auc_macro_ovr'] = float(np.mean(class_aucs))
    assert metrics['split'] == 'test' and metrics['classes'] == CLASSES
    assert len(labels) == metrics['patients'] == 42
    assert np.array_equal(matrix, metrics['confusion_matrix'])
    for name, value in values.items():
        if not np.isclose(float(metrics[name]), value, atol=1e-12, rtol=0):
            raise ValueError(f'Recomputed {name} does not match the frozen test report.')
    support = matrix.sum(1)
    correct = np.diag(matrix)
    precision, recall, f1, support_check = precision_recall_fscore_support(labels, predicted, labels=[0,1,2], zero_division=0)
    assert np.array_equal(support, support_check)

    # 01: count matrix; true class is vertical and predicted class is horizontal.
    fig, axis = plt.subplots(figsize=(7.8, 6.7))
    title(fig, '三分类模型混淆矩阵', '独立测试集 n=42  |  已确认标签方案  |  seed 3407 · epoch 37')
    fig.subplots_adjust(top=.85, bottom=.15, left=.16, right=.87)
    im = axis.imshow(matrix, cmap='Blues', vmin=0, vmax=matrix.max())
    axis.spines[['top','right']].set_visible(True)
    axis.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES,
             yticklabels=[f'{name}（{n}例）' for name,n in zip(CLASSES,support)],
             xlabel='预测类别', ylabel='真实类别')
    axis.tick_params(length=0, pad=10)
    for i in range(3):
        for j in range(3):
            axis.text(j, i, str(matrix[i,j]), ha='center', va='center', fontsize=21, fontweight='bold',
                      color='white' if matrix[i,j] > matrix.max()*.55 else '#173B60')
    colorbar = fig.colorbar(im, ax=axis, fraction=.046, pad=.05)
    colorbar.set_label('病例数（例）')
    colorbar.ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    save(fig, output, '01_独立测试_混淆矩阵')

    # 02: actual OVR ROC; no fitted or fabricated curve is added.
    fig, axis = plt.subplots(figsize=(8.2, 6.5))
    title(fig, '三分类模型 ROC / AUC 曲线', f'独立测试集 n=42  |  一对其余（OVR）  |  宏平均 AUC = {values["auc_macro_ovr"]:.4f}')
    fig.subplots_adjust(top=.85, bottom=.14, left=.13, right=.96)
    for name, color, curve, score in zip(CLASSES, COLORS, curves, class_aucs):
        axis.plot(*curve, color=color, linewidth=2.4, label=f'{name}  AUC = {score:.4f}')
    axis.plot([0,1],[0,1], '--', color='#9AA5B1', linewidth=1.2, label='随机参考线')
    axis.set(xlabel='假阳性率（FPR）', ylabel='真阳性率（TPR）', xlim=(-.015,1.015), ylim=(-.015,1.025))
    axis.grid(alpha=.18, linestyle=':')
    axis.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='#DFE5EC', fontsize=11)
    save(fig, output, '02_独立测试_ROC_AUC曲线')

    # 03: score overview. Every metric uses a 0--1 axis with explicit annotations.
    fig, axis = plt.subplots(figsize=(8.5, 5.7))
    title(fig, '独立测试集核心指标', '42 名患者  |  最终选定模型：已确认标签方案')
    fig.subplots_adjust(top=.83, bottom=.14, left=.25, right=.95)
    metric_order = ['accuracy','balanced_accuracy','macro_f1','auc_macro_ovr']
    metric_names = ['准确率\nAccuracy','均衡准确率\nBalanced accuracy','宏平均 F1\nMacro F1','宏平均 OVR AUC']
    scores = [values[name] for name in metric_order]
    axis.barh(range(4), [1]*4, color='#EFF3F7', height=.55)
    bars = axis.barh(range(4), scores, color=[BLUE,TEAL,'#6682B5','#A074B1'], height=.55)
    axis.set(yticks=range(4), yticklabels=metric_names, xlim=(0,1.15), xlabel='指标值（0–1）')
    axis.invert_yaxis()
    axis.set_xticks(np.arange(0,1.01,.2))
    for i, bar in enumerate(bars):
        text = f'{scores[i]*100:.2f}%' if i<2 else f'{scores[i]:.4f}'
        axis.text(scores[i]+.018, bar.get_y()+bar.get_height()/2, text, va='center', fontsize=12, fontweight='bold')
    axis.grid(axis='x', alpha=.15)
    axis.set_axisbelow(True)
    save(fig, output, '03_独立测试_核心指标条形图')

    # 04: counts make class support and correctly recognized cases visible.
    fig, axis = plt.subplots(figsize=(8.5, 5.9))
    title(fig, '各类别测试样本与正确识别数量', '独立测试集 n=42  |  类别顺序：正常、骨量减少、骨质疏松')
    fig.subplots_adjust(top=.82, bottom=.14, left=.11, right=.96)
    x = np.arange(3); width=.3
    bars1=axis.bar(x-width/2,support,width,color='#B7C9DF',label='实际样本数')
    bars2=axis.bar(x+width/2,correct,width,color=BLUE,label='正确识别数')
    axis.bar_label(bars1,padding=4,fontsize=12)
    axis.bar_label(bars2,padding=4,fontsize=12,fontweight='bold')
    axis.set(xticks=x,xticklabels=CLASSES,ylabel='病例数（例）',ylim=(0,33))
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(axis='y',alpha=.16);axis.set_axisbelow(True)
    axis.legend(loc='upper right',frameon=False)
    save(fig,output,'04_独立测试_样本与正确识别数量')

    # 05: class-wise precision, recall and F1.
    fig, axis=plt.subplots(figsize=(9.6,6.1))
    title(fig,'各类别分类性能','独立测试集 n=42  |  精确率、召回率与 F1 均使用 0–1 刻度')
    fig.subplots_adjust(top=.79,bottom=.15,left=.09,right=.98)
    width=.23
    for offset,data,color,label in [(-width,precision,BLUE,'精确率 Precision'),(0,recall,TEAL,'召回率 Recall'),(width,f1,'#E69635','F1')]:
        bars=axis.bar(x+offset,data,width,color=color,label=label)
        axis.bar_label(bars,labels=[f'{v:.3f}'for v in data],padding=4,fontsize=10)
    axis.set(xticks=x,xticklabels=[f'{name}（n={n}）'for name,n in zip(CLASSES,support)],ylabel='指标值（0–1）',ylim=(0,1.14))
    axis.grid(axis='y',alpha=.16);axis.set_axisbelow(True)
    axis.legend(loc='upper center',bbox_to_anchor=(.5,1.12),ncol=3,frameon=False)
    save(fig,output,'05_独立测试_各类别性能条形图')

    # 06: validation comparison is deliberately a different figure from test results.
    stats=suite['arm_validation_statistics']
    fig,axes=plt.subplots(1,2,figsize=(11.5,6.3))
    title(fig,'两种标签范围的验证结果比较','相同验证集 n=42  |  3 个随机种子均值 ± 样本标准差')
    fig.subplots_adjust(top=.82,bottom=.23,left=.08,right=.98,wspace=.28)
    names=['仅确认标签\n训练 195 例','加入待核查标签\n训练 201 例']
    for axis,key,caption in zip(axes,['balanced_accuracy','macro_f1'],['均衡准确率','Macro F1']):
        means=[stats[arm][key]['mean']for arm in ['clean','all_train']]
        stds=[stats[arm][key]['std']for arm in ['clean','all_train']]
        bars=axis.bar([0,1],means,color=[BLUE,TEAL],width=.55,yerr=stds,capsize=5,error_kw={'elinewidth':1.2,'ecolor':'#33475C'})
        axis.set(xticks=[0,1],xticklabels=names,ylim=(0,1.08),ylabel=caption)
        axis.grid(axis='y',alpha=.16);axis.set_axisbelow(True)
        if key=='balanced_accuracy':axis.yaxis.set_major_formatter(PercentFormatter(1))
        for i,(mean,std)in enumerate(zip(means,stds)):
            label=f'{mean*100:.2f}% ± {std*100:.2f}%' if key=='balanced_accuracy' else f'{mean:.4f} ± {std:.4f}'
            axis.text(i,mean+std+.035,label,ha='center',fontsize=10.5,fontweight='bold')
    fig.text(.5,.075,'种子：42、2026、3407  |  平均均衡准确率增益 1.98 个百分点，最终按预设规则选择仅确认标签方案',ha='center',fontsize=10,color=GRAY)
    save(fig,output,'06_验证集_两种标签方案对比')

    # 07: row-normalized matrix complements integer counts.
    rate=matrix/support[:,None]
    fig,axis=plt.subplots(figsize=(7.8,6.7))
    title(fig,'三分类模型混淆矩阵（按真实类别归一化）','独立测试集 n=42  |  每一行合计 100%')
    fig.subplots_adjust(top=.85,bottom=.15,left=.16,right=.87)
    im=axis.imshow(rate,cmap='Blues',vmin=0,vmax=1)
    axis.spines[['top','right']].set_visible(True)
    axis.set(xticks=range(3),yticks=range(3),xticklabels=CLASSES,yticklabels=[f'{n}（{s}例）'for n,s in zip(CLASSES,support)],xlabel='预测类别',ylabel='真实类别')
    axis.tick_params(length=0,pad=10)
    for i in range(3):
        for j in range(3):axis.text(j,i,f'{matrix[i,j]} 例\n{rate[i,j]*100:.1f}%',ha='center',va='center',fontsize=16,color='white'if rate[i,j]>.55 else'#173B60')
    c=fig.colorbar(im,ax=axis,fraction=.046,pad=.05);c.ax.yaxis.set_major_formatter(PercentFormatter(1));c.set_label('行内比例')
    save(fig,output,'07_独立测试_归一化混淆矩阵')

    csv_write(output/'独立测试_总体指标.csv',[{'metric':key,'value':float(value),'patients':len(labels)}for key,value in values.items()],['metric','value','patients'])
    csv_write(output/'独立测试_各类别指标.csv',[{'类别':name,'样本数':int(support[i]),'正确识别数':int(correct[i]),'precision':float(precision[i]),'recall':float(recall[i]),'f1':float(f1[i]),'auc_ovr':class_aucs[i]}for i,name in enumerate(CLASSES)],['类别','样本数','正确识别数','precision','recall','f1','auc_ovr'])
    csv_write(output/'独立测试_混淆矩阵数据.csv',[{'真实类别':name,**{CLASSES[j]:int(matrix[i,j])for j in range(3)}}for i,name in enumerate(CLASSES)],['真实类别',*CLASSES])
    csv_write(output/'独立测试_ROC绘图点.csv',roc_data,['class_name','fpr','tpr'])
    csv_write(output/'验证集_两方案统计.csv',[{'方案':arm,'指标':metric,'mean':stats[arm][metric]['mean'],'sample_std':stats[arm][metric]['std'],'seeds':'42,2026,3407','validation_patients':42}for arm in ['clean','all_train']for metric in ['accuracy','balanced_accuracy','macro_f1','auc_macro_ovr']],['方案','指标','mean','sample_std','seeds','validation_patients'])
    provenance={'split':'test','patients':len(labels),'classes':CLASSES,'checkpoint_sha256':metrics['checkpoint_sha256'],'manifest_sha256':metrics['manifest_sha256'],'prediction_table_sha256':sha256(predictions_path),'metrics_file_sha256':sha256(metrics_path),'selected_epoch':metrics['selected_epoch'],'font_family':family,'recomputed_test_metrics':{k:float(v)for k,v in values.items()},'class_auc_ovr':dict(zip(CLASSES,class_aucs)),'checks':'Probability argmax, counts, saved confusion matrix and four saved metrics verified; no patient IDs copied to output.'}
    (output/'图表核对记录.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
    readme='''# 分类模型图表说明

本组图来自最终选定模型的固定独立测试预测表，未重新训练或重新选择权重。模型为仅确认标签方案、seed 3407、epoch 37。

独立测试共 42 名患者：正常 28、骨量减少 9、骨质疏松 5。正确识别分别为 24、8、3。准确率 83.33%，均衡准确率 78.20%，Macro F1 0.7838，宏平均 OVR AUC 0.9371。

| 文件编号 | 内容 | 用途 |
|---|---|---|
| 01 | 数量混淆矩阵 | 查看各真实类别被分到哪一类，行是真实类别，列是预测类别 |
| 02 | 三类 OVR ROC/AUC | 从每类实际预测得分计算，三条曲线分别为该类对其余两类 |
| 03 | 测试核心指标条形图 | 展示准确率、均衡准确率、Macro F1 和宏平均 OVR AUC |
| 04 | 类别样本与识别数量 | 同时展示类别样本量与正确数量 |
| 05 | 各类别性能条形图 | 对照 precision、recall、F1；骨质疏松类召回为 3/5=60% |
| 06 | 两种标签方案验证对比 | 相同验证集 42 例，3 个种子的均值±样本标准差，和独立测试分开展示 |
| 07 | 行归一化混淆矩阵 | 用比例展示类别识别情况，附实际人数 |

每幅图提供 300 dpi PNG 和可缩放 SVG。CSV 只包含聚合统计和 ROC 绘图点，不含患者 ID。模型与输入版本校验信息在“图表核对记录.json”。

ROC/AUC 展示每个类别相对其余类别的得分排序；混淆矩阵使用三类概率最大值（argmax）作为最终类别。因此 AUC 和当前类别召回率分别描述排序能力与实际三分类决策表现。

复现方式：

```text
python visualize_results.py --predictions <私有测试预测表.csv> --metrics <test_metrics.json> --suite <suite_summary.json> --output <输出目录>
```

默认使用本机微软雅黑；其他机器可用 --font 指定支持中文的 TTF/TTC 字体。
'''
    (output/'图表说明.md').write_text(readme,encoding='utf-8')
    print(json.dumps({'output':str(output),'png_files':len(list(output.glob('*.png'))),'svg_files':len(list(output.glob('*.svg'))),'test_metrics':{k:float(v)for k,v in values.items()},'class_auc_ovr':dict(zip(CLASSES,class_aucs))},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions',type=Path,required=True)
    parser.add_argument('--metrics',type=Path,required=True)
    parser.add_argument('--suite',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--font',type=Path)
    args=parser.parse_args()
    render(args.predictions,args.metrics,args.suite,args.output,args.font)
