# CT 骨健康三分类模型

本目录提供独立的训练、评估和单例预测命令。模型使用 T10、T11、T12 三个椎体的处理后 CT 数组，输出三类概率：**0 正常、1 骨量减少、2 骨质疏松**。标签直接采用已整理报告的“首图分类”。

本版本使用共享三维残差编码器和 GroupNorm，从头训练三分类网络。分类已接入网页的 DICOM 与 HU NPY 两个入口，与 BMD 回归同时输出，结果保存到档案并进入 PDF 报告。也保留本目录的独立 CLI 入口。网页运行步骤见 [本地联合预测操作说明](../../application/本地联合预测操作说明.md)。

## 输入与模型

- 输入顺序固定为 T10、T11、T12，分别提供保留 HU 的 float32 三维 NPY。
- 实验原数组为 `96×128×128`，读取时三线性插值为 `64×96×96`，`align_corners=False`。
- 将 HU 截断到 `[-1000, 2000]`，线性映射至 `[-1, 1]`。输入变换随分类权重保存。
- 三个椎体共享编码器，按解剖顺序拼接特征，再由分类头输出三类。默认基础通道数为 16、Dropout 为 0.35。
- 默认训练配置为 batch 8、梯度累积 1、4 个读取进程、AMP；类别权重只由训练集计算。

## CPU 单例预测

本目录已附带选定权重 `assets/best_cls_model.pth`。准备本目录依赖及 PyTorch 后，在本目录执行：

```bash
python -m pip install -r requirements.txt
python predict.py --checkpoint assets/best_cls_model.pth --t10 input/T10_patch.npy --t11 input/T11_patch.npy --t12 input/T12_patch.npy --device cpu
```

输出包含类别编码、类别名称、三类概率及输入配置。配套模型说明见 `assets/model_spec.json`；该分类权重与网页 BMD 回归权重分别保存。

## 已完成实验

比较了两种训练标签范围，使用同一组已确认标签的验证集与测试集，各 42 名患者：

| 方案 | 训练患者 | 验证集 Balanced accuracy，3 个种子均值 ± 标准差 |
| --- | ---: | ---: |
| clean：已确认标签 | 195 | 82.94% ± 2.38% |
| all_train：追加有类别的待核查标签 | 201 | 84.92% ± 3.77% |

新增 6 名患者，每类各 2 名。三组成对种子为 42、2026、3407，平均增益为 1.98 个百分点；按预设的至少提升 3 个百分点且 Macro F1 不下降的规则，最终选用 **clean、seed 3407、epoch 37**。

选定模型在独立测试集 42 名患者上：准确率 **83.33%**、Balanced accuracy **78.20%**、Macro F1 **0.7838**、宏平均一对其余 AUC **0.9371**。骨质疏松 5 例识别 3 例，召回率 60.00%；其余 2 例预测为骨量减少。

完整对照、各类召回和模型校验值见 [结果说明](RESULT_SUMMARY.md)。[中文图表说明](reports/figures_zh/图表说明.md) 包含数量／归一化混淆矩阵、三类 ROC/AUC、核心指标、样本数量、各类别性能及两方案验证对比共 7 组图，每组提供 PNG 和 SVG，以及对应聚合 CSV。

英文简洁版图表提供 600 dpi PNG、PDF、SVG，见 [图表目录](reports/figures_paper/README.md)。在本目录运行 `python plot_paper_figures.py` 即可由已保存的聚合 CSV 重绘两张图。

![独立测试混淆矩阵](reports/figures_paper/confusion_matrix.png)

![独立测试 ROC/AUC](reports/figures_paper/roc_auc.png)

![各类别性能](reports/figures_zh/05_独立测试_各类别性能条形图.png)

重新绘图使用已保存的私有测试概率表和实验记录，不重新选择模型：

```bash
python visualize_results.py --predictions private/predictions.csv --metrics private/test_metrics.json --suite private/suite_summary.json --output reports/figures_zh
```

安装本目录依赖后可运行。中文字体默认自动查找微软雅黑／黑体／Noto CJK；也可用 `--font /path/to/font.ttc` 指定字体。输出只包含聚合统计与 ROC 点。

## 训练与复现

实际训练使用私有影像和报告标签。精简标签的构建入口为：

```bash
python scripts/build_labels.py --sources private/bmd_2025汇总_含首图分类.xlsx private/bmd_2026汇总_含首图分类.xlsx --output labels
python prepare.py --config configs/train_3080ti.json --data-dir private/roi
python preflight.py --config configs/train_3080ti.json
python train.py --config configs/train_3080ti.json --run-name cls3_new_01
```

标签构建会生成已确认标签、待核查记录和重复 ID 清单；待核查条目保留原分类及来源。报告中的配对实验先固定 clean 患者划分，再仅向 all_train 的训练集追加候选，验证和测试患者保持一致。冻结清单、完整训练日志及逐患者预测保存在私有实验记录中；公开目录保留源码、默认配置、推理资产和聚合结果。

推理权重 SHA256：

```text
b9e7b6da64083c1f4720c7bbf5a129308c4d0c930442e3f3169023f6f6a08682
```
