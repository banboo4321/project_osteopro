# 三分类实验结果

完成日期：2026-12-14。类别顺序为 **0 正常、1 骨量减少、2 骨质疏松**。本版本从头训练共享三维残差 GroupNorm 网络；三个原 HU 椎体数组由 `96×128×128` 三线性缩放为 `64×96×96`，再使用固定 `[-1000, 2000]` HU 窗映射至 `[-1, 1]`。

## 数据匹配

两份原表共 590 条来源记录，整理为 554 个确认标签患者；本轮与已上传影像匹配并筛选完整 T10–T12 后，确认集合为 279 名患者（训练 195、验证 42、测试 42）。待核查但已有唯一类别的候选中，有 6 名满足相同影像条件，仅追加到扩展方案训练集。分类留空的记录继续保留在复核表中。具体未匹配及缺失记录保存在私有实验清单。

## 两种标签范围的配对比较

clean 使用 195 名已确认标签患者训练；all_train 在同一训练集中追加 6 名有唯一类别、仍待核查的患者，每类各 2 名。两方案共用 42 名验证患者和 42 名测试患者，按患者隔离；初始化种子为 42、2026、3407。

以下为三个种子的验证集均值 ± 样本标准差：

| 训练方案 | Accuracy | Balanced accuracy | Macro F1 | 宏平均 OVR AUC |
| --- | ---: | ---: | ---: | ---: |
| clean | 80.95% ± 4.76% | 82.94% ± 2.38% | 0.7933 ± 0.0345 | 0.9062 ± 0.0081 |
| all_train | 84.92% ± 2.75% | 84.92% ± 3.77% | 0.8295 ± 0.0459 | 0.9034 ± 0.0315 |

| 种子 | clean 验证 Balanced accuracy | all_train 验证 Balanced accuracy | all_train 增益 |
| --- | ---: | ---: | ---: |
| 42 | 80.56% | 89.02% | +8.47 个百分点 |
| 2026 | 82.94% | 84.13% | +1.19 个百分点 |
| 3407 | 85.32% | 81.61% | −3.70 个百分点 |

加入待核查标签后的平均 Balanced accuracy 增加 **1.98 个百分点**，第三组种子出现下降。预设选择规则为：all_train 的平均 Balanced accuracy 至少提升 3 个百分点，且平均 Macro F1 不下降；其余情况保留 clean。因此选定 **clean、seed 3407、epoch 37**。方案内按验证 Balanced accuracy 优先、验证损失较低次之选择权重。

## 选定模型的独立测试

方案、种子和权重冻结后，对该模型进行一次独立测试：

| 指标 | 结果 |
| --- | ---: |
| 测试患者数 | 42 |
| Accuracy | 83.33%（35/42） |
| Balanced accuracy | 78.20% |
| Macro F1 | 0.7838 |
| 宏平均一对其余 AUC | 0.9371 |

| 真实类别 | 病例数 | 正确识别 | 召回率 |
| --- | ---: | ---: | ---: |
| 正常 | 28 | 24 | 85.71% |
| 骨量减少 | 9 | 8 | 88.89% |
| 骨质疏松 | 5 | 3 | 60.00% |

骨质疏松的其余 2 例归为骨量减少；后续改善重点为该类的召回和更多独立病例验证。测试集用于报告最终模型表现，未参与标签方案、种子或权重选择。

![独立测试集混淆矩阵](reports/figures_paper/confusion_matrix.png)

混淆矩阵行为真实类别、列为预测类别；顺序均为正常、骨量减少、骨质疏松。ROC 图见 [三类 OVR ROC](reports/figures_paper/roc_auc.png)，[英文图表目录](reports/figures_paper/README.md) 提供 PNG、PDF、SVG。

另外提供 [核心指标条形图](reports/figures_paper/overall_metrics.png)、[样本与识别数量](reports/figures_paper/class_counts.png)、[各类别性能](reports/figures_paper/class_performance.png) 和 [两种标签方案验证对比](reports/figures_paper/validation_comparison.png)。英文图表及复现方式见 [图表说明](reports/figures_paper/README.md)，绘图数据保存在 `reports/plot_data/`。

## 模型资产

- 权重：`assets/best_cls_model.pth`。
- 类别、网络和输入配置：`assets/model_spec.json`。
- 本模块既提供独立 CLI，也由网页联合预测服务调用。DICOM 和 HU NPY 均可同时返回 BMD 与三分类；两个模型分别使用各自数值变换和权重。
- 标签、患者清单和逐患者预测保存在私有实验记录中，公开说明只列聚合指标。

权重 SHA256：

```text
b9e7b6da64083c1f4720c7bbf5a129308c4d0c930442e3f3169023f6f6a08682
```
