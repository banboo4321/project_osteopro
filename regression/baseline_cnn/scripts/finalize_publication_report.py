"""Verify completed artifacts and add descriptive publication reporting."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from bmd_regression.evaluation.reporting import regression_metrics_with_ci


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-directory", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_directory
    summary = json.loads((run / "experiment_summary.json").read_text())
    if summary["status"] != "completed":
        raise ValueError("Only completed experiments can be finalized")
    manifest = pd.read_csv(run / "manifest.csv", dtype={"patient_id": str}, keep_default_na=False)
    splits = pd.read_csv(run / "splits.csv", dtype={"patient_id": str})
    test = pd.read_csv(run / "test_predictions.csv", dtype={"patient_id": str})
    expected = set(splits.loc[splits.split == "test", "patient_id"])
    if test.patient_id.duplicated().any() or set(test.patient_id) != expected:
        raise ValueError("Test predictions do not match the frozen held-out patients")
    reference = manifest.set_index("patient_id").loc[test.patient_id, "target"].to_numpy(float)
    if not np.allclose(reference, test.y_true, rtol=0, atol=1e-6):
        raise ValueError("Test reference values differ from the frozen manifest")
    best = torch.load(run / "checkpoints/best.pt", map_location="cpu", weights_only=False)
    weights = torch.load(run / "checkpoints/model_weights.pt", map_location="cpu", weights_only=True)
    last = torch.load(run / "checkpoints/last.pt", map_location="cpu", weights_only=False)
    if best["epoch"] != summary["selected_epoch"] or last["epoch"] != best["config"]["training"]["epochs"]:
        raise ValueError("Checkpoint epochs do not match the completed experiment")
    for key, value in best["model"].items():
        if not torch.equal(value, weights[key]):
            raise ValueError("Exported weights differ from the selected checkpoint")
    quality = pd.read_csv(run / "image_quality.csv", dtype={"patient_id": str})
    with ThreadPoolExecutor(max_workers=4) as pool:
        actual_hashes = list(pool.map(digest, quality.path))
    quality["post_training_sha256"] = actual_hashes
    quality["unchanged_after_training"] = quality.sha256 == quality.post_training_sha256
    quality[["patient_id", "vertebra", "path", "sha256", "post_training_sha256", "unchanged_after_training"]].to_csv(run / "post_training_input_verification.csv", index=False)
    if not quality.unchanged_after_training.all():
        raise ValueError("An input image changed during training")
    demographics = pd.read_csv(run / "cohort_demographics.csv", dtype={"patient_id": str})
    grouped = test.merge(demographics, on="patient_id", validate="one_to_one").merge(manifest[["patient_id", "image_source"]], on="patient_id", validate="one_to_one")
    rows = []
    # Descriptive, prespecified categories; no subgroup-based selection or tuning.
    for field in ["sex", "image_source"]:
        for name, group in grouped.groupby(field):
            metrics = regression_metrics_with_ci(group.y_true, group.y_pred, n_bootstrap=2000, seed=20261012)
            for metric in ["mae", "rmse", "r2", "bias"]:
                rows.append({"grouping": field, "group": name, "n": len(group), "metric": metric,
                             "estimate": metrics[metric], **metrics["confidence_intervals_95"][metric]})
    pd.DataFrame(rows).to_csv(run / "test_subgroup_metrics.csv", index=False)
    result = summary["results"]["test"]
    baseline = summary["test_mean_baseline"]
    def ci(metric):
        interval = result["confidence_intervals_95"][metric]
        return f"{result[metric]:.4f}（95% CI {interval['lower']:.4f}–{interval['upper']:.4f}）"
    text = ["# 胸部 CT 预测腰椎 BMD：完整基线实验", "",
            f"实验已完成 50 轮，最佳验证权重来自第 {summary['selected_epoch']} 轮。使用 389 个唯一 ID：训练 272、验证 58、独立内部测试 59。",
            "", "## 测试集结果", "", f"- MAE：{ci('mae')} g/cm²", f"- RMSE：{ci('rmse')} g/cm²",
            f"- 预测 R²：{ci('r2')}", f"- Pearson r：{ci('pearson_r')}", f"- 平均偏差（预测减参考值）：{ci('bias')} g/cm²",
            f"- Bland–Altman 一致性界限：{result['lower_loa']:.4f} 至 {result['upper_loa']:.4f} g/cm²。界限与其估计的置信区间不是同一概念。",
            f"- 仅使用训练集 BMD 均值的恒定预测基线：测试 MAE {baseline['mae']:.4f}、RMSE {baseline['rmse']:.4f} g/cm²，预测 R² {baseline['r2']:.4f}。",
            "", "## 固定实验方法", "",
            "输入为 T6–T12 椎体 patch，单块 96×128×128，每例至少三个不同椎体；按深度拼接，缺失影像填零，沿用固定位置通道和逐块 Z-score。纯 3D 残差 CNN 共 8,194,305 个参数，回归报告中的一个 L1–L4 整体 BMD 值，不回归四个单椎体值。",
            "", "五个 BMD 分位数组用于预先分层，患者划分种子 42。训练使用 AdamW，初始学习率 1e-4，weight decay 1e-3，Huber delta=1，batch 8，50 轮，余弦衰减至 1e-6，梯度裁剪 5，BF16 混合精度。模型参数及损失使用 FP32。只有训练读取可随机水平翻转并启用 dropout。",
            "", "以验证 Huber 损失最低的轮次选权重，完成所有轮次后才读取测试预测。未按测试结果调整超参数、筛除测试病例、校准预测或重新选择权重。预测 R² 使用 1−SSE/SST；Pearson r 另行报告。",
            "", "95% CI 使用 2,000 次配对患者 percentile bootstrap，种子 20261012。区间只反映当前固定模型的评价样本不确定性，不包括重新训练或更换划分的变化。性别及影像批次分组指标仅作描述，见 test_subgroup_metrics.csv。",
            "", "## 权重、预测与图", "",
            "- checkpoints/best.pt：验证集选出的权重、架构配置及来源记录。",
            "- checkpoints/model_weights.pt：同一模型的纯 state_dict，已逐张核对与 best.pt 一致。",
            "- checkpoints/last.pt：第 50 轮完整可恢复状态；不将最后一轮默认当作最佳模型。",
            "- train/val/test_predictions.csv：最佳模型逐 ID 的预测、参考值和误差。",
            "- results_table.csv、*_metrics_with_ci.json：完整指标与区间。",
            "- figures/learning_curves：学习曲线，红色竖线表示最佳验证轮次。",
            "- figures/test/：独立内部测试的散点、残差与 Bland–Altman 图。",
            "- figures/participant_flow 与 table1_cohort_characteristics.csv：病例流程与描述表。",
            "", "图均保存为 300 dpi PNG 及矢量 PDF/SVG。训练曲线中的损失含增强和 dropout；最终训练集指标使用确定性推理，因此两者不要求一致。",
            "", "## 数据与复现核对", "",
            f"纳入 {len(quality)} 个 patch。训练前形状/数值检查通过；不同 ID 间完全相同的 NPY 文件和规范排列的体素数组检查均未发现重复。训练后重新计算所有输入 SHA256，与训练前记录完全一致。患者标签来源及原表行号保留在 manifest.csv；划分、标签文件、源码和权重摘要均保留。",
            "", "FP16 首批梯度溢出的 run001 未完成任何训练轮次或测试评价，失败日志保留。BF16 重启保持相同划分，并重新初始化模型。先前八个训练患者的数值检查模型没有用于本次完整实验。",
            "", "## 论文解释范围", "",
            "这是一次内部患者划分实验，不是外部验证或交叉验证。测试隔离针对本轮训练和选权重；既往开发是否接触过队列部分病例，不能仅凭当前文件确认。当前 patch 也不能独立确认 CT–DXA 时间间隔和完整扫描/重建参数；论文数据方法需按原始资料补充，不能自行编造。逐块 Z-score 不保留绝对 HU 标定，当前目标反映报告 BMD，不能直接解释为局部 CT 的定量骨密度。",
            "", "报告过程参考 TRIPOD+AI：Collins et al., BMJ 2024;385:e078378. https://www.bmj.com/content/385/bmj-2023-078378"]
    (run / "experiment_report_zh.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    checks = {"status": "passed", "test_ids_match_frozen_split": True, "test_targets_match_manifest": True,
              "exported_weights_equal_best": True, "last_epoch": last["epoch"], "best_epoch": best["epoch"],
              "post_training_images_unchanged": True, "verified_input_files": len(quality)}
    (run / "final_verification.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
