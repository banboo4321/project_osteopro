"""CPU-only prespecified comparisons and clearly labeled descriptive supplements."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json

import numpy as np
import pandas as pd

from audit import calculate, table, read_json


def patient_interval(values, config):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(config['analysis']['bootstrap_seed'])
    means = values[rng.integers(0, len(values), (config['analysis']['bootstrap_resamples'], len(values)))].mean(1)
    return {'n_patients': len(values), 'mae_reduction': float(values.mean()),
            'lower95': float(np.quantile(means, .025)), 'upper95': float(np.quantile(means, .975))}


def write_supplement(group, report, config, frame, partitions):
    from bmd5.reference.common import json_write
    from bmd5.reference.reporting import save_figure
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = group/'supplement'
    output.mkdir(exist_ok=False)
    predicted = {}
    seed_metrics = []
    for seed in [42, 2026, 3407]:
        for method in config['study']['primary_methods']:
            path = report/f'outer_predictions_{method}_seed{seed}.csv'
            if path.exists():
                data = table(path).set_index('patient_id').sort_index()
                assert len(data) == 330 and data.index.is_unique
                predicted[seed, method] = data
                seed_metrics.append({'seed': seed, 'method': method, **calculate(data)})
    seed_table = pd.DataFrame(seed_metrics)
    seed_table.to_csv(output/'seed_metrics.csv', index=False)
    seed_table.groupby('method')[['mae', 'rmse', 'r2']].agg(['mean', 'std']).to_csv(output/'method_seed_summary.csv')

    baselines = []
    for name in ['training_mean', 'coverage_ridge', 'raw_statistics_ridge']:
        all_predictions = []
        for fold in range(5):
            data = table(group/f'folds/fold{fold}/cheap_baselines/{name}_outer_predictions.csv')
            assert set(data.patient_id) == set(partitions[partitions.fold.eq(fold)&partitions.role.eq('outer')].patient_id)
            all_predictions.append(data)
        data = pd.concat(all_predictions, ignore_index=True)
        assert len(data) == 330 and data.patient_id.is_unique
        data.to_csv(output/f'{name}_outer_predictions.csv', index=False)
        baselines.append({'method': name, **calculate(data)})
    baseline_table = pd.DataFrame(baselines)
    baseline_table.to_csv(output/'traditional_baselines.csv', index=False)

    natural = []
    for (seed, method), data in predicted.items():
        for scope, part in [('complete7', data[data.n_levels.eq(7)]),
                            ('naturally_incomplete3to6', data[data.n_levels.lt(7)])]:
            natural.append({'seed': seed, 'method': method, 'scope': scope, **calculate(part)})
        for n, part in data.groupby('n_levels'):
            natural.append({'seed': seed, 'method': method, 'scope': f'natural_{n}_levels', **calculate(part)})
    pd.DataFrame(natural).to_csv(output/'natural_coverage_descriptive.csv', index=False)

    seed_differences = []
    patient_errors = []
    for seed in [42, 2026, 3407]:
        a, b = predicted[seed, 'transformer'], predicted[seed, 'transformer_aux']
        assert a.index.equals(b.index) and np.array_equal(a.y_true.to_numpy(), b.y_true.to_numpy())
        difference = (a.y_pred-a.y_true).abs()-(b.y_pred-b.y_true).abs()
        seed_differences.append(difference.to_numpy())
        seed_diff = patient_interval(difference, config)
        seed_diff['seed'] = seed
        patient_errors.append(seed_diff)
    combined = patient_interval(np.mean(seed_differences, axis=0), config)
    combined.update(scope='same330 patients; average three seed-specific errors, not predictions',
                    independent_patients=330, seeds=3, external_validation=False)
    json_write(output/'three_seed_primary_comparison.json', combined)
    pd.DataFrame(patient_errors).to_csv(output/'primary_comparison_by_seed.csv', index=False)

    missing = table(report/'patient_missingness_errors.csv')
    primary = missing[missing.method.isin(['transformer', 'transformer_aux'])]
    averaged = primary.groupby(['patient_id', 'method', 'pattern', 'n_retained'], as_index=False)[['absolute_error', 'degradation']].mean()
    expected = primary.groupby(['patient_id', 'method', 'pattern', 'n_retained']).seed.nunique()
    assert expected.eq(3).all()
    assert averaged.patient_id.nunique() == 212
    averaged.to_csv(output/'three_seed_patient_missingness_errors.csv', index=False)
    averaged.groupby(['method', 'pattern', 'n_retained'])[['absolute_error', 'degradation']].mean().to_csv(output/'three_seed_missingness_summary.csv')
    comparisons = []
    for (pattern, retained), part in averaged.groupby(['pattern', 'n_retained']):
        pivot = part.pivot(index='patient_id', columns='method', values='absolute_error').sort_index()
        assert len(pivot) == 212 and not pivot.isna().any().any()
        comparisons.append({'pattern': pattern, 'n_retained': int(retained),
                            **patient_interval(pivot.transformer-pivot.transformer_aux, config),
                            'scope': 'secondary descriptive, same212 patients; no multiplicity-adjusted significance claim'})
    pd.DataFrame(comparisons).to_csv(output/'three_seed_missingness_paired_comparisons.csv', index=False)

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for method in ['transformer', 'transformer_aux']:
        data = seed_table[seed_table.method.eq(method)].sort_values('seed')
        axes[0].plot(data.seed.astype(str), data.mae, 'o-', label=method)
        data = averaged[averaged.method.eq(method)&averaged.pattern.eq('random')].groupby('n_retained')[['absolute_error', 'degradation']].mean()
        axes[1].plot(data.index, data.absolute_error, 'o-', label=method)
    axes[0].set(xlabel='Training seed', ylabel='OOF MAE (g/cm²)', title='Same 330 development patients')
    axes[1].set(xlabel='Retained vertebrae', ylabel='MAE (g/cm²)', title='Same 212 complete patients; three-seed errors')
    for axis in axes:
        axis.grid(alpha=.2)
        axis.legend(fontsize=7)
    figure.tight_layout()
    save_figure(figure, output/'primary_and_missingness')

    now = datetime.now(timezone(timedelta(hours=8))).isoformat()
    lines = ['# 实验五：完整50项训练与后处理阶段报告', '', f'北京时间：{now}', '',
             '## 已完成的工作', '',
             '原35项完整成果原样保留，补齐15项新训练；原第36项的六轮中断记录保留，另起完整50轮的新尝试，前六轮精确匹配。最终50个有效条件全部达到50轮并完成内部预测重放、外折预测及共同缺失后处理。',
             '20个原冻结源码文件、配置与划分保持一致；每折211名内部训练、53名内部验证选权重、66名外折评价，共330名独立开发患者。所有权重从头训练，没有载入旧BMD权重。',
             '## 种子42：六方法完整五折', '', '| 方法 | 患者数 | MAE | RMSE | 预测R² |', '|---|---:|---:|---:|---:|']
    for row in seed_table[seed_table.seed.eq(42)].to_dict('records'):
        lines.append(f"| {row['method']} | {row['n']} | {row['mae']:.5f} | {row['rmse']:.5f} | {row['r2']:.4f} |")
    lines += ['', '## 主方法三种子比较', '', '| 种子 | 普通Transformer MAE | 局部辅助 MAE | MAE下降 |', '|---:|---:|---:|---:|']
    for seed in [42, 2026, 3407]:
        a = seed_table[(seed_table.seed.eq(seed))&seed_table.method.eq('transformer')].iloc[0]
        b = seed_table[(seed_table.seed.eq(seed))&seed_table.method.eq('transformer_aux')].iloc[0]
        lines.append(f'| {seed} | {a.mae:.5f} | {b.mae:.5f} | {a.mae-b.mae:.5f} |')
    lines += ['', f"同一330名患者先平均三个种子的误差，局部辅助相对普通Transformer的MAE下降为 {combined['mae_reduction']:.6f} g/cm²，条件性95%区间 [{combined['lower95']:.6f}, {combined['upper95']:.6f}]。种子不增加独立患者人数；该计算不是预测集成，也不是额外五折。",
              '区间条件于这些既定模型和患者，不覆盖既往开发选择、折间训练重叠及全部训练不确定性；不据此宣称已确认显著性。', '',
              '## 缺失椎体与传统对照', '',
              '212名外折七节完整患者共享每人25个mask。误差先在患者内平均、再对三个种子平均。所有覆盖条件同时报告绝对误差和相对七节的增量；自然缺失118人与人工缺失队列分别分析。低退化不等于低绝对误差，均值CNN仍是必须保留的强参考。',
              '完整数值见 three_seed_missingness_summary.csv、three_seed_missingness_paired_comparisons.csv、natural_coverage_descriptive.csv；传统均值、覆盖Ridge、强度统计Ridge的完整330人结果见 traditional_baselines.csv。', '',
              '## 论文证据及局限', '',
              '本轮提供了固定模型的真实患者级五折、多种子主比较、共同人工缺失、自然覆盖分组和传统强度基线。局部辅助迁移自已发表的胸片多ROI局部/整体监督思想；迁移本身不能等同原创性已建立，辅助输出是患者腰椎整体BMD代理，不是胸椎局部真值。',
              '这些330名患者此前参与过开发，因此结果属于内部外层评价。59名历史留出未读影像、未预测，且其历史使用情况保留；不能将其或混合多中心来源自动称为全新外部验证。',
              '合作者确认数据来自多中心，但暂无法追溯逐例医院，不能做中心分层或留中心验证。合作者表示伦理安排无问题；论文仍待补充伦理机构、批件/豁免编号。CT/DXA间隔三天以内及2025—2026年范围来自合作者说明，设备、层厚、重建和原始强度来源仍待核实。',
              '历史约0.84结果与本轮目标、患者划分和评价范围不同，不据此直接断言模型退步。历史CNN适配亦不是旧实验的原样复现；其BatchNorm看到实际batch2，属于需要披露的限制。', '',
              '## 文件与核验', '',
              '全部50份最佳权重、配置、来源、训练日志、预测、回归图、缺失结果和本报告通过显式清单导出，包含引用的35份原始权重。最终独立CPU审计及2103个开发影像哈希记录保存在输出根目录。本地下载后的整包SHA256、ZIP CRC及逐文件清单核验另有回执。',
              '同领域补充文献及任何额外探索均单独记录，不混入这50项主矩阵；负结果、中断和修复痕迹保留。', '']
    (output/'实验五完整阶段报告_20261018.md').write_text('\n'.join(lines), encoding='utf-8')
