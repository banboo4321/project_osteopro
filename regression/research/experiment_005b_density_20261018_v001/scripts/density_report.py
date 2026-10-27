"""Balanced four-condition internal comparisons and audited ten-weight export."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from bmd5b.reference.common import json_write, sha256
from bmd5b.reference.reporting import metrics, save_figure


def table(path):
    return pd.read_csv(path, dtype={'patient_id': str}, float_precision='round_trip')


def interval(values, config):
    a = np.asarray(values, dtype=float)
    rng = np.random.default_rng(config['analysis']['bootstrap_seed'])
    means = a[rng.integers(0, len(a), (config['analysis']['bootstrap_resamples'], len(a)))].mean(1)
    return {'n_patients': len(a), 'mean_difference': float(a.mean()),
            'lower95': float(np.quantile(means, .025)), 'upper95': float(np.quantile(means, .975))}


def write_report(group, primary, config, parts, complete):
    from run_density import J, run_path
    now = datetime.now(timezone(timedelta(hours=8)))
    out = group/'reports'/now.strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    rows, predictions = [], {}
    for item in J(group/'schedule.json'):
        run = run_path(group, item['fold'], item['method'])
        if not (run/'status.json').exists():
            continue
        status = J(run/'status.json')
        if status['status'] != 'completed':
            continue
        data = table(run/'outer_predictions.csv')
        assert data.patient_id.is_unique and len(data) == 66
        predictions[item['fold'], item['method']] = data
        rows.append({**item, 'selected_epoch': status['best_epoch'], **metrics(data.y_true, data.y_pred)})
    pd.DataFrame(rows).to_csv(out/'completed_fits.csv', index=False)
    balanced = sorted(set(f for f, m in predictions if m == 'transformer') &
                      set(f for f, m in predictions if m == 'transformer_aux'))
    if complete:
        assert len(rows) == 10 and balanced == list(range(5))
    frames, summaries, bands, all_missing = {}, [], [], []
    for weighted in [False, True]:
        for method in ['transformer', 'transformer_aux']:
            condition = ('weighted_' if weighted else 'unweighted_')+method
            data_parts = []
            for fold in balanced:
                run = run_path(group if weighted else primary, fold, method)
                data = table(run/'outer_predictions.csv')
                data['fold'], data['condition'] = fold, condition
                assert set(data.patient_id) == set(parts[parts.fold.eq(fold)&parts.role.eq('outer')].patient_id)
                values = np.array(list(J(group/'folds'/f'fold{fold}'/'density_state.json')['training_targets'].values()))
                lo, hi = np.quantile(values, [.2, .8])
                data['target_band'] = np.where(data.y_true <= lo, 'lower_training_q20',
                                               np.where(data.y_true >= hi, 'upper_training_q80', 'middle'))
                data_parts.append(data)
                missing = table(run/'missingness_outer/patient_averaged_errors.csv')
                missing['condition'], missing['fold'] = condition, fold
                all_missing.append(missing)
            if not data_parts:
                continue
            data = pd.concat(data_parts, ignore_index=True).set_index('patient_id').sort_index()
            assert data.index.is_unique and len(data) == 66*len(balanced)
            frames[condition] = data
            data.to_csv(out/f'outer_predictions_{condition}.csv')
            summaries.append({'condition': condition, 'seed': 42, 'completed_folds': len(balanced),
                              **metrics(data.y_true, data.y_pred)})
            for band, part in data.groupby('target_band'):
                bands.append({'condition': condition, 'band': band, 'n': len(part),
                              'mae': float(abs(part.y_pred-part.y_true).mean()),
                              'bias_pred_minus_true': float((part.y_pred-part.y_true).mean())})
    pd.DataFrame(summaries).to_csv(out/'balanced_outer_summary.csv', index=False)
    pd.DataFrame(bands).to_csv(out/'training_defined_target_bands.csv', index=False)
    comparisons = []
    if frames:
        errors = {}
        reference = frames['unweighted_transformer']
        for name, data in frames.items():
            assert data.index.equals(reference.index) and np.array_equal(data.y_true.to_numpy(), reference.y_true.to_numpy())
            errors[name] = abs(data.y_pred-data.y_true).to_numpy()
        for first, second in [('unweighted_transformer', 'weighted_transformer'),
                              ('unweighted_transformer_aux', 'weighted_transformer_aux'),
                              ('weighted_transformer', 'weighted_transformer_aux'),
                              ('unweighted_transformer', 'unweighted_transformer_aux')]:
            comparisons.append({'first': first, 'second': second, **interval(errors[first]-errors[second], config)})
        interaction = ((errors['weighted_transformer']-errors['weighted_transformer_aux'])-
                       (errors['unweighted_transformer']-errors['unweighted_transformer_aux']))
        json_write(out/'auxiliary_weighting_interaction.json',
                   {'description': 'positive: larger auxiliary MAE gain with density weighting; exploratory',
                    **interval(interaction, config)})
    pd.DataFrame(comparisons).to_csv(out/'paired_patient_comparisons.csv', index=False)
    if all_missing:
        missing = pd.concat(all_missing, ignore_index=True)
        missing.to_csv(out/'patient_missingness_errors.csv', index=False)
        missing_summary = missing.groupby(['condition', 'pattern', 'n_retained']).agg(
            n_patients=('patient_id', 'nunique'), absolute_error=('absolute_error', 'mean'),
            degradation=('degradation', 'mean')).reset_index()
        missing_summary.to_csv(out/'missingness_summary.csv', index=False)
        if complete:
            assert missing.groupby('condition').patient_id.nunique().eq(212).all()
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            figure, axes = plt.subplots(1, 2, figsize=(11, 4))
            for condition, part in missing_summary[missing_summary.pattern.eq('random')].groupby('condition'):
                axes[0].plot(part.n_retained, part.absolute_error, 'o-', label=condition)
                axes[1].plot(part.n_retained, part.degradation, 'o-', label=condition)
            for axis, label in zip(axes, ['MAE (g/cm²)', 'MAE increase versus seven levels']):
                axis.set(xlabel='Retained vertebrae', ylabel=label, xticks=[3, 4, 5, 6, 7])
                axis.grid(alpha=.2)
            axes[0].legend(fontsize=6)
            figure.tight_layout()
            save_figure(figure, out/'density_transfer_missingness')
    lines = ['# 实验005B：同领域分布加权方法迁移', '', f'北京时间：{now.isoformat()}', '',
             f'完成{len(rows)}/10项。四条件目前共同完成外折：{balanced}；只比较相同外折和患者。', '',
             '## 迁移内容与结果范围', '',
             '参考Kang等CT/DXA研究的分布加权Huber原则，采用只由211名内部训练患者拟合的有界密度权重。Gaussian KDE、权重范围0.5—2及均值1是本项目预先固定的适配；不是原文精确复现，也不是已确立的原创算法。',
             '普通和局部辅助Transformer各五折、种子42，各50轮；前十轮保持原始共同热身，后四十轮只改变患者损失权重。验证仍按未加权MAE选权重；推理无加权。目标、图像、划分、模型和学习率等保持共同设置。',
             '这是在已观察开发结果后登记的探索性单种子补充，不替代原50项，不增加独立患者数，不构成独立外部验证。', '',
             '| 条件 | 完成折数 | n | MAE | RMSE | 预测R² |', '|---|---:|---:|---:|---:|---:|']
    for row in summaries:
        lines.append(f"| {row['condition']} | {row['completed_folds']}/5 | {row['n']} | {row['mae']:.5f} | {row['rmse']:.5f} | {row['r2']:.4f} |")
    lines += ['', '## 同患者差异', '', '| 参照 → 方法 | n | MAE下降 | 条件性95%区间 |', '|---|---:|---:|---:|']
    for row in comparisons:
        lines.append(f"| {row['first']} → {row['second']} | {row['n_patients']} | {row['mean_difference']:.6f} | [{row['lower95']:.6f}, {row['upper95']:.6f}] |")
    lines += ['', '正值表示后者误差较低。区间条件于这些固定模型，未校正多项探索比较；不据单种子或区间跨零与否包装显著性。训练分布定义的低/高数值区间只是BMD数值分组，不是临床诊断类别。', '',
              '## 缺失与来源核验', '',
              '人工缺失使用同一批七节完整患者和共同25种mask，先在患者内平均，同时给出绝对MAE和相对七节的增量。完整五折时为212名患者，不是5300名病例。辅助局部输出仍为患者腰椎整体BMD代理。',
              '每项保留权重、50轮历史、配置、初始化、实际热身匹配、精确内部重放、外折预测及独立CPU审计。密度状态、211个训练ID及逐例权重可重算。59名历史留出影像不读取；混合多中心来源缺少中心归属，不声称中心外验证。',
              '最终判断同时看整体误差、训练分布定义的数值两端、偏差和缺失表现。改善一项而损害其他项应完整报告，负结果保留。', '']
    (out/'实验005B分布加权迁移报告.md').write_text('\n'.join(lines), encoding='utf-8')
    json_write(group/'latest_report.json', {'report': str(out), 'completed_fits': len(rows),
                                          'planned_fits': 10, 'balanced_folds': balanced, 'holdout_evaluated': False})
    return out


def export_bundle(group, report):
    from run_density import J, run_path
    entries = {}
    for path in group.iterdir():
        if path.is_file() and path.suffix in ['.json', '.csv', '.yaml', '.log', '.txt', '.md', '.jsonl']:
            entries[path.name] = path
    for root, prefix in [(group/'source_snapshot', 'source_snapshot'), (Path(report), 'final_report')]:
        for path in root.rglob('*'):
            if path.is_file():
                entries[str(Path(prefix)/path.relative_to(root))] = path
    for fold in range(5):
        for name in ['density_state.json', 'training_density_weights.csv']:
            path = group/'folds'/f'fold{fold}'/name
            entries[str(path.relative_to(group))] = path
    for item in J(group/'schedule.json'):
        run = run_path(group, item['fold'], item['method'])
        for path in run.rglob('*'):
            if path.is_file() and path.name not in ['last.pt', 'last.pt.tmp']:
                entries[str(path.relative_to(group))] = path
    manifest = pd.DataFrame([{'archive_path': name, 'bytes': path.stat().st_size, 'sha256': sha256(path)}
                             for name, path in sorted(entries.items())])
    manifest.to_csv(group/'artifact_manifest.csv', index=False)
    entries['artifact_manifest.csv'] = group/'artifact_manifest.csv'
    archive = group/'final_artifacts.zip'
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as output:
        for name, path in sorted(entries.items()):
            output.write(path, name)
    with zipfile.ZipFile(archive) as check:
        assert check.testzip() is None
        assert sum(n.endswith('/checkpoints/best.pt') for n in check.namelist()) == 10
    json_write(group/'final_delivery.json', {'archive': str(archive), 'bytes': archive.stat().st_size,
               'sha256': sha256(archive), 'best_weights': 10, 'fits': 10, 'report': str(report),
               'entries': len(entries), 'zip_crc_verified': True, 'holdout_evaluated': False})
