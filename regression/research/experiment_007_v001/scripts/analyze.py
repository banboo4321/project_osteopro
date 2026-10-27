"""OOF aggregation without promoting folds, seeds, or masks to patients."""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from common import dump, metric, read_csv, sha
from models import neural_views


def collected(out):
    frames = []
    for p in sorted((out/'models').glob('*/seed*/fold*/*/predictions.csv')):
        f = read_csv(p); f['method'] = f.family+'_'+f.policy; frames.append(f)
    return pd.concat(frames, ignore_index=True)


def summarize(predictions, directory):
    directory.mkdir(parents=True, exist_ok=False)
    natural = predictions[predictions.role.eq('outer')].copy()
    masks = predictions[predictions.role.eq('outer_mask')].copy()
    assert not natural.duplicated(['method', 'seed', 'patient_id']).any()
    rows = []
    for (method, seed), group in natural.groupby(['method', 'seed']):
        assert len(group) == 330 and group.patient_id.nunique() == 330
        rows.append(dict(method=method, seed=seed, **metric(group.y_true, group.y_pred)))
    seeds = pd.DataFrame(rows); seeds.to_csv(directory/'seed_metrics.csv', index=False)
    aggregate = seeds.groupby('method')[['mae', 'rmse', 'r2', 'bias', 'calibration_slope', 'calibration_intercept']].mean()
    aggregate['seed_mae_sd'] = seeds.groupby('method').mae.std()
    aggregate['n_seeds'] = seeds.groupby('method').seed.nunique()
    aggregate['n_patients'] = 330
    aggregate.to_csv(directory/'mean_metrics.csv')
    natural.to_csv(directory/'outer_predictions.csv', index=False)
    masks['absolute_error'] = abs(masks.y_pred-masks.y_true)
    keys = ['method', 'seed', 'patient_id', 'pattern', 'n_retained']
    per_seed = masks.groupby(keys, as_index=False).absolute_error.mean()
    full = per_seed[per_seed.pattern.eq('random') & per_seed.n_retained.eq(7)][['method', 'seed', 'patient_id', 'absolute_error']]
    full = full.rename(columns={'absolute_error': 'full_error'})
    per_seed = per_seed.merge(full, on=['method', 'seed', 'patient_id'], validate='many_to_one')
    per_seed['degradation'] = per_seed.absolute_error-per_seed.full_error
    per_patient = per_seed.groupby(['method', 'patient_id', 'pattern', 'n_retained'], as_index=False)[['absolute_error', 'degradation']].mean()
    missing = per_patient.groupby(['method', 'pattern', 'n_retained']).agg(n=('patient_id', 'nunique'), mae=('absolute_error', 'mean'), degradation=('degradation', 'mean')).reset_index()
    assert missing.n.eq(212).all()
    per_seed.to_csv(directory/'seed_patient_missingness.csv', index=False)
    per_patient.to_csv(directory/'patient_missingness.csv', index=False)
    missing.to_csv(directory/'missingness_summary.csv', index=False)
    masks.to_csv(directory/'mask_predictions.csv', index=False)
    return aggregate, missing


def table_markdown(table):
    # Keep report generation independent of optional tabulate.
    table = table.reset_index() if table.index.name else table.copy()
    columns = list(table.columns)
    lines = ['| '+' | '.join(columns)+' |', '| '+' | '.join(['---']*len(columns))+' |']
    for row in table.itertuples(index=False, name=None):
        lines.append('| '+' | '.join(f'{v:.6f}' if isinstance(v, (float, np.floating)) else str(v) for v in row)+' |')
    return '\n'.join(lines)


def interim(out, config):
    f = collected(out)
    assert len(f[['family', 'policy', 'fold']].drop_duplicates()) == 20
    metrics, missing = summarize(f, out/'radiomics_stage')
    report = '# 实验007影像组学机制阶段（20/80个最终模型）\n\n'
    report += '时间：2026-10-19。五折330人均齐；这只是无神经特征阶段，不能替代尚未完成的神经迁移结论。\n\n'
    report += table_markdown(metrics[['mae', 'rmse', 'r2']])+'\n\n'
    report += '同212名完整者随机三节与七节：\n\n'+table_markdown(missing[missing.pattern.eq('random') & missing.n_retained.isin([3,7])])
    report += '\n\n所有视图按患者等权；53人内部选择固定alpha，66人外折不参与选择。未改变冻结方案，后续继续原定60模型。\n'
    (out/'radiomics_stage/阶段进展_20261019.md').write_text(report, encoding='utf-8')


def references(config, truth):
    root = Path(config['study']['previous']); frames = []
    radio = read_csv(root/'regression/outer_predictions.csv')
    radio = radio[radio.method.isin(['combined_lasso', 'combined_ridge'])].copy()
    radio['seed'] = 0; radio['method'] = '006_'+radio.method; frames.append(radio)
    old = read_csv(root/'incremental/outer_predictions.csv')
    old = old[old.method.isin(['fusion_ridge', 'deep_ridge'])].copy()
    old['method'] = '006_'+old.method; frames.append(old)
    for seed in config['study']['seeds']:
        for fold in config['study']['folds']:
            p = root/'frozen_features'/f'seed{seed}'/f'fold{fold}'
            f = read_csv(p/'full_index.csv'); f = f[f.role.eq('outer')].copy()
            f['y_true'] = truth.loc[f.patient_id].to_numpy(); f['method'] = '005_aux'
            f['seed'], f['fold'] = seed, fold; frames.append(f)
    natural = pd.concat(frames, ignore_index=True)
    masks = read_csv(root/'independent_analysis/all_missingness_predictions.csv')
    masks = masks[masks.method.isin(['combined_lasso', 'combined_ridge', 'fusion_ridge', 'deep_ridge', 'old_aux'])].copy()
    masks['method'] = masks.method.map(lambda m: '005_aux' if m == 'old_aux' else '006_'+m)
    # Old baseline seed=-1 maps to the single deterministic fit; seed identities are not patient IDs.
    masks.loc[masks.seed.eq(-1), 'seed'] = 0
    return natural, masks


def comparisons(natural, config, directory):
    f = natural.copy(); f['error'] = abs(f.y_pred-f.y_true)
    errors = f.groupby(['method', 'patient_id']).error.mean().unstack(0)
    comparisons = [('wide_subset', 'wide_natural'), ('set_subset', 'set_natural'),
                   ('set_natural', 'wide_natural'), ('set_subset', 'wide_subset'),
                   ('deep_subset', 'deep_natural'), ('fusion_set_subset', 'fusion_set_natural'),
                   ('fusion_set_subset', 'deep_subset'), ('fusion_set_natural', 'deep_natural'),
                   ('fusion_set_subset', '006_fusion_ridge'), ('fusion_set_subset', '006_combined_lasso'),
                   ('fusion_set_subset', '005_aux')]
    rng = np.random.default_rng(config['analysis']['bootstrap_seed']); rows = []
    for new, ref in comparisons:
        pair = errors[[new, ref]].dropna(); assert len(pair) == 330
        gain = pair[ref].to_numpy()-pair[new].to_numpy()
        draws = rng.integers(0, len(gain), (config['analysis']['bootstrap_samples'], len(gain)))
        lo, hi = np.quantile(gain[draws].mean(1), [.025, .975])
        rows.append(dict(new=new, reference=ref, n=330, mae_reduction=float(gain.mean()),
                         relative_reduction=float(gain.mean()/pair[ref].mean()), conditional_ci_low=float(lo), conditional_ci_high=float(hi)))
    result = pd.DataFrame(rows); result.to_csv(directory/'paired_comparisons.csv', index=False)
    return result


def audit_models(config, out, table, indexes, truth):
    rows = []
    for family in ['wide', 'set', 'deep', 'fusion_set']:
        seeds = [0] if family in ('wide', 'set') else config['study']['seeds']
        for seed in seeds:
            for fold in config['study']['folds']:
                index = indexes[fold]
                if family in ('wide', 'set'):
                    x, cols = table.transform(index, family)
                else:
                    deep, dcols = neural_views(config, out, index, seed, fold)
                    radio, rcols = table.transform(index, 'set')
                    x, cols = (deep, dcols) if family == 'deep' else (np.c_[radio, deep], rcols+dcols)
                for policy in config['models']['training_policies']:
                    d = out/'models'/family/f'seed{seed}'/f'fold{fold}'/policy
                    state = json.loads((d/'status.json').read_text()); scope = json.loads((d/'training_scope.json').read_text())
                    assert state['status'] == 'completed' and sha(d/'model.joblib') == state['model_sha256']
                    assert sha(d/'predictions.csv') == state['prediction_sha256']
                    assert {k: len(v) for k, v in scope['ids'].items()} == {'train': 211, 'inner_val': 53, 'outer': 66}
                    assert set(scope['actual_fit_ids']) == set(scope['preprocessing_ids']) == set(scope['ids']['train'])
                    assert all(abs(w-1) < 1e-14 for w in scope['training_patient_weight_sums'].values())
                    saved = joblib.load(d/'model.joblib'); assert saved['feature_columns'] == cols
                    pred = read_csv(d/'predictions.csv')
                    with threadpool_limits(limits=1):
                        actual = saved['regressor'].predict(saved['preprocessor'].transform(x))
                    assert np.array_equal(actual, pred.y_pred.to_numpy())
                    assert np.array_equal(pred.y_true.to_numpy(), truth.loc[index.patient_id].to_numpy())
                    candidates = read_csv(d/'validation_candidates.csv')
                    best = candidates.sort_values(['score', 'alpha']).iloc[0]
                    assert best.alpha == saved['selected_alpha'] and len(candidates) == 5
                    support = saved['preprocessor'].named_steps['variance'].get_support()
                    pd.DataFrame({'feature': np.array(cols)[support], 'coefficient': saved['regressor'].coef_}).to_csv(d/'coefficients.csv', index=False)
                    rows.append(dict(family=family, seed=seed, fold=fold, policy=policy, exact_replay=True,
                                     patient_weights_valid=True, model_sha256=state['model_sha256']))
    assert len(rows) == 80
    # Bind all reused deep predictions to immutable original neural weights, not just cache names.
    weights = []
    for p in sorted((out/'caches').glob('seed*/fold*/provenance.json')):
        j = json.loads(p.read_text()); checkpoint = Path(j['source_run'])/'checkpoints/best.pt'
        assert sha(checkpoint) == j['checkpoint_sha256']
        weights.append(dict(fold=j['fold'], seed=j['seed'], sha256=j['checkpoint_sha256']))
    assert len(weights) == 15
    dump(out/'analysis/model_audit.json', dict(status='passed', models_replayed=80, neural_sources_verified=15,
         neural_weight_sources=weights, models=rows, holdout_images_read=False))


def figures(directory, aggregate, missing, natural):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    target = directory/'figures'; target.mkdir()
    show = ['005_aux', '006_combined_lasso', '006_fusion_ridge', 'wide_natural', 'wide_subset',
            'set_natural', 'set_subset', 'deep_natural', 'deep_subset', 'fusion_set_natural', 'fusion_set_subset']
    fig, ax = plt.subplots(figsize=(8.8, 6))
    values = aggregate.loc[show, 'mae']
    ax.barh(show[::-1], values.iloc[::-1], color=['#007c91' if 'subset' in n else '#8fa6b3' for n in show[::-1]])
    ax.set_xlabel('Natural-availability OOF MAE (g/cm²); lower is better')
    ax.set_title('330 development patients; seed means for neural methods')
    for i, value in enumerate(values.iloc[::-1]):
        ax.text(value+.0008, i, f'{value:.4f}', va='center', fontsize=9)
    ax.set_xlim(0, max(values)*1.18); fig.tight_layout()
    save(fig, target/'natural_comparison'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    for method in ['006_combined_lasso', '006_fusion_ridge', '005_aux', 'set_subset', 'deep_subset', 'fusion_set_subset']:
        sub = missing[missing.method.eq(method) & missing.pattern.eq('random')].sort_values('n_retained')
        ax.plot(sub.n_retained, sub.mae, marker='o', label=method)
    ax.set(xlabel='Retained labelled patches (same 212 complete patients)', ylabel='Patient-mean MAE (g/cm²)', xticks=[3,4,5,6,7])
    ax.legend(fontsize=9); ax.grid(alpha=.2); fig.tight_layout()
    save(fig, target/'missingness_comparison'); plt.close(fig)
    f = natural[natural.method.eq('fusion_set_subset') & natural.seed.eq(42)]
    fig, ax = plt.subplots(figsize=(5.5, 5.5)); ax.scatter(f.y_true, f.y_pred, s=15, alpha=.65)
    limits = [min(f.y_true.min(), f.y_pred.min())-.03, max(f.y_true.max(), f.y_pred.max())+.03]
    ax.plot(limits, limits, '--', color='gray'); ax.set(xlim=limits, ylim=limits,
        xlabel='Report overall L1–L4 DXA BMD (g/cm²)', ylabel='OOF prediction (g/cm²)', title='Planned fusion_set_subset, seed 42 (n=330)')
    fig.tight_layout(); save(fig, target/'planned_method_scatter'); plt.close(fig)


def save(fig, name):
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(name.with_suffix('.'+ext), dpi=220, bbox_inches='tight')


def complete(config, out, table, indexes, truth):
    predictions = collected(out)
    assert len(predictions[['family', 'seed', 'fold', 'policy']].drop_duplicates()) == 80
    natural_ref, masks_ref = references(config, truth)
    natural_ref['role'] = 'outer'; masks_ref['role'] = 'outer_mask'
    combined = pd.concat([predictions, natural_ref, masks_ref], ignore_index=True)
    aggregate, missing = summarize(combined, out/'analysis')
    natural = combined[combined.role.eq('outer')].copy()
    pairs = comparisons(natural, config, out/'analysis')
    audit_models(config, out, table, indexes, truth)
    figures(out/'analysis', aggregate, missing, natural)
    planned = 'fusion_set_subset'
    k3 = missing[missing.pattern.eq('random') & missing.n_retained.eq(3)].set_index('method')
    loss = float(aggregate.loc[planned, 'mae']-aggregate.loc['006_fusion_ridge', 'mae'])
    gain = float(1-k3.loc[planned, 'mae']/k3.loc['006_combined_lasso', 'mae'])
    screen = dict(planned_method=planned, natural_mae_change_vs_006_fusion=loss,
                  k3_relative_reduction_vs_006_lasso=gain,
                  natural_within_descriptive_tolerance=loss <= config['analysis']['descriptive_natural_mae_tolerance'],
                  k3_reduction_reaches_descriptive_target=gain >= config['analysis']['descriptive_k3_relative_reduction_target'],
                  k3_not_worse_than_original_aux=bool(k3.loc[planned, 'mae'] <= k3.loc['005_aux', 'mae']))
    dump(out/'analysis/preregistered_descriptive_screen.json', screen)
    report = '# 实验007最终报告：子集训练与可变椎体集合表征\n\n日期：2026-10-19。\n\n'
    report += '## 已完成及可复核性\n\n完成固定80个最终Ridge模型（每模型5个固定alpha候选）；20个影像组学消融、60个三种子神经迁移消融。未训练新CNN，未读取59名历史留出影像。每个模型211训练/53内部选择/66外折，全部自然折外结果覆盖同330名开发患者；不是外部验证。80个序列化模型和预测CSV已逐个独立重放，15个神经权重来源及哈希已重新核对，所有患者训练权重总和严格1。\n\n'
    report += '## 自然可用椎体：主要结果\n\n单位g/cm²，越低MAE越好；神经方法为三种子指标平均，非预测集成。\n\n'
    report += table_markdown(aggregate[['mae','rmse','r2','seed_mae_sd','n_seeds','n_patients']])+'\n\n'
    report += '## 人工缺失：同212名完整患者\n\n重复mask先患者内平均，种子再患者内平均；数量不是新增样本。不是实际重新扫描或物理视野干预，标注patch可含相邻结构。\n\n'
    report += table_markdown(missing[missing.pattern.eq('random') & missing.n_retained.isin([3,7])])+'\n\n'
    report += '## 配对误差差异\n\n正数代表new MAE较reference低，区间按330患者bootstrap2000次；因开发数据重复探索和多比较，只作条件性描述，不宣称确证显著性。\n\n'
    report += table_markdown(pairs)+'\n\n'
    report += '## 事先指定的实用筛查\n\n'+json.dumps(screen, ensure_ascii=False, indent=2)+'\n\n'
    report += 'planned方法固定为fusion_set_subset，不从外折表格挑冠军改名。自然误差容限0.002和随机三节相对强回归降低20%是研究决策阈值，非临床非劣效标准。若不满足不追加调参挽救。\n\n'
    report += '## 这些实验回答什么\n\n'
    for a, b in [('wide_subset','wide_natural'), ('set_subset','set_natural'), ('deep_subset','deep_natural'), ('fusion_set_subset','fusion_set_natural')]:
        reduction = aggregate.loc[b, 'mae']-aggregate.loc[a, 'mae']
        mask_reduction = k3.loc[b, 'mae']-k3.loc[a, 'mae']
        report += f'- {a}对{b}：自然MAE降低{reduction:.6f}，同212人随机三节MAE降低{mask_reduction:.6f}。负数为退步。\n'
    report += '\n集合统计是否优于宽表、缺失训练是否改善鲁棒性、深度是否提供增量，应分别从配套行判断。set汇总保留均值、差异和真实节编号斜率；不把集合统计本身或子集增强当新算法发明。\n\n'
    report += '## 论文判断及边界\n\n当前仍是混合多中心开发队列，无患者中心或设备归属，不能声称跨中心验证。局部输出是患者整体BMD代理，没有真实胸椎局部标签。冻结005编码器的表征已用211标签学习，故本轮只用独立53选择alpha，不制造神经内层CV。新增mask特征使用batch1；自然内部验证沿用006的batch2缓存，数值差异另存natural_numerical_contract.csv，不隐瞒。\n\n'
    report += '本轮只解决冻结表征上的缺失适配与融合，并未证明端到端质量加权、对比学习或纹理预训练有效。若自然与严重缺失不能同时改善，应保留取舍，并根据本轮机制证据再注册后续模型，不靠调整外折指标继续搜索。正文还需数据伦理编号、设备/层厚等描述和临床ROI抽查；缺中心ID时如实作为局限。\n\n'
    report += '文献迁移来源及适用边界见随包source_snapshot/docs/protocol.md：Huang等2025纹理自监督骨密度、SubTab2021子集视图、Wang等局部整体BMD。设备专家需要设备标签，本研究不伪造；本轮不声称复现上述自监督算法。\n'
    (out/'analysis/实验007最终报告_20261019.md').write_text(report, encoding='utf-8')
