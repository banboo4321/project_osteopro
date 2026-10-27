"""Complete-case OOF comparisons, matched loss ablations, and zero-epoch fallback."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch


def report(config, out, source, truth, done):
    from common import dump, read_csv, sha
    from analyze import summarize, table_markdown
    frames = [read_csv(p) for p in sorted((out/'runs').glob('seed*/fold*/*/predictions.csv'))]
    assert len(frames) == 45
    adapters = pd.concat(frames, ignore_index=True)
    previous_natural = read_csv(source/'analysis/outer_predictions.csv'); previous_natural['role'] = 'outer'
    previous_masked = read_csv(source/'analysis/mask_predictions.csv'); previous_masked['role'] = 'outer_mask'
    combined = pd.concat([adapters, previous_natural, previous_masked], ignore_index=True)
    aggregate, missing = summarize(combined, out/'analysis')
    natural = combined[combined.role.eq('outer')].copy()
    natural['error'] = abs(natural.y_true-natural.y_pred)
    errors = natural.groupby(['patient_id','method']).error.mean().unstack('method')
    pairs = [('adapter_consistency','adapter_regression'), ('adapter_adacon','adapter_regression'),
             ('adapter_regression','fusion_set_subset'), ('adapter_consistency','fusion_set_subset'),
             ('adapter_adacon','fusion_set_subset'), ('adapter_adacon','006_fusion_ridge'),
             ('adapter_adacon','006_combined_lasso')]
    rng = np.random.default_rng(config['analysis']['bootstrap_seed']); rows = []
    for new, ref in pairs:
        p = errors[[new,ref]].dropna(); assert len(p) == 330
        reduction = p[ref].to_numpy()-p[new].to_numpy()
        samples = rng.integers(0,330,(config['analysis']['bootstrap_samples'],330))
        lo, hi = np.quantile(reduction[samples].mean(1),[.025,.975])
        rows.append(dict(new=new,reference=ref,n=330,mae_reduction=float(reduction.mean()),
                         conditional_ci_low=float(lo),conditional_ci_high=float(hi)))
    comparisons = pd.DataFrame(rows); comparisons.to_csv(out/'analysis/paired_comparisons.csv',index=False)
    audit = []
    for r in done:
        d=out/'runs'/f"seed{r['seed']}"/f"fold{r['fold']}"/r['method']
        log=read_csv(d/'epochs.csv'); assert len(log)==101 and log.epoch.tolist()==list(range(101))
        best=log.sort_values(['score','epoch']).iloc[0]
        assert best.epoch == r['best_epoch']
        assert abs(best.score-r['best_validation_score'])<1e-15
        assert sha(d/'best.pt')==r['best_weight_sha256'] and sha(d/'last.pt')==r['last_weight_sha256']
        assert set(r['target_scaling_ids'])==set(r['ecdf_fitted_ids'])==set(r['role_ids']['train'])
        assert not set(r['role_ids']['train']) & (set(r['role_ids']['inner_val'])|set(r['role_ids']['outer']))
        state=torch.load(d/'best.pt',map_location='cpu',weights_only=False)
        assert state['epoch']==r['best_epoch']
        audit.append(dict(method=r['method'],seed=r['seed'],fold=r['fold'],best_epoch=r['best_epoch'],
                          best_sha256=r['best_weight_sha256'],full_log_valid=True,exact_replay=r['prediction_replay_exact']))
    dump(out/'analysis/run_audit.json',dict(status='passed',n=45,runs=audit))
    selected=pd.DataFrame([dict(method=r['method'],seed=r['seed'],fold=r['fold'],best_epoch=r['best_epoch'],
                               best_validation_score=r['best_validation_score']) for r in done])
    selected.to_csv(out/'analysis/selected_epochs.csv',index=False)
    fallback=selected.groupby('method').agg(runs=('best_epoch','size'),epoch0=('best_epoch',lambda x:int((x==0).sum())),median_epoch=('best_epoch','median'))
    fallback.to_csv(out/'analysis/fallback_summary.csv')
    names=['005_aux','006_combined_lasso','006_fusion_ridge','set_subset','fusion_set_subset',
           'adapter_regression','adapter_consistency','adapter_adacon']
    k3=missing[missing.pattern.eq('random') & missing.n_retained.isin([3,7]) & missing.method.isin(names)]
    text='# 实验007B最终报告：非线性适配、一致性与AdaCon\n\n日期：2026-10-19。固定45次×100轮已完成；无影像读取或CNN训练。\n\n'
    text+='## 主要结果\n\n相同330名开发患者真实外层五折，每方法三种子平均；并非990名患者或外部验证。单次50轮005编码器保持冻结，本阶段只训练小残差头。\n\n'
    text+=table_markdown(aggregate.loc[names,['mae','rmse','r2','seed_mae_sd','n_seeds']])+'\n\n'
    text+='## 同患者人工缺失\n\n仅同212七节完整病例，25mask先患者内汇总，种子再患者内平均，不把mask当样本。\n\n'+table_markdown(k3)+'\n\n'
    text+='## 配套损失对照\n\n正数代表MAE降低；条件性患者bootstrap区间，不作多重比较后的确证显著性宣称。AdaCon必须先看相对同结构纯回归adapter_regression，而不能只看相对较弱历史模型。\n\n'+table_markdown(comparisons)+'\n\n'
    text+='## 是否需要回退到未适配的Ridge\n\n三个变体均从相同基预测精确起步，并允许内部验证选epoch0；仍全部训练100轮保存last。epoch0不代表训练故障，代表内部选择未支持适配。\n\n'+table_markdown(fallback)+'\n\n'
    text+='## 审计\n\n45个best及last权重、101行含epoch0日志、最佳epoch选择、加载精确预测重放、15组共同初始化与采样计划均已检查。训练ECDF及目标尺度只有211人；没有外折标签图、没有将同患者椎体当独立负例。实际batch64患者、每人两视图，末批按64归一。所有旧模型只读。\n\n'
    text+='## 论文解释\n\n这是已有AdaCon损失在冻结患者级融合表征上的迁移，不能称新算法或原论文端到端复现；若未优于纯回归，只能说明当前设置不支持该迁移。不能推广为所有对比学习无效。007B继续复用53人选择权重和反复探索的330人开发队列，证据仍为探索性内部评价。\n\n'
    text+='原文：https://arxiv.org/html/2112.11700v1 。适用边界和完整参数见source_snapshot/docs/protocol.md及configs/study.yaml。所有负结果留存，不在外折上挑损失权重。\n'
    (out/'analysis/实验007B最终报告_20261019.md').write_text(text,encoding='utf-8')
    figures(out/'analysis',aggregate,missing,names)


def figures(directory, aggregate, missing, names):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none','font.size':10})
    d=directory/'figures';d.mkdir()
    fig,ax=plt.subplots(figsize=(9,5.5)); v=aggregate.loc[names,'mae']
    ax.barh(names[::-1],v.iloc[::-1],color=['#007c91' if 'adapter' in n else '#9bb0bb' for n in names[::-1]])
    for i,value in enumerate(v.iloc[::-1]):ax.text(value+.0006,i,f'{value:.4f}',va='center',fontsize=9)
    ax.set(xlim=(0,max(v)*1.14),xlabel='Natural-availability MAE (g/cm²); lower is better',title='Matched adapter loss ablations: 330 patients, three seed means')
    fig.tight_layout()
    for ext in ('png','pdf','svg'):fig.savefig(d/f'adapter_comparison.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for n in ['006_fusion_ridge','fusion_set_subset','adapter_regression','adapter_consistency','adapter_adacon']:
        f=missing[missing.method.eq(n) & missing.pattern.eq('random')].sort_values('n_retained')
        ax.plot(f.n_retained,f.mae,marker='o',label=n)
    ax.set(xlabel='Retained labelled patches (same 212 patients)',ylabel='Patient-mean MAE (g/cm²)',xticks=[3,4,5,6,7]);ax.legend(fontsize=9);ax.grid(alpha=.2);fig.tight_layout()
    for ext in ('png','pdf','svg'):fig.savefig(d/f'adapter_missingness.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
