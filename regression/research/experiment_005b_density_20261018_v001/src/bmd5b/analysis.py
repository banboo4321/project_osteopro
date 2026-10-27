"""Dated progress, balanced outer-fold comparisons and verified result exports."""
from pathlib import Path
from datetime import datetime,timedelta,timezone
import json
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .reference.common import json_write,sha256
from .reference.reporting import metrics,prediction_figures,save_figure


def interval(values,config):
    x=np.asarray(values); rng=np.random.default_rng(config['analysis']['bootstrap_seed'])
    samples=x[rng.integers(0,len(x),(config['analysis']['bootstrap_resamples'],len(x)))].mean(1)
    return {'n_patients':len(x),'mae_reduction':float(x.mean()),'lower95':float(np.quantile(samples,.025)),'upper95':float(np.quantile(samples,.975))}


def report(group):
    import yaml
    config=yaml.safe_load((group/'config.yaml').read_text())
    now=datetime.now(timezone(timedelta(hours=8)))
    out=group/'reports'/now.strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True,exist_ok=False)
    all_rows=[]; predictions={}; missing=[]
    for run in sorted((group/'folds').glob('fold*/seed*/runs/*')):
        if not (run/'status.json').exists():continue
        status=json.loads((run/'status.json').read_text())
        if status['status']!='completed':continue
        assert sha256(run/'checkpoints/best.pt')==status['best_checkpoint_sha256'] and status['inner_replay_exact']
        d=pd.read_csv(run/'outer_predictions.csv',dtype={'patient_id':str},float_precision='round_trip')
        assert d.patient_id.is_unique and len(d)==66
        m=metrics(d.y_true,d.y_pred)
        all_rows.append({'fold':status['fold'],'seed':status['seed'],'method':status['method'],**m,'selected_epoch':status['best_epoch']})
        predictions[status['fold'],status['seed'],status['method']]=d.set_index('patient_id').sort_index()
        path=run/'missingness_outer/patient_averaged_errors.csv'
        if path.exists():
            x=pd.read_csv(path,dtype={'patient_id':str}); x['fold']=status['fold'];x['seed']=status['seed'];x['method']=status['method'];missing.append(x)
    table=pd.DataFrame(all_rows); table.to_csv(out/'completed_fits.csv',index=False)
    summaries=[]; oof={}
    if len(table):
        for (seed,method),part in table.groupby(['seed','method']):
            folds=sorted(part.fold.tolist())
            d=pd.concat([predictions[f,seed,method].reset_index() for f in folds],ignore_index=True)
            assert d.patient_id.is_unique and len(d)==66*len(folds)
            summaries.append({'seed':seed,'method':method,'completed_outer_folds':len(folds),**metrics(d.y_true,d.y_pred)})
            d.to_csv(out/f'outer_predictions_{method}_seed{seed}.csv',index=False)
            oof[seed,method]=d.set_index('patient_id').sort_index()
            if len(folds)==5:prediction_figures(d,out/f'figures/{method}_seed{seed}',f'Five outer folds; n=330; {method}; seed {seed}')
    summary=pd.DataFrame(summaries); summary.to_csv(out/'outer_summary.csv',index=False)
    paired=[]
    for first,second in [('transformer','transformer_aux'),('transformer','gap_matched'),('mean','transformer'),('gated_mil','transformer_aux'),('legacy_stats','transformer_aux')]:
        key1,key2=(42,first),(42,second)
        if key1 not in oof or key2 not in oof:continue
        a,b=oof[key1],oof[key2]; ids=a.index.intersection(b.index)
        if not len(ids):continue
        a,b=a.loc[ids],b.loc[ids]
        assert np.array_equal(a.y_true.to_numpy(),b.y_true.to_numpy())
        paired.append({'first':first,'second':second,'seed':42,**interval((a.y_pred-a.y_true).abs()-(b.y_pred-b.y_true).abs(),config)})
    pd.DataFrame(paired).to_csv(out/'paired_patient_errors.csv',index=False)
    if all((seed,m) in oof and len(oof[seed,m])==330 for seed in (42,2026,3407) for m in ('transformer','transformer_aux')):
        values=[]
        for seed in (42,2026,3407):
            a,b=oof[seed,'transformer'],oof[seed,'transformer_aux']
            assert a.index.equals(b.index)
            values.append(((a.y_pred-a.y_true).abs()-(b.y_pred-b.y_true).abs()).to_numpy())
        json_write(out/'three_seed_primary_contrast.json',{'seed_pairs':3,**interval(np.mean(values,axis=0),config),
                                                         'scope':'same330 patients; seed-averaged errors; not an ensemble or990 patients'})
    if missing:
        errors=pd.concat(missing,ignore_index=True); errors.to_csv(out/'patient_missingness_errors.csv',index=False)
        pooled=errors.groupby(['seed','method','pattern','n_retained']).agg(n_patients=('patient_id','nunique'),absolute_error=('absolute_error','mean'),degradation=('degradation','mean')).reset_index()
        pooled.to_csv(out/'missingness_summary.csv',index=False)
        if len(summary) and (summary.completed_outer_folds==5).any():
            complete_methods=set(summary[(summary.seed==42)&(summary.completed_outer_folds==5)].method)
            figure,axes=plt.subplots(1,2,figsize=(11,4))
            for method in sorted(complete_methods):
                d=pooled[(pooled.seed==42)&pooled.method.eq(method)&pooled.pattern.eq('random')]
                if len(d):
                    axes[0].plot(d.n_retained,d.absolute_error,'o-',label=method)
                    axes[1].plot(d.n_retained,d.degradation,'o-',label=method)
            for axis,label in zip(axes,('MAE (g/cm²)','MAE increase versus seven levels')):
                axis.set(xlabel='Retained vertebrae',ylabel=label,xticks=[3,4,5,6,7]);axis.grid(alpha=.2)
            axes[0].legend(fontsize=7);figure.tight_layout();save_figure(figure,out/'missingness_outer')
    lines=['# 实验005进展：患者级外层五折与文献方法迁移','',f'北京时间：{now.isoformat()}','',
           f'新增完整训练及后处理完成 {len(all_rows)}/50。主矩阵6方法×5外折×种子42；普通Transformer与局部辅助方法另补两个种子，共20次。','',
           '## 已完成条件','','| 外折 | 种子 | 方法 | MAE | RMSE | 预测R² | 内部选中轮次 |','|---:|---:|---|---:|---:|---:|---:|']
    for r in all_rows:lines.append(f'| {r["fold"]} | {r["seed"]} | {r["method"]} | {r["mae"]:.5f} | {r["rmse"]:.5f} | {r["r2"]:.4f} | {r["selected_epoch"]} |')
    lines+=['','## 当前合并外折结果','','只有相同完成外折、相同患者范围的方法可以配对比较；未齐五折的数值不是最终330例结果。','','| 种子 | 方法 | 已完成外折 | n | MAE | RMSE | 预测R² |','|---:|---|---:|---:|---:|---:|---:|']
    for r in summaries:lines.append(f'| {r["seed"]} | {r["method"]} | {r["completed_outer_folds"]}/5 | {r["n"]} | {r["mae"]:.5f} | {r["rmse"]:.5f} | {r["r2"]:.4f} |')
    lines+=['','## 同患者配对比较','','正值表示第二个方法MAE更低；仅条件性描述，部分外折时不作稳定结论。','','| 参照 → 方法 | n | MAE下降 | 条件性95%区间 |','|---|---:|---:|---:|']
    for r in paired:lines.append(f'| {r["first"]} → {r["second"]} | {r["n_patients"]} | {r["mae_reduction"]:.6f} | [{r["lower95"]:.6f}, {r["upper95"]:.6f}] |')
    lines+=['','## 设计与解释边界','',
            '固定330名开发患者，5个互斥外折各66人；每折211人内部训练、53人内部选权重。59名历史留出不读影像、不预测。每个模型从头初始化，没有复用见过外折患者的旧权重。',
            '局部辅助方法迁移自胸片多ROI BMD的局部/整体监督思想，改为真实3D胸椎和一个报告整体标签。辅助输出是患者BMD代理，不能称胸椎局部真值；属于文献适配和待检验假设。',
            '主指标MAE，50轮固定预算，10轮共同热身，内部验证选择权重；外折未参与epoch/超参数选择。间隔和辅助模型共享初始参数匹配，实际热身逐项核验。',
            '这些患者此前参与过探索开发，当前五折是冻结方案后的内部外层评价，不是新外部队列。折模型共享训练患者；患者bootstrap区间以已拟合模型为条件，不覆盖完整开发/训练不确定性。',
            '只有在同患者、同种子和同完成外折范围下比较。多种子不增加人数，人工mask先患者内平均；始终同时报告绝对误差和相对完整七节的增量。',
            '旧2.12参照迁移其CNN主干到七节输入，并附加共同强度统计及覆盖信息；没有复制缺失椎体、使用旧平均标签或加载旧权重。它是共同任务适配，不能称严格复现旧图分数。','',
            '## 文件与审计','', '源代码、注册协议、患者划分、缩放来源、初始化、50轮历史、best/last权重、内部预测精确重放、外折预测和缺失分析均保留。每次完成后追加events.jsonl并生成新的带日期报告；不删除旧失败或负结果。','']
    (out/'progress_zh.md').write_text('\n'.join(lines),encoding='utf-8')
    json_write(group/'latest_report.json',{'report':str(out),'completed_fits':len(all_rows),'planned_fits':50,'holdout_evaluated':False})
    return out


def export_results(group,report_path):
    archive=group/'final_artifacts.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(group.rglob('*')):
            if not path.is_file() or path==archive or path.name in ('last.pt','last.pt.tmp') or path.suffix=='.zip':continue
            z.write(path,str(path.relative_to(group)))
    json_write(group/'final_delivery.json',{'archive':str(archive),'bytes':archive.stat().st_size,'sha256':sha256(archive),
                                          'report':str(report_path),'fits':50,'holdout_evaluated':False})
