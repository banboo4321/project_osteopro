"""Fixed arithmetic controls on completed predictions, no fitting or image IO."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd


def read(path):
    return pd.read_csv(path,dtype={'patient_id':str,'mask_bits':str},float_precision='round_trip')


def metrics(data):
    y,p=data.y_true.to_numpy(),data.y_pred.to_numpy();e=p-y
    return {'n':len(y),'mae':float(abs(e).mean()),'rmse':float(np.sqrt((e**2).mean())),
            'r2':float(1-(e**2).sum()/((y-y.mean())**2).sum())}


def main():
    p=argparse.ArgumentParser();p.add_argument('--artifacts',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    config={'formula':'D + ((K-3)/4)*(F-D)','constant_control':0.5,'parameters_fitted':False,
            'primary_metric':'mae','new_neural_training':False,'holdout_images_read':False,
            'post_hoc_development_exploration':True,'source_sha256':sha(Path(__file__)),
            'protocol_sha256':sha(Path(__file__).with_name('protocol.md'))}
    (a.out/'registration.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    root=a.artifacts
    fusion=read(root/'incremental/outer_predictions.csv');fusion=fusion[fusion.method.eq('fusion_ridge')]
    old=[]
    for source in sorted((root/'frozen_features').glob('seed*/fold*/full_index.csv')):
        x=read(source);x=x[x.role.eq('outer')].copy();x['seed']=int(source.parent.parent.name[4:]);old.append(x)
    old=pd.concat(old).rename(columns={'y_pred':'deep_prediction'})
    full=fusion.merge(old[['patient_id','seed','deep_prediction']],on=['patient_id','seed'],validate='one_to_one')
    manifest=read(a.manifest)
    full=full.merge(manifest[['patient_id','n_levels']],on='patient_id',validate='many_to_one')
    assert len(full)==990 and full.patient_id.nunique()==330 and full.n_levels.between(3,7).all()
    records=[]
    for name,weight in [('original_deep',0.),('direct_fusion',1.),('constant_half',.5),('availability_gate',(full.n_levels-3)/4)]:
        x=full.copy();x['method']=name;x['y_pred']=x.deep_prediction+weight*(x.y_pred-x.deep_prediction);records.append(x)
    predictions=pd.concat(records,ignore_index=True)
    predictions.to_csv(a.out/'outer_predictions.csv',index=False)
    seed_metrics=pd.DataFrame([{'method':m,'seed':int(s),**metrics(g)} for (m,s),g in predictions.groupby(['method','seed'])])
    seed_metrics.to_csv(a.out/'seed_metrics.csv',index=False)
    averages=seed_metrics.groupby('method')[['mae','rmse','r2']].mean()
    averages.to_csv(a.out/'three_seed_mean_metrics.csv')
    errors=predictions.assign(error=lambda x:abs(x.y_pred-x.y_true)).groupby(['method','patient_id']).error.mean().unstack('method')
    rng=np.random.default_rng(20261018);indices=rng.integers(0,330,size=(2000,330));contrasts=[]
    for ref in ['original_deep','direct_fusion','constant_half']:
        diff=errors[ref].to_numpy()-errors.availability_gate.to_numpy();samples=diff[indices].mean(1)
        contrasts.append({'new':'availability_gate','reference':ref,'n_patients':330,'mae_reduction':float(diff.mean()),
                          'lower95':float(np.percentile(samples,2.5)),'upper95':float(np.percentile(samples,97.5))})
    pd.DataFrame(contrasts).to_csv(a.out/'paired_comparisons.csv',index=False)
    masks=read(root/'independent_analysis/all_missingness_predictions.csv')
    f=masks[masks.method.eq('fusion_ridge')];d=masks[masks.method.eq('old_aux')]
    keys=['patient_id','seed','fold','pattern','n_retained','repeat','mask_bits']
    joined=f.merge(d[keys+['y_pred']].rename(columns={'y_pred':'deep_prediction'}),on=keys,validate='one_to_one')
    assert joined.patient_id.nunique()==212 and len(joined)==212*25*3
    records=[]
    for name,weight in [('original_deep',0.),('direct_fusion',1.),('constant_half',.5),('availability_gate',(joined.n_retained-3)/4)]:
        x=joined.copy();x['method']=name;x['y_pred']=x.deep_prediction+weight*(x.y_pred-x.deep_prediction);records.append(x)
    masked=pd.concat(records,ignore_index=True);masked['error']=abs(masked.y_pred-masked.y_true)
    masked.to_csv(a.out/'mask_predictions.csv',index=False)
    patient=masked.groupby(['method','seed','patient_id','pattern','n_retained'],as_index=False).error.mean()
    seven=patient[patient.n_retained.eq(7)].set_index(['method','seed','patient_id']).error
    patient['degradation']=[e-seven.loc[(m,s,p)] for m,s,p,e in patient[['method','seed','patient_id','error']].itertuples(index=False,name=None)]
    averaged=patient.groupby(['method','patient_id','pattern','n_retained'],as_index=False)[['error','degradation']].mean()
    averaged.to_csv(a.out/'patient_missingness.csv',index=False)
    summary=averaged.groupby(['method','pattern','n_retained'],as_index=False).agg(n=('patient_id','nunique'),mae=('error','mean'),degradation=('degradation','mean'))
    summary.to_csv(a.out/'missingness_summary.csv',index=False)
    natural=predictions.assign(error=lambda x:abs(x.y_pred-x.y_true)).groupby(['method','patient_id','n_levels'],as_index=False).error.mean()
    natural.groupby(['method','n_levels']).agg(n=('patient_id','nunique'),mae=('error','mean')).to_csv(a.out/'natural_coverage_description.csv')
    lines=['# 实验006C：固定可用性门控对照','',
           '这是观察006缺失结果后登记的开发性探索。没有新增拟合、参数搜索或影像读取。',
           'D为原局部辅助模型，F为006直接融合，固定门控为 D + ((K−3)/4)×(F−D)。',
           '三块回到D、七块等于F由公式保证，不是独立学习成果；不称为经过验证的质量权重。','',
           '| 方法 | 三种子平均MAE | 平均RMSE | 平均预测R² |','|---|---:|---:|---:|']
    for m,r in averages.iterrows():lines.append(f'| {m} | {r.mae:.6f} | {r.rmse:.6f} | {r.r2:.4f} |')
    lines+=['','| 方法 | 随机保留块数 | n | MAE | 相对七块增量 |','|---|---:|---:|---:|---:|']
    for r in summary[summary.pattern.eq('random')].itertuples():lines.append(f'| {r.method} | {r.n_retained} | {r.n} | {r.mae:.6f} | {r.degradation:.6f} |')
    lines+=['','模型和分割来源、队列开发重用、212人mask解释范围沿用006限制。','必须同时报告自然可用精度和缺失取舍；不只挑三块端点宣称全面改善。']
    (a.out/'实验006C固定可用性门控报告_20261018.md').write_text('\n'.join(lines),encoding='utf-8')
    (a.out/'status.json').write_text(json.dumps({'status':'completed','patients':330,'missingness_patients':212,'models_fitted':0,'holdout_images_read':False}),encoding='utf-8')
    print(averages.to_json(orient='index'))


if __name__=='__main__':main()
