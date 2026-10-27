"""Prespecified common masks and inner-tuned low-cost outer baselines."""
import hashlib
import itertools
import json
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from .engine import loader, device
from .reference.common import json_write,sha256
from .reference.reporting import metrics


def masks_for_patient(pid, analysis):
    rng=np.random.default_rng(analysis['bootstrap_seed']+int(hashlib.sha256(pid.encode()).hexdigest()[:8],16))
    rows=[]
    for count in range(3,8):
        choices=list(itertools.combinations(range(7),count))
        maximum=7 if count==6 and analysis['include_all_single_level_deletions'] else analysis['random_masks_per_count']
        if len(choices)>maximum:choices=[choices[i] for i in sorted(rng.choice(len(choices),maximum,replace=False))]
        for repeat,pos in enumerate(choices):rows.append({'pattern':'random','n_retained':count,'repeat':repeat,'mask_bits':''.join('1' if i in pos else '0' for i in range(7))})
        if count<7:
            for name,pos in [('cranial_truncation',range(7-count,7)),('caudal_truncation',range(count))]:
                rows.append({'pattern':name,'n_retained':count,'repeat':0,'mask_bits':''.join('1' if i in pos else '0' for i in range(7))})
    return rows


@torch.inference_mode()
def analyze_missingness(model,run,frame,stats,scalers,config,method,outer):
    model.eval(); complete=frame[frame.n_levels.eq(7)].copy(); records=[]; proxies=[]
    targets=frame.set_index('patient_id').target.to_dict()
    full_predictions=outer.set_index('patient_id').y_pred.to_dict()
    dl=loader(complete,config,stats,False,torch.Generator().manual_seed(99),batch_size=1)
    for batch in dl:
        batch=device(batch); pid=batch['patient_id'][0]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            if method!='legacy_stats':
                tokens,valid=model.encode(batch['images'],batch['statistics'],batch['levels'],batch['patient_indices'],1)
                if method=='transformer_aux':
                    local=model.local_predictions(tokens).float().cpu().numpy()[0]*scalers['target_std']+scalers['target_mean']
                    proxies.extend({'patient_id':pid,'level':i+6,'patient_BMD_proxy':float(v),'patient_report_BMD':targets[pid]} for i,v in enumerate(local))
        for mask in masks_for_patient(pid,config['analysis']):
            selected=torch.tensor([[x=='1' for x in mask['mask_bits']]],device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=model(batch,selected) if method=='legacy_stats' else model.fuse(tokens,selected)
            pred=float(out.float().cpu().item()*scalers['target_std']+scalers['target_mean'])
            if mask['n_retained']==7:
                assert abs(pred-full_predictions[pid])<2e-6,(method,pid,'Full mask replay differs')
            records.append({'patient_id':pid,**mask,'y_true':targets[pid],'y_pred':pred,'absolute_error':abs(pred-targets[pid])})
    assert complete.patient_id.nunique()==len(complete)
    outdir=run/'missingness_outer'; outdir.mkdir(exist_ok=False)
    data=pd.DataFrame(records)
    if len(data):
        data.to_csv(outdir/'all_mask_predictions.csv',index=False)
        grouped=data.groupby(['patient_id','pattern','n_retained'],as_index=False).absolute_error.mean()
        baseline=grouped[grouped.n_retained.eq(7)].set_index('patient_id').absolute_error
        grouped['degradation']=grouped.absolute_error-grouped.patient_id.map(baseline)
        grouped.to_csv(outdir/'patient_averaged_errors.csv',index=False)
        grouped.groupby(['pattern','n_retained'])[['absolute_error','degradation']].mean().to_csv(outdir/'summary.csv')
    if proxies:pd.DataFrame(proxies).to_csv(run/'local_patient_BMD_proxies.csv',index=False)
    json_write(outdir/'scope.json',{'n_patients':len(complete),'split':'outer fold complete patients','checkpoint_sha256':sha256(run/'checkpoints/best.pt'),
                                  'full_mask_replay_tolerance':2e-6,'patient_is_sampling_unit':True,'holdout_evaluated':False,
                                  'local_outputs_are_patient_BMD_proxies_not_local_true_BMD':True})


def raw_features(frame,stats,scalers,mask_only=False):
    lookup={(r.patient_id,int(r.level)):(r.mean,r.std) for r in stats.itertuples(index=False,name='Stats')}
    rows=[]
    for row in frame.itertuples(index=False):
        means=[]; valid=[]
        for level in range(6,13):
            value=lookup.get((row.patient_id,level)); valid.append(float(value is not None))
            means.extend(((np.array(value)-scalers['raw_statistics_mean'])/scalers['raw_statistics_std']).tolist() if value is not None else [0.,0.])
        rows.append(valid if mask_only else means+valid)
    return np.asarray(rows,dtype=float)


def cheap_baselines(destination,frames,stats,scalers,config,fold):
    destination.mkdir(exist_ok=False); results=[]
    for name,mask_only in [('raw_statistics_ridge',False),('coverage_ridge',True),('training_mean',None)]:
        if name=='training_mean':prediction=np.full(len(frames['outer']),scalers['target_mean']); saved={'training_mean':scalers['target_mean']}
        else:
            x={role:raw_features(frame,stats,scalers,mask_only) for role,frame in frames.items()}
            scale=StandardScaler().fit(x['train']); candidates=[]; best=None
            for alpha in (.1,1.,10.,100.):
                estimator=Ridge(alpha=alpha).fit(scale.transform(x['train']),frames['train'].target)
                v=estimator.predict(scale.transform(x['inner_val']))
                mae=float(np.abs(v-frames['inner_val'].target.to_numpy()).mean())
                candidates.append({'alpha':alpha,'inner_mae':mae})
                if best is None or mae<best[0]:best=(mae,alpha,estimator)
            _,alpha,estimator=best
            prediction=estimator.predict(scale.transform(x['outer']))
            saved={'alpha':alpha,'all_inner_candidates':candidates,'feature_mean':scale.mean_.tolist(),'feature_scale':scale.scale_.tolist(),
                   'coef':estimator.coef_.tolist(),'intercept':float(estimator.intercept_),'fit_ids':scalers['training_ids']}
        frame=pd.DataFrame({'patient_id':frames['outer'].patient_id,'y_true':frames['outer'].target,'y_pred':prediction,
                            'n_levels':frames['outer'].n_levels,'fold':fold,'seed':42,'method':name})
        frame.to_csv(destination/f'{name}_outer_predictions.csv',index=False)
        json_write(destination/f'{name}_model.json',saved)
        results.append({'method':name,**metrics(frame.y_true,frame.y_pred)})
    pd.DataFrame(results).to_csv(destination/'outer_baselines.csv',index=False)
