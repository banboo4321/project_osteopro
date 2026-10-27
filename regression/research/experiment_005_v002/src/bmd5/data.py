"""Disjoint patient-level outer and inner splits, with train-only fitted scalers."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from .reference.common import sha256
from .reference.data import PatientSetDataset, collate_patients


def read_inputs(config):
    study = config['study']
    root = Path(study['preparation'])
    for name, key in [('manifest.csv','manifest_sha256'),('splits.csv','splits_sha256')]:
        assert sha256(root/name) == study[key], name
    assert sha256(study['reference_statistics']) == study['statistics_sha256']
    frame = pd.read_csv(root/'manifest.csv',dtype={'patient_id':str},keep_default_na=False,float_precision='round_trip')
    old = pd.read_csv(root/'splits.csv',dtype={'patient_id':str},keep_default_na=False)
    merged = frame.merge(old,on='patient_id',validate='one_to_one')
    held = set(merged.loc[merged.split.eq('test'),'patient_id'])
    frame = merged.loc[merged.split.isin(['train','val'])].sort_values('patient_id').reset_index(drop=True)
    assert len(frame)==330 and len(held)==59 and not set(frame.patient_id)&held
    frame['n_levels'] = frame[[f'path_T{i}' for i in config['data']['levels']]].ne('').sum(axis=1)
    stats = pd.read_csv(study['reference_statistics'],dtype={'patient_id':str},float_precision='round_trip')
    assert len(stats)==2103 and set(stats.patient_id)==set(frame.patient_id)
    assert not set(stats.patient_id)&held
    assert frame.patient_id.is_unique and (frame.n_levels>=3).all()
    assert np.isfinite(frame.target.to_numpy(dtype=float)).all()
    return frame, stats, held


def make_partitions(frame, study):
    rows=[]
    strata=pd.qcut(frame.target,q=5,labels=False,duplicates='drop')
    outer=StratifiedKFold(study['outer_folds'],shuffle=True,random_state=study['split_seed'])
    for fold,(pool,out) in enumerate(outer.split(frame,strata)):
        labels=pd.qcut(frame.iloc[pool].target,q=5,labels=False,duplicates='drop')
        inner=StratifiedShuffleSplit(n_splits=1,test_size=study['inner_fraction'],random_state=study['split_seed']+100+fold)
        a,b=next(inner.split(pool,labels))
        for role,indices in [('train',pool[a]),('inner_val',pool[b]),('outer',out)]:
            rows.extend({'fold':fold,'patient_id':str(frame.iloc[i].patient_id),'role':role} for i in indices)
    result=pd.DataFrame(rows)
    for _,part in result.groupby('fold'):
        assert len(part)==len(frame) and part.patient_id.is_unique
        assert part.role.value_counts().to_dict()=={'train':211,'outer':66,'inner_val':53}
    assert result[result.role.eq('outer')].patient_id.is_unique
    return result


def fold_frames(frame, partition, fold):
    p=partition[partition.fold.eq(fold)]
    return {role:frame[frame.patient_id.isin(set(p[p.role.eq(role)].patient_id))].reset_index(drop=True).copy()
            for role in ('train','inner_val','outer')}


def fit_scalers(training, stats):
    ids=set(training.patient_id)
    x=stats[stats.patient_id.isin(ids)][['mean','std']].to_numpy(dtype=np.float64)
    y=training.target.to_numpy(dtype=np.float64)
    assert len(ids)==len(training) and len(y)>1 and y.std()>0
    return {'raw_statistics_mean':x.mean(0).tolist(),'raw_statistics_std':np.maximum(x.std(0),1e-6).tolist(),
            'target_mean':float(y.mean()),'target_std':float(y.std()),'n_train':len(ids),
            'fitted_on':'this fold inner-training patients only','training_ids':sorted(ids)}
