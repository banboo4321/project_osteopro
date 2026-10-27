"""Ridge controls with fixed patient weights and identical natural-only preprocessing."""
from __future__ import annotations
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from common import dump, metric, patient_weights, read_csv, sha


def neural_views(config, out, index, seed, fold):
    source = Path(config['study']['previous'])/'frozen_features'/f'seed{seed}'/f'fold{fold}'
    evidence = json.loads((source/'provenance.json').read_text())
    assert sha(source/'latent.npz') == evidence['latent_sha256']
    original_index = read_csv(source/'full_index.csv')
    masks = read_csv(source/'mask_index.csv')
    with np.load(source/'latent.npz') as z:
        full = {pid: value.astype(float) for pid, value in zip(original_index.patient_id, z['full'])}
        masked = {(r.patient_id, r.mask_bits): value.astype(float)
                  for r, value in zip(masks.itertuples(index=False), z['masked'])}
    new = out/'caches'/f'seed{seed}'/f'fold{fold}'
    audit = json.loads((new/'provenance.json').read_text())
    assert audit['checkpoint_sha256'] == evidence['checkpoint_sha256']
    assert sha(new/'latent.npz') == audit['latent_sha256'] and sha(new/'index.csv') == audit['index_sha256']
    with np.load(new/'latent.npz') as z:
        added = {(r.patient_id, r.mask_bits): value.astype(float)
                 for r, value in zip(read_csv(new/'index.csv').itertuples(index=False), z['subsets'])}
    values = []
    for r in index.itertuples(index=False):
        if r.view == 'natural':
            value = full[r.patient_id]
        elif r.role == 'outer_mask':
            value = masked[r.patient_id, r.mask_bits]
        else:
            value = added[r.patient_id, r.mask_bits]
        values.append(value)
    return np.stack(values), [f'deep_{i:03d}' for i in range(128)]


def balanced_validation(index, y, prediction, natural_weight=.5):
    error = pd.DataFrame(dict(patient_id=index.patient_id, view=index.view, error=np.abs(prediction-y)))
    natural = error[error.view.eq('natural')].set_index('patient_id').error
    subset = error[error.view.ne('natural')].groupby('patient_id').error.mean().reindex(natural.index)
    subset = subset.fillna(natural)
    assert len(natural) == 53
    return dict(score=float(natural_weight*natural.mean()+(1-natural_weight)*subset.mean()),
                natural_mae=float(natural.mean()), patient_mean_subset_mae=float(subset.mean()))


def fit(config, out, index, x, columns, target, family, policy, fold, seed):
    started = time.monotonic()
    directory = out/'models'/family/f'seed{seed}'/f'fold{fold}'/policy
    directory.mkdir(parents=True, exist_ok=False)
    natural = index.view.eq('natural').to_numpy()
    train = index.role.eq('train').to_numpy()
    val = index.role.eq('inner_val').to_numpy()
    assert index[train & natural].patient_id.nunique() == 211
    assert index[val & natural].patient_id.nunique() == 53
    assert index[index.role.eq('outer')].patient_id.nunique() == 66
    assert not set(index[train].patient_id) & set(index[~train].patient_id)
    used = train if policy == 'subset' else train & natural
    train_index = index[used].reset_index(drop=True)
    weights = patient_weights(train_index)
    assert abs(weights.sum()-211) < 1e-10
    pre = Pipeline([('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
                    ('variance', VarianceThreshold(0)), ('scaler', StandardScaler())])
    with threadpool_limits(limits=1):
        pre.fit(x[train & natural])
        tx, vx = pre.transform(x[used]), pre.transform(x[val])
        candidates = []; models = []
        for alpha in config['models']['ridge_alphas']:
            model = Ridge(alpha=alpha, solver=config['models']['solver'],
                          tol=config['models']['solver_tolerance'], max_iter=config['models']['max_iterations'])
            model.fit(tx, target[used], sample_weight=weights)
            score = balanced_validation(index[val].reset_index(drop=True), target[val], model.predict(vx),
                                        config['models']['selection_natural_weight'])
            iterations = np.asarray(model.n_iter_).reshape(-1)
            assert iterations.max() < config['models']['max_iterations']
            candidates.append(dict(alpha=alpha, iterations=int(iterations.max()), **score)); models.append(model)
        selected = min(range(len(candidates)), key=lambda i: (candidates[i]['score'], candidates[i]['alpha']))
        model = models[selected]
        bundle = dict(preprocessor=pre, regressor=model, feature_columns=columns, family=family,
                      policy=policy, fold=fold, seed=seed, selected_alpha=candidates[selected]['alpha'])
        joblib.dump(bundle, directory/'model.joblib', compress=3)
        prediction = model.predict(pre.transform(x))
        reloaded = joblib.load(directory/'model.joblib')
        replay = reloaded['regressor'].predict(reloaded['preprocessor'].transform(x))
    assert np.array_equal(prediction, replay)
    result = index.copy(); result['y_true'] = target; result['y_pred'] = prediction
    result['family'], result['policy'], result['fold'], result['seed'] = family, policy, fold, seed
    result.to_csv(directory/'predictions.csv', index=False)
    assert np.array_equal(read_csv(directory/'predictions.csv').y_pred.to_numpy(), prediction)
    pd.DataFrame(candidates).to_csv(directory/'validation_candidates.csv', index=False)
    natural_outer = result[result.role.eq('outer')]
    ids = {role: sorted(index.loc[index.role.eq(role), 'patient_id'].unique().tolist())
           for role in ('train', 'inner_val', 'outer')}
    dump(directory/'training_scope.json', dict(ids=ids, preprocessing_ids=ids['train'],
         actual_fit_ids=sorted(train_index.patient_id.unique()), training_patient_weight_sums={
             pid: float(weights[idx].sum()) for pid, idx in train_index.groupby('patient_id').indices.items()},
         n_training_views=len(train_index), feature_columns=columns,
         validation_used_for_fit=False, outer_used_for_selection=False))
    status = dict(status='completed', family=family, policy=policy, fold=fold, seed=seed,
                  model_sha256=sha(directory/'model.joblib'), prediction_sha256=sha(directory/'predictions.csv'),
                  selected_candidate=candidates[selected], all_candidates_converged=True,
                  saved_model_replay_exact=True, natural_outer=metric(natural_outer.y_true, natural_outer.y_pred),
                  seconds=time.monotonic()-started)
    dump(directory/'status.json', status)
    print(json.dumps({k: status[k] for k in ('family', 'policy', 'fold', 'seed', 'seconds')}), flush=True)
    return status
