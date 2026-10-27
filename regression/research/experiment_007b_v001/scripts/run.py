"""Matched frozen-feature residual adaptation; no image I/O or encoder training."""
from __future__ import annotations
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import argparse
import copy
import hashlib
import json
import shutil
import sys
import time
import traceback
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
import yaml


class Adapter(nn.Module):
    def __init__(self, dimension, hidden, projection):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(dimension, hidden), nn.GELU())
        self.regressor = nn.Linear(hidden, 1)
        self.projection = nn.Linear(hidden, projection)
        nn.init.zeros_(self.regressor.weight); nn.init.zeros_(self.regressor.bias)

    def forward(self, x):
        h = self.shared(x)
        return self.regressor(h).squeeze(-1), F.normalize(self.projection(h), dim=1)


def tensor_hash(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        h.update(key.encode()); h.update(value.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def adacon(z, labels, ecdf, scale):
    # AdaCon equation (6), computed stably with logsumexp. Self-pairs excluded.
    cosine = z @ z.T
    diagonal = torch.eye(len(z), dtype=torch.bool)
    positive = labels[:, None].eq(labels[None, :]) & ~diagonal
    assert positive.any(1).all()
    margin = 2*abs(ecdf[:, None]-ecdf[None, :])
    logits = (scale*(cosine+margin)).masked_fill(diagonal, -torch.inf)
    log_denominator = torch.logsumexp(logits, dim=1)
    log_numerator = scale*cosine
    return (log_denominator-(log_numerator*positive).sum(1)/positive.sum(1)).mean()


@torch.inference_mode()
def predict(net, features, base, sd):
    net.eval(); corrections = []
    for start in range(0, len(features), 256):
        delta, _ = net(features[start:start+256])
        corrections.append(delta.numpy().astype(float))
    return base+np.concatenate(corrections)*sd


def train(config, target, index, features, base, y, seed, fold, method, plan, source_record):
    from common import dump, metric, read_csv, sha
    from models import balanced_validation
    directory = target/f'seed{seed}'/f'fold{fold}'/method
    directory.mkdir(parents=True, exist_ok=False)
    t = config['training']; started = time.monotonic()
    torch.manual_seed(seed+fold*100+7)
    net = Adapter(features.shape[1], t['hidden'], t['projection'])
    initial_hash = tensor_hash(net.state_dict())
    optimizer = torch.optim.AdamW(net.parameters(), lr=t['learning_rate'], weight_decay=t['weight_decay'])
    natural = index.view.eq('natural').to_numpy(); training = index.role.eq('train').to_numpy()
    val = index.role.eq('inner_val').to_numpy(); train_nat = training & natural
    mean, sd = float(y[train_nat].mean()), float(y[train_nat].std())
    sorted_y = np.sort(y[train_nat])
    ecdf = np.full(len(y), np.nan)
    ecdf[training] = np.searchsorted(sorted_y, y[training], side='right')/len(sorted_y)
    training_targets = np.full(len(y), np.nan)
    training_targets[training] = (y[training]-mean)/sd
    yy = torch.tensor(training_targets, dtype=torch.float32)
    raw_labels = torch.tensor(y, dtype=torch.float64)
    bb = torch.tensor((base-mean)/sd, dtype=torch.float32)
    ranks = torch.tensor(ecdf, dtype=torch.float32)
    tensor = torch.tensor(features, dtype=torch.float32)
    assert plan.shape == (t['epochs'], 211, 2)
    assert training[plan.ravel()].all()
    val_index = index[val].reset_index(drop=True)
    val_tensor = tensor[val]; val_base = base[val]
    prediction = predict(net, val_tensor, val_base, sd)
    assert np.array_equal(prediction, val_base), 'Epoch zero must equal frozen base exactly'
    best_score = balanced_validation(val_index, y[val], prediction)['score']
    best_epoch = 0; best_state = copy.deepcopy(net.state_dict()); best_prediction = prediction.copy()
    logs = [dict(epoch=0, loss=None, regression_loss=None, consistency_loss=None, adacon_loss=None,
                 **balanced_validation(val_index, y[val], prediction))]
    for epoch in range(t['epochs']):
        net.train(); totals = np.zeros(4)
        for start in range(0, 211, t['actual_patient_batch']):
            pair = plan[epoch, start:start+t['actual_patient_batch']]
            chosen = pair.ravel(); batch_count = len(pair)
            assert training[chosen].all()
            optimizer.zero_grad(set_to_none=True)
            correction, z = net(tensor[chosen]); standardized_prediction = bb[chosen]+correction
            errors = F.huber_loss(standardized_prediction, yy[chosen], delta=t['huber_delta_standardized'], reduction='none')
            regression = errors.reshape(batch_count, 2).mean(1).sum()/t['actual_patient_batch']
            consistency = ((standardized_prediction.reshape(batch_count, 2)[:, 0]-
                            standardized_prediction.reshape(batch_count, 2)[:, 1])**2).sum()/t['actual_patient_batch']
            contrast = adacon(z, raw_labels[chosen], ranks[chosen], t['adacon_scale'])*(batch_count/t['actual_patient_batch'])
            loss = regression
            if method == 'consistency': loss = loss+t['consistency_weight']*consistency
            if method == 'adacon': loss = loss+t['adacon_weight']*contrast
            assert torch.isfinite(loss)
            loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); optimizer.step()
            totals += np.array([float(v.detach()) for v in (loss, regression, consistency, contrast)])
        prediction = predict(net, val_tensor, val_base, sd)
        scores = balanced_validation(val_index, y[val], prediction)
        logs.append(dict(epoch=epoch+1, loss=totals[0], regression_loss=totals[1], consistency_loss=totals[2], adacon_loss=totals[3], **scores))
        if scores['score'] < best_score:
            best_score, best_epoch = scores['score'], epoch+1
            best_state = copy.deepcopy(net.state_dict()); best_prediction = prediction.copy()
    torch.save(dict(model=net.state_dict(), epoch=t['epochs'], source=source_record), directory/'last.pt')
    torch.save(dict(model=best_state, epoch=best_epoch, source=source_record, target_mean=mean, target_std=sd,
                    dimension=features.shape[1], config=config), directory/'best.pt')
    pd.DataFrame(logs).to_csv(directory/'epochs.csv', index=False)
    net.load_state_dict(best_state)
    assert np.array_equal(predict(net, val_tensor, val_base, sd), best_prediction)
    actual = np.empty(len(index), dtype=float)
    for role in index.role.unique():
        selected = index.role.eq(role).to_numpy()
        actual[selected] = predict(net, tensor[selected], base[selected], sd)
    state = torch.load(directory/'best.pt', map_location='cpu', weights_only=False)
    reloaded = Adapter(features.shape[1], t['hidden'], t['projection']); reloaded.load_state_dict(state['model'])
    replay = np.empty(len(index), dtype=float)
    for role in index.role.unique():
        selected = index.role.eq(role).to_numpy()
        replay[selected] = predict(reloaded, tensor[selected], base[selected], sd)
    assert np.array_equal(actual, replay)
    result = index.copy(); result['y_true'], result['y_pred'] = y, actual
    result['method'], result['seed'], result['fold'] = 'adapter_'+method, seed, fold
    result.to_csv(directory/'predictions.csv', index=False)
    assert np.array_equal(read_csv(directory/'predictions.csv').y_pred.to_numpy(), actual)
    ids = {role: sorted(index[index.role.eq(role)].patient_id.unique()) for role in ('train', 'inner_val', 'outer')}
    assert {k: len(v) for k,v in ids.items()} == {'train': 211, 'inner_val': 53, 'outer': 66}
    outer = index.role.eq('outer').to_numpy()
    status = dict(status='completed', method=method, seed=seed, fold=fold, epochs=100, best_epoch=best_epoch,
                  initialization_tensor_sha256=initial_hash, sampling_plan_sha256=hashlib.sha256(plan.tobytes()).hexdigest(),
                  best_weight_sha256=sha(directory/'best.pt'), last_weight_sha256=sha(directory/'last.pt'),
                  best_validation_score=float(best_score), best_validation_replay_exact=True, prediction_replay_exact=True,
                  actual_patient_batch=64, views_per_patient=2, cnn_updated=False, holdout_images_read=False,
                  target_scaling_ids=ids['train'], ecdf_fitted_ids=ids['train'], role_ids=ids,
                  natural_outer=metric(y[outer], actual[outer]), source=source_record, seconds=time.monotonic()-started)
    dump(directory/'status.json', status)
    print(json.dumps({k: status[k] for k in ('method','seed','fold','best_epoch','seconds')}), flush=True)
    return status


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--config', type=Path, required=True)
    a = parser.parse_args(); config = yaml.safe_load(a.config.read_text())
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(Path(config['study']['source007'])/'scripts'))
    from common import RadiomicTable, dump, read_csv, sha, source_hashes
    from models import neural_views
    source = Path(config['study']['group007']); config007 = yaml.safe_load((Path(config['study']['source007'])/'configs/study.yaml').read_text())
    evidence = json.loads((source/'status.json').read_text())
    assert evidence['status'] == 'completed' and evidence['final_2103_image_integrity']
    out = Path(config['study']['output']); out.mkdir(parents=True, exist_ok=False)
    inventory = source_hashes(root); previous_inventory = source_hashes(Path(config['study']['source007']))
    shutil.copytree(root, out/'source_snapshot', ignore=shutil.ignore_patterns('__pycache__'))
    dump(out/'registration.json', dict(source_sha256=inventory, previous_source_sha256=previous_inventory,
         parent_status_sha256=sha(source/'status.json'), planned_runs=45, no_image_io=True,
         protocol_sha256=sha(root/'docs/protocol.md')))
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    old_config = yaml.safe_load(Path(config007['study']['old_config']).read_text())
    truth = read_csv(Path(old_config['study']['previous_group'])/'development_manifest.csv').set_index('patient_id').target
    table = RadiomicTable(config007['study']['feature_table'])
    done, matches, source_records = [], [], []
    try:
        for seed in config['study']['seeds']:
            for fold in config['study']['folds']:
                index = read_csv(source/f'view_index_fold{fold}.csv')
                radio, rc = table.transform(index, 'set')
                deep, dc = neural_views(config007, source, index, seed, fold)
                x = np.c_[radio, deep]
                base_dir = source/'models/fusion_set'/f'seed{seed}'/f'fold{fold}'/'subset'
                bundle = joblib.load(base_dir/'model.joblib')
                base_status = json.loads((base_dir/'status.json').read_text())
                assert sha(base_dir/'model.joblib') == base_status['model_sha256']
                assert bundle['feature_columns'] == rc+dc
                transformed = bundle['preprocessor'].transform(x)
                base = bundle['regressor'].predict(transformed)
                assert np.array_equal(base, read_csv(base_dir/'predictions.csv').y_pred.to_numpy())
                transformed = np.clip(transformed, -config['training']['mlp_input_clip'], config['training']['mlp_input_clip'])
                y = truth.loc[index.patient_id].to_numpy()
                ids = sorted(index[index.role.eq('train')].patient_id.unique())
                natural, subsets = {}, {}
                for pid in ids:
                    group = index[index.patient_id.eq(pid) & index.role.eq('train')]
                    natural[pid] = group[group.view.eq('natural')].index[0]
                    subsets[pid] = group[group.view.ne('natural')].index.to_list() or [natural[pid]]
                rng = np.random.default_rng(seed+fold*100+20261019)
                plan = np.array([[[natural[ids[i]], int(rng.choice(subsets[ids[i]]))] for i in rng.permutation(211)]
                                 for epoch in range(config['training']['epochs'])], dtype=np.int64)
                np.save(out/f'sampling_seed{seed}_fold{fold}.npy', plan)
                record = dict(base_path=str(base_dir), base_sha256=sha(base_dir/'model.joblib'),
                              source_neural_provenance_sha256=sha(source/'caches'/f'seed{seed}'/f'fold{fold}'/'provenance.json'),
                              previous_view_index_sha256=sha(source/f'view_index_fold{fold}.csv'))
                source_records.append(record)
                for method in config['study']['methods']:
                    done.append(train(config, out/'runs', index, transformed, base, y, seed, fold, method, plan, record))
                    dump(out/'status.json', dict(status='running', completed=len(done), planned=45))
                own = done[-3:]
                assert len({r['initialization_tensor_sha256'] for r in own}) == 1
                assert len({r['sampling_plan_sha256'] for r in own}) == 1
                matches.append(dict(seed=seed, fold=fold, initialization_exact=True, sample_plan_exact=True))
        assert len(done) == 45
        from report import report
        report(config, out, source, truth, done)
        assert source_hashes(root) == inventory and source_hashes(Path(config['study']['source007'])) == previous_inventory
        assert all(sha(Path(r['base_path'])/'model.joblib') == r['base_sha256'] for r in source_records)
        dump(out/'matched_initialization_audit.json', dict(status='passed', matches=matches, n=15))
        dump(out/'status.json', dict(status='completed', completed=45, planned=45, all_replayed_exact=True,
             sources_unchanged=True, no_image_io=True, no_cnn_training=True))
    except BaseException as exc:
        dump(out/'failure.json', dict(error=repr(exc), traceback=traceback.format_exc()))
        dump(out/'status.json', dict(status='failed', error=repr(exc), resume_allowed=False))
        raise
    # Reuse only the frozen parent's generic archive helper, avoiding own-name module ambiguity.
    import importlib.util
    spec = importlib.util.spec_from_file_location('bmd007_archive_only', Path(config['study']['source007'])/'scripts/run.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); mod.package(out)


if __name__ == '__main__':
    main()
