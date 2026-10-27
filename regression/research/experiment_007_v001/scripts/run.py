"""Finite, append-only experiment queue. No resume or silent recovery."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import argparse
import datetime
import json
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from common import RadiomicTable, dump, integrity, read_csv, sha, source_hashes
from models import fit, neural_views


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args(); root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    out = Path(config['study']['output']); out.mkdir(parents=True, exist_ok=False)
    started = datetime.datetime.now().astimezone().isoformat()
    registered = source_hashes(root)
    try:
        old_config = yaml.safe_load(Path(config['study']['old_config']).read_text())
        prior_audit = json.loads((Path(config['study']['previous'])/'independent_analysis/final_audit.json').read_text())
        assert prior_audit['status'] == 'passed' and prior_audit['n_saved_regression_models_replayed'] == 60
        old = Path(old_config['study']['previous_group'])
        manifest = old/'development_manifest.csv'; partitions = old/'partitions.csv'
        frame, parts = read_csv(manifest), read_csv(partitions)
        assert len(frame) == 330 and frame.patient_id.is_unique
        assert parts[parts.role.eq('outer')].patient_id.nunique() == 330
        truth = frame.set_index('patient_id').target
        table = RadiomicTable(config['study']['feature_table'])
        assert set(table.values) == set(frame.patient_id)
        stats = read_csv(old_config['study']['original_group']+'/patch_statistics.csv')
        if not len(stats) == 2103:
            raise ValueError('Registered statistics do not contain 2103 patches')
        assert set(stats.patient_id) == set(frame.patient_id)
        source_old = Path(old_config['study']['original_source']).parent
        old_hashes = source_hashes(source_old)
        config006_hashes = source_hashes(Path(config['study']['old_modelling_source']).parent)
        shutil.copytree(root, out/'source_snapshot', ignore=shutil.ignore_patterns('__pycache__'))
        input_hashes = {str(p): sha(p) for p in (manifest, partitions, Path(config['study']['feature_table']))}
        dump(out/'registration.json', dict(started=started, source_sha256=registered,
             original_scientific_source_sha256=old_hashes, previous_modelling_source_sha256=config006_hashes,
             input_sha256=input_hashes, planned_models=80, new_encoder_training=False,
             allow_holdout_images=False, protocol_sha256=sha(root/'docs/protocol.md')))
        dump(out/'input_integrity_before.json', integrity(stats))
        indexes = {}
        for fold in config['study']['folds']:
            rows = []
            p = parts[parts.fold.eq(fold)]
            assert p.patient_id.is_unique and p.role.value_counts().to_dict() == {'train': 211, 'outer': 66, 'inner_val': 53}
            for role in ('train', 'inner_val', 'outer'):
                ids = sorted(p[p.role.eq(role)].patient_id)
                index = table.index(ids, config['models']['subset_seed'])
                if role == 'outer':
                    index = index[index.view.eq('natural')].copy()
                index['role'] = role; rows.append(index)
            source = Path(config['study']['previous'])/'frozen_features/seed42'/f'fold{fold}'
            mask = read_csv(source/'mask_index.csv')
            mask = mask[['patient_id', 'mask_bits', 'pattern', 'n_retained', 'repeat']].copy()
            mask['view'], mask['role'] = 'outer_mask', 'outer_mask'
            assert len(mask) == frame[frame.patient_id.isin(p[p.role.eq('outer')].patient_id) & frame.n_levels.eq(7)].shape[0]*25
            rows.append(mask)
            index = pd.concat(rows, ignore_index=True)
            index.to_csv(out/f'view_index_fold{fold}.csv', index=False)
            indexes[fold] = index
        completed = []
        # Pure radiomics phase first gives a prompt, interpretable mechanism result.
        for family in config['models']['radiomics_families']:
            for fold in config['study']['folds']:
                index = indexes[fold]
                x, columns = table.transform(index, family)
                y = truth.loc[index.patient_id].to_numpy()
                for policy in config['models']['training_policies']:
                    completed.append(fit(config, out, index, x, columns, y, family, policy, fold, 0))
                    dump(out/'status.json', dict(status='running', stage='radiomics', completed_models=len(completed), planned_models=80))
        from analyze import interim
        interim(out, config)
        assert source_hashes(root) == registered
        from cache import create
        for seed in config['study']['seeds']:
            for fold in config['study']['folds']:
                subset = indexes[fold][indexes[fold].role.isin(['train', 'inner_val'])]
                create(config, out/'caches'/f'seed{seed}'/f'fold{fold}', fold, seed, subset)
                dump(out/'status.json', dict(status='running', stage='frozen_subset_cache', completed_models=len(completed),
                     seed=seed, fold=fold, planned_models=80))
                index = indexes[fold]; y = truth.loc[index.patient_id].to_numpy()
                deep, dcols = neural_views(config, out, index, seed, fold)
                radio, rcols = table.transform(index, 'set')
                for family in config['models']['neural_families']:
                    x, columns = (deep, dcols) if family == 'deep' else (np.c_[radio, deep], rcols+dcols)
                    for policy in config['models']['training_policies']:
                        completed.append(fit(config, out, index, x, columns, y, family, policy, fold, seed))
                        dump(out/'status.json', dict(status='running', stage='neural_transfer', completed_models=len(completed), planned_models=80))
        assert len(completed) == config['models']['planned_final_models'] == 80
        from analyze import complete
        complete(config, out, table, indexes, truth)
        dump(out/'input_integrity_after.json', integrity(stats))
        assert source_hashes(root) == registered, 'New frozen source changed'
        assert source_hashes(source_old) == old_hashes, 'Original source changed'
        assert source_hashes(Path(config['study']['old_modelling_source']).parent) == config006_hashes
        assert all(sha(path) == digest for path, digest in input_hashes.items())
        dump(out/'status.json', dict(status='completed', completed_models=80, planned_models=80,
             new_cnn_training=False, holdout_images_read=False, all_models_and_csvs_replayed_exact=True,
             final_2103_image_integrity=True, frozen_sources_unchanged=True,
             finished=datetime.datetime.now().astimezone().isoformat()))
        package(out)
    except BaseException as exc:
        dump(out/'failure.json', dict(error=repr(exc), traceback=traceback.format_exc(), started=started))
        dump(out/'status.json', dict(status='failed', error=repr(exc), continuation_allowed=False))
        raise


def package(out):
    import zipfile
    entries = []
    for p in sorted(out.rglob('*')):
        if p.is_file() and p.name not in ('final_artifacts.zip', 'artifact_manifest.json', 'delivery.json'):
            entries.append(dict(path=p.relative_to(out).as_posix(), size=p.stat().st_size, sha256=sha(p)))
    dump(out/'artifact_manifest.json', dict(files=entries, count=len(entries)))
    with zipfile.ZipFile(out/'final_artifacts.zip', 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for r in entries:
            z.write(out/r['path'], r['path'])
        z.write(out/'artifact_manifest.json', 'artifact_manifest.json')
    dump(out/'delivery.json', dict(archive='final_artifacts.zip', sha256=sha(out/'final_artifacts.zip'),
         bytes=(out/'final_artifacts.zip').stat().st_size, manifest_count=len(entries)))


if __name__ == '__main__':
    main()
