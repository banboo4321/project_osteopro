"""Read only 211+53 images per fold; frozen neural subviews, no fitting."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from common import dump, read_csv, sha


@torch.inference_mode()
def create(config, target, fold, seed, view_index):
    sys.path.insert(0, config['study']['old_modelling_source'])
    from frozen_features import source_run
    old = yaml.safe_load(Path(config['study']['old_config']).read_text())
    sys.path.insert(0, old['study']['original_source'])
    from bmd5.data import read_inputs, fold_frames
    from bmd5.models import build_model
    from bmd5.engine import loader, device
    from bmd5.reference.common import seed_all
    torch.set_num_threads(4); seed_all(seed, True)
    source = Path(config['study']['previous'])/'frozen_features'/f'seed{seed}'/f'fold{fold}'
    evidence = json.loads((source/'provenance.json').read_text())
    assert evidence['status'] == 'completed' and evidence['mask_replay_exact']
    assert sha(source/'latent.npz') == evidence['latent_sha256']
    run = source_run(old, fold, seed)
    checkpoint = run/'checkpoints/best.pt'
    digest = sha(checkpoint)
    assert digest == evidence['checkpoint_sha256']
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert state['seed'] == seed and state['fold'] == fold and state['method'] == 'transformer_aux'
    original_config, scalers = state['config'], state['scalers']
    frame, stats, held = read_inputs(original_config)
    parts = read_csv(Path(old['study']['previous_group'])/'partitions.csv')
    frames = fold_frames(frame, parts, fold)
    permitted = set(frames['train'].patient_id) | set(frames['inner_val'].patient_id)
    assert len(permitted) == 264 and not permitted & (set(frames['outer'].patient_id) | held)
    assert set(view_index.patient_id) == permitted
    assert set(frames['train'].patient_id) == set(state['provenance']['inner_training_ids'])
    assert set(frames['inner_val'].patient_id) == set(state['provenance']['inner_validation_ids'])
    previous_index = read_csv(source/'full_index.csv').set_index('patient_id')
    model = build_model(original_config, scalers, 'transformer_aux')
    model.load_state_dict(state['model'], strict=True); model = model.cuda().eval()
    captured = []
    hook = model.head.register_forward_pre_hook(lambda mod, args: captured.append(args[0].detach().float().cpu().numpy()))
    target.mkdir(parents=True, exist_ok=False)
    index, latents, comparisons = [], [], []
    try:
        for role in ('train', 'inner_val'):
            dl = loader(frames[role], original_config, stats, False, torch.Generator().manual_seed(99), batch_size=1)
            for batch in dl:
                pid = batch['patient_id'][0]
                assert pid in permitted and pid not in held
                batch = device(batch)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    tokens, valid = model.encode(batch['images'], batch['statistics'], batch['levels'], batch['patient_indices'], 1)
                    full = model.fuse(tokens, valid)
                captured.pop()
                # Match 006 natural CSV inverse scaling in NumPy float32 exactly.
                full_y = float((full.float().cpu().numpy()*scalers['target_std']+scalers['target_mean'])[0])
                prior_y = float(previous_index.loc[pid, 'y_pred'])
                comparisons.append(dict(patient_id=pid, role=role, batch1_prediction=full_y,
                                        prior_prediction=prior_y, abs_difference=abs(full_y-prior_y)))
                # Only masked tokens are new; natural features retain the 006 contract.
                for r in view_index[view_index.patient_id.eq(pid) & view_index.view.ne('natural')].itertuples(index=False):
                    selected = torch.tensor([[b == '1' for b in r.mask_bits]], device='cuda')
                    assert not (selected & ~valid).any()
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        model.fuse(tokens, selected)
                    latent = captured.pop()
                    assert not captured and latent.shape == (1, 128)
                    index.append(dict(patient_id=pid, mask_bits=r.mask_bits, role=role))
                    latents.append(latent[0])
        differences = pd.DataFrame(comparisons)
        assert differences[differences.role.eq('train')].abs_difference.max() == 0., 'Batch1 source replay mismatch'
        assert differences.abs_difference.max() < .01, 'Unexpected source numerical mismatch'
        values = np.stack(latents)
        assert np.isfinite(values).all()
        pd.DataFrame(index).to_csv(target/'index.csv', index=False)
        np.savez_compressed(target/'latent.npz', subsets=values)
        differences.to_csv(target/'natural_numerical_contract.csv', index=False)
        assert sha(checkpoint) == digest
        dump(target/'provenance.json', dict(status='completed', fold=fold, seed=seed,
             checkpoint_sha256=digest, source_run=str(run), old_cache_sha256=evidence['latent_sha256'],
             latent_sha256=sha(target/'latent.npz'), index_sha256=sha(target/'index.csv'),
             allowed_image_patient_ids=sorted(permitted), images_from_outer_or_holdout=False,
             train_batch1_replay_exact=True, inner_natural_batch1_vs_prior_batch2_max_difference=float(
                 differences[differences.role.eq('inner_val')].abs_difference.max()),
             natural_features_reused_without_changes=True, encoder_updated=False, subset_views=len(index)))
    finally:
        hook.remove(); del model; torch.cuda.empty_cache()
