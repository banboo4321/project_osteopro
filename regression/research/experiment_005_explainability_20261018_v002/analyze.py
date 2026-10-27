"""CPU-only qualitative 3D regression saliency on predefined inner-training cases."""
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent


def sha(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def correlation(a, b):
    a, b = a.ravel(), b.ravel()
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def architecture_sanity():
    a = torch.sin(torch.arange(216, dtype=torch.float32)).reshape(1, 8, 3, 3, 3).requires_grad_()
    weights = torch.linspace(-1., 1., 8).reshape(1, 8)
    score = (a.mean((2, 3, 4))*weights).sum()
    gradient, = torch.autograd.grad(score, a)
    ram = (a*gradient.mean((2, 3, 4), keepdim=True)).sum(1).abs()
    ramp = (a*gradient).sum(1).abs()
    gap_difference = float((ram-ramp).abs().max().detach())
    assert gap_difference < 1e-6
    b = a.detach().clone().requires_grad_()
    nonlinear = (F.group_norm(b, 4).relu().mean((2, 3, 4))*weights).sum()
    grad, = torch.autograd.grad(nonlinear, b)
    ram2 = (b*grad.mean((2, 3, 4), keepdim=True)).sum(1).abs()
    ramp2 = (b*grad).sum(1).abs()
    pre_norm_difference = float((ram2-ramp2).abs().max().detach())
    assert pre_norm_difference > 1e-8 and float(grad.std((2, 3, 4)).mean()) > 1e-8
    return {'synthetic_structure_check_only': True, 'GAP_formula_max_difference': gap_difference,
            'pre_normalization_formula_max_difference': pre_norm_difference,
            'not_a_clinical_or_performance_validation': True}


def explain(model, batch, method, scalers, forward):
    captured = {}
    target = model.encoder.blocks[-3].main[3]
    assert isinstance(target, torch.nn.Conv3d)
    def hook(module, args, output):
        captured['activation'] = output
        output.retain_grad()
    handle = target.register_forward_hook(hook)
    model.zero_grad(set_to_none=True)
    output, tokens, valid = forward(model, batch, method)
    raw = output*scalers['target_std']+scalers['target_mean']
    raw.sum().backward()
    activation = captured['activation'].detach()
    gradient = captured['activation'].grad.detach()
    handle.remove()
    assert torch.isfinite(activation).all() and torch.isfinite(gradient).all()
    ram = (activation*gradient.mean(dim=(2, 3, 4), keepdim=True)).sum(1).abs()
    ramp = (activation*gradient).sum(1).abs()
    return float(raw.detach().item()), tokens.detach(), valid.detach(), ram.cpu().numpy().copy(), ramp.cpu().numpy().copy()


def figure_case(images, maps, levels, title, path):
    expanded = F.interpolate(torch.from_numpy(maps).unsqueeze(1), size=tuple(images.shape[2:]),
                             mode='trilinear', align_corners=False).squeeze(1).numpy()
    scale = max(float(np.quantile(expanded, .99)), 1e-12)
    fig, axes = plt.subplots(len(levels), 3, figsize=(9, 2.2*len(levels)), squeeze=False)
    for row, level in enumerate(levels):
        volume = images[row, 0].numpy()
        low, high = np.quantile(volume, [.01, .99])
        for axis in range(3):
            index = volume.shape[axis]//2
            axes[row, axis].imshow(np.take(volume, index, axis=axis), cmap='gray', vmin=low, vmax=high)
            axes[row, axis].imshow(np.take(expanded[row], index, axis=axis)/scale, cmap='magma',
                                   vmin=0, vmax=1, alpha=.4)
            axes[row, axis].set_title(f'T{level}; array-axis {axis} central plane', fontsize=8)
            axes[row, axis].axis('off')
    fig.suptitle(title+'\nRelative magnitude; shared scale within this case/model; CPU FP32', fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(path.with_suffix('.png'), dpi=160, bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)


def main():
    cfg = yaml.safe_load((ROOT/'config.yaml').read_text())
    sys.path.insert(0, str(Path(cfg['scientific_source'])/'src'))
    from bmd5.data import read_inputs, fold_frames, PatientSetDataset, collate_patients
    from bmd5.models import build_model, forward_batch
    torch.set_num_threads(cfg['cpu_threads'])
    group, out = Path(cfg['primary_group']), Path(cfg['output'])
    out.mkdir(parents=True, exist_ok=False)
    (out/'architecture_sanity.json').write_text(json.dumps(architecture_sanity(), indent=2), encoding='utf-8')
    config = yaml.safe_load((group/'config.yaml').read_text())
    frame, stats, held = read_inputs(config)
    parts = pd.read_csv(group/'partitions.csv', dtype={'patient_id': str})
    training = fold_frames(frame, parts, cfg['fold'])['train']
    complete = training[training.n_levels.eq(7)].sort_values(['target', 'patient_id']).reset_index(drop=True)
    indices = [int(round(q*(len(complete)-1))) for q in cfg['training_complete_patient_quantiles']]
    cases = complete.iloc[indices].copy()
    assert len(cases) == 4 and cases.patient_id.is_unique and not set(cases.patient_id)&set(held)
    assert set(cases.patient_id) <= set(training.patient_id)
    cases[['patient_id', 'target', 'n_levels']].to_csv(out/'case_manifest.csv', index=False)
    paths = {method: group/f"folds/fold{cfg['fold']}/seed{cfg['seed']}/runs/{method}" for method in cfg['methods']}
    hashes = {method: sha(run/'checkpoints/best.pt') for method, run in paths.items()}
    registration = {'source_inventory': {p.name: sha(p) for p in ROOT.iterdir() if p.is_file()},
                    'settings': cfg, 'checkpoint_sha256': hashes, 'selected_patient_ids': cases.patient_id.tolist(),
                    'independent_qualitative_cases': 4, 'inner_training_only': True,
                    'feature_layer': 'encoder.blocks[-3].main[3], before final GroupNorm',
                    'v001_limitation': 'GAP-input gradients are spatially constant, so RAM and RAMP coincide',
                    'outer_or_holdout_images_read': False, 'new_training': False}
    (out/'analysis_registration.json').write_text(json.dumps(registration, indent=2), encoding='utf-8')
    for name in registration['source_inventory']:
        (out/name).write_bytes((ROOT/name).read_bytes())
    dataset = PatientSetDataset(cases, config, stats, False)
    batches = [collate_patients([dataset[i]]) for i in range(len(cases))]
    records, deletion, sanity = [], [], []
    for method, run in paths.items():
        state = torch.load(run/'checkpoints/best.pt', map_location='cpu', weights_only=False)
        scalers = state['scalers']
        model = build_model(config, scalers, method).eval()
        model.load_state_dict(state['model'])
        randomized = copy.deepcopy(model).eval()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg['random_head_seed'])
            for module in randomized.head.modules():
                if isinstance(module, torch.nn.Linear):
                    module.reset_parameters()
        archived = pd.read_csv(run/'training_predictions.csv', dtype={'patient_id': str}).set_index('patient_id')
        for i, batch in enumerate(batches):
            case_id = f'case{i+1}'
            pred, tokens, valid, ram, ramp = explain(model, batch, method, scalers, forward_batch)
            random_pred, _, _, random_ram, random_ramp = explain(randomized, batch, method, scalers, forward_batch)
            pid, levels = batch['patient_id'][0], batch['levels'].tolist()
            truth = float(cases[cases.patient_id.eq(pid)].target.iloc[0])
            records.append({'case': case_id, 'patient_id': pid, 'method': method, 'target': truth,
                            'cpu_FP32_prediction': pred, 'registered_GPU_BF16_training_prediction': float(archived.loc[pid].y_pred),
                            'randomized_head_prediction': random_pred, 'training_only': True})
            np.savez_compressed(out/f'{case_id}_{method}_coarse_maps.npz', grad_ram=ram, grad_ramp=ramp,
                                random_head_grad_ram=random_ram, random_head_grad_ramp=random_ramp,
                                levels=np.array(levels))
            for j, level in enumerate(levels):
                sanity.append({'case': case_id, 'method': method, 'level': level,
                               'grad_ram_head_randomization_correlation': correlation(ram[j], random_ram[j]),
                               'grad_ramp_head_randomization_correlation': correlation(ramp[j], random_ramp[j]),
                               'ram_ramp_max_abs_difference': float(np.max(np.abs(ram[j]-ramp[j])))})
                selected = valid.clone()
                selected[0, level-6] = False
                with torch.no_grad():
                    changed = float((model.fuse(tokens, selected)*scalers['target_std']+scalers['target_mean']).item())
                deletion.append({'case': case_id, 'method': method, 'removed_level': level,
                                 'full_prediction': pred, 'prediction_without_level': changed,
                                 'prediction_change': changed-pred, 'absolute_prediction_change': abs(changed-pred),
                                 'absolute_error_change': abs(changed-truth)-abs(pred-truth)})
            figure_case(batch['images'], ram, levels, f'{case_id}; {method}; 3D Grad-RAM adaptation',
                        out/f'{case_id}_{method}_grad_ram')
            figure_case(batch['images'], ramp, levels, f'{case_id}; {method}; gradient-times-activation magnitude',
                        out/f'{case_id}_{method}_grad_ramp')
            print(f'EXPLANATION_COMPLETED {case_id} {method}', flush=True)
        del model, randomized, state
    pd.DataFrame(records).to_csv(out/'case_predictions.csv', index=False)
    pd.DataFrame(deletion).to_csv(out/'single_level_deletion_sensitivity.csv', index=False)
    pd.DataFrame(sanity).to_csv(out/'head_randomization_sensitivity.csv', index=False)
    assert {method: sha(run/'checkpoints/best.pt') for method, run in paths.items()} == hashes
    (out/'explanation_scope_zh.md').write_text('# 三维回归解释v002：归一化前特征层\n\n'
        'v001在全局平均池化输入处的空间梯度为常数，RAM与RAMP退化为同一公式，该结果保留。v002改用最后残差主分支第二卷积、最终GroupNorm之前的特征，理由是结构上的非退化性而非挑图。依据同领域回归激活思想作3D适配。只用外折0内部训练中的四名七节完整患者，'
        '按预先固定目标分位选择，两个模型均完整报告；没有按预测误差挑图。\n\n'
        'CPU FP32结果与注册GPU BF16预测可能不同，不替换主结果。图示仅覆盖卷积分支，'
        '原始强度统计、节段身份和集合交互也影响预测。数组方向与物理层厚尚未核实，'
        '图中使用数组轴编号。热图不是局部BMD、解剖真值或因果解释。\n\n'
        '同时保存临时随机回归头的敏感性结果；若热图随机化后仍高度相似，应降低解释强度，'
        '不能挑选好看的图作为正确性证明。逐节删除反映模型扰动敏感性，也不等于该节真实临床贡献。'
        '权重文件前后哈希一致，无新训练，无外折或历史留出影像读取。\n', encoding='utf-8')
    (out/'completion.json').write_text(json.dumps({'status': 'completed', 'cases': 4, 'methods': 2,
                    'patches': 28, 'checkpoint_files_unchanged': True, 'GPU_used': False,
                    'outer_or_holdout_images_read': False, 'new_training': False}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
