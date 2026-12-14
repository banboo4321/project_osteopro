from pathlib import Path
from datetime import datetime, timezone
import argparse
import copy
import json
import math
import os
import platform
import random
import shutil
import uuid
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from .common import ROOT, load_config, project_path, read_json, sha256, write_json
from .data import VertebraDataset
from .metrics import summarize, save_predictions, plot_history
from .model import build_model
from .prepare import verify_manifest


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def worker_seed(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def choose_device(name):
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Check the GPU image; --device cpu is only for local smoke tests.')
    device = torch.device(name)
    if device.type == 'cpu':
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    return device


def make_loader(frame, metadata, config, train=False, generator=None):
    dataset = VertebraDataset(frame, metadata['data_root'], config['input'], augment=train and config['training']['augment'])
    return DataLoader(dataset, batch_size=config['training']['batch_size'], shuffle=train,
                      num_workers=config['training']['num_workers'], pin_memory=torch.cuda.is_available(),
                      worker_init_fn=worker_seed, generator=generator, drop_last=False, persistent_workers=False)


def torch_save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def environment(device):
    return {'python': platform.python_version(), 'platform': platform.platform(), 'torch': str(torch.__version__),
            'numpy': np.__version__, 'torch_cuda_runtime': torch.version.cuda, 'device': str(device),
            'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None}


def code_hashes():
    files = list(ROOT.glob('*.py')) + list((ROOT / 'osteocls').glob('*.py')) + list((ROOT / 'scripts').glob('*.py'))
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(files)}


def rng_snapshot(generator):
    n = np.random.get_state()
    return {'python': random.getstate(), 'numpy': [n[0], n[1].tolist(), n[2], n[3], n[4]],
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'loader': generator.get_state()}


def restore_rng(state, generator):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])
    generator.set_state(state['loader'].cpu())


@torch.no_grad()
def inference(model, loader, device, amp=False):
    model.eval()
    labels, probabilities, ids = [], [], []
    total_loss = 0.
    for images, target, patient_ids in loader:
        images, target = images.to(device), target.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == 'cuda'):
            logits = model(images)
            loss = F.cross_entropy(logits, target, reduction='sum')
        total_loss += float(loss)
        probabilities.extend(logits.float().softmax(1).cpu().tolist())
        labels.extend(target.cpu().tolist())
        ids.extend(patient_ids)
    return ids, labels, probabilities, total_loss / len(labels)


def signature(config):
    value = copy.deepcopy(config)
    value['training'].pop('epochs', None)
    return value


def train(config_path, run_name=None, resume=None, device_name='cuda'):
    config = load_config(config_path)
    training = config['training']
    device = choose_device(device_name)
    seed_everything(config['seed'])
    manifest_path = project_path(config['manifest'])
    frame, metadata = verify_manifest(manifest_path, config['classes'])
    if sha256(project_path(config['labels_file'])) != metadata['labels_sha256']:
        raise ValueError('Labels changed after splitting. Create a new experiment with a new manifest path.')
    if metadata['input'] != config['input']:
        raise ValueError('Input settings changed after splitting; preserve the split and confirm the experiment configuration.')
    if resume:
        resume = Path(resume).resolve()
        run_dir = resume.parent
        previous = torch.load(resume, map_location='cpu', weights_only=True)
        if previous['manifest_sha256'] != metadata['manifest_sha256'] or signature(previous['config']) != signature(config):
            raise ValueError('Resume requires the same frozen manifest and training configuration.')
    else:
        if run_name and (Path(run_name).name != run_name or run_name in ('.', '..')):
            raise ValueError('run-name must be a directory name, not a path.')
        run_dir = ROOT / 'runs' / (run_name or datetime.now(timezone.utc).strftime('cls_%Y%m%d_%H%M%S'))
        run_dir.mkdir(parents=True, exist_ok=False)
        previous = None
    generator = torch.Generator().manual_seed(config['seed'])
    train_frame, val_frame = frame[frame.split.eq('train')], frame[frame.split.eq('val')]
    train_loader = make_loader(train_frame, metadata, config, train=True, generator=generator)
    val_loader = make_loader(val_frame, metadata, config)
    model = build_model(config).to(device)
    counts = np.bincount(train_frame.label.astype(int), minlength=3)
    if (counts == 0).any():
        raise ValueError('Training split needs every class.')
    weight = len(train_frame) / (3 * counts) if training['class_weight'] else np.ones(3)
    weights = torch.tensor(weight, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training['learning_rate'], weight_decay=training['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=.5, patience=4)
    amp = bool(training['amp'] and device.type == 'cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    start, stale, history = 0, 0, []
    best_score, best_loss, best_epoch = -1., float('inf'), 0
    if previous:
        model.load_state_dict(previous['model_state_dict'])
        optimizer.load_state_dict(previous['optimizer'])
        scheduler.load_state_dict(previous['scheduler'])
        scaler.load_state_dict(previous['scaler'])
        start, stale, history = previous['epoch'], previous['stale'], previous['history']
        best_score, best_loss, best_epoch = previous['best_score'], previous['best_loss'], previous['best_epoch']
        restore_rng(previous['rng'], generator)
    else:
        write_json(run_dir / 'config.json', config)
        shutil.copyfile(manifest_path, run_dir / 'split.private.csv')
        write_json(run_dir / 'run_info.json', {'environment': environment(device), 'code_sha256': code_hashes(),
                   'manifest_sha256': metadata['manifest_sha256'], 'labels_sha256': metadata['labels_sha256'],
                   'classes': config['classes'], 'train_class_counts': counts.tolist(), 'class_weights': weight.tolist(),
                   'selection': 'validation balanced_accuracy, then lower validation CE; test is evaluated separately',
                   'initialization': 'random initialization; no legacy regression weights'})
    print(json.dumps({'run_dir': str(run_dir), 'environment': environment(device), 'train_patients': len(train_frame),
                      'val_patients': len(val_frame), 'class_weights': weight.tolist()}, ensure_ascii=False), flush=True)
    for epoch in range(start + 1, training['epochs'] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss, samples = 0., 0
        for step, (images, target, _) in enumerate(train_loader):
            images, target = images.to(device), target.to(device)
            accumulation = training['accumulation_steps']
            group_first_step = (step // accumulation) * accumulation
            group_samples = min(accumulation * training['batch_size'], len(train_frame) - group_first_step * training['batch_size'])
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(images)
                # Reduction=sum preserves inverse-frequency weights even at batch_size=1.
                summed_loss = F.cross_entropy(logits, target, weight=weights, reduction='sum')
                loss = summed_loss / group_samples
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss; inspect inputs before continuing.')
            scaler.scale(loss).backward()
            total_loss += float(summed_loss.detach())
            samples += len(target)
            if (step + 1) % accumulation == 0 or step + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), training['gradient_clip'])
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        ids, labels, probabilities, val_loss = inference(model, val_loader, device, amp)
        metrics = summarize(labels, probabilities, config['classes'])
        scheduler.step(val_loss)
        row = {'epoch': epoch, 'train_loss': total_loss / samples, 'val_loss': val_loss,
               'learning_rate': float(optimizer.param_groups[0]['lr']),
               **{key: metrics[key] for key in ['accuracy', 'balanced_accuracy', 'macro_f1', 'auc_macro_ovr']}}
        if not all(math.isfinite(v) for v in row.values()):
            raise RuntimeError('Non-finite training or validation metrics.')
        history.append(row)
        score = metrics['balanced_accuracy']
        improved = score > best_score + 1e-8 or (abs(score - best_score) <= 1e-8 and val_loss < best_loss)
        if improved:
            best_score, best_loss, best_epoch, stale = score, val_loss, epoch, 0
            best = {'format_version': 1, 'model_state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    'config': config, 'classes': config['classes'], 'epoch': epoch,
                    'manifest_sha256': metadata['manifest_sha256'], 'validation_metrics': metrics}
            torch_save(run_dir / 'best_cls_model.pth', best)
            write_json(run_dir / 'best_validation_metrics.json', metrics)
            save_predictions(run_dir / 'validation_predictions.private.csv', ids, labels, probabilities, config['classes'])
        else:
            stale += 1
        pd.DataFrame(history).to_csv(run_dir / 'history.csv', index=False)
        torch_save(run_dir / 'last_checkpoint.pth', {
            'model_state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            'scaler': scaler.state_dict(), 'epoch': epoch, 'config': config, 'manifest_sha256': metadata['manifest_sha256'],
            'best_score': best_score, 'best_loss': best_loss, 'best_epoch': best_epoch,
            'stale': stale, 'history': history, 'rng': rng_snapshot(generator)})
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if stale >= training['patience']:
            print('Early stopping on validation metrics.', flush=True)
            break
    if history:
        plot_history(history, run_dir / 'training_curves.png')
    write_json(run_dir / 'training_summary.json', {'best_epoch': best_epoch, 'best_validation_balanced_accuracy': best_score,
               'completed_epochs': len(history), 'test_evaluated': False, 'checkpoint': 'best_cls_model.pth'})
    print('TRAINING_COMPLETE ' + str(run_dir / 'best_cls_model.pth'), flush=True)
    return run_dir


def main():
    parser = argparse.ArgumentParser(description='Train three-class CT model with frozen patient splits.')
    parser.add_argument('--config', default='configs/train_3080ti.json')
    parser.add_argument('--run-name')
    parser.add_argument('--resume')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = parser.parse_args()
    train(args.config, args.run_name, args.resume, args.device)
