"""One train-only optimizer step; check data, CUDA, AMP and peak GPU allocation."""
import argparse
import json
import torch
from torch.nn import functional as F
from osteocls.common import load_config, project_path, sha256
from osteocls.engine import choose_device, environment, make_loader, seed_everything
from osteocls.model import build_model
from osteocls.prepare import verify_manifest


def check(config_path, device_name='cuda'):
    config = load_config(config_path)
    seed_everything(config['seed'])
    frame, metadata = verify_manifest(project_path(config['manifest']), config['classes'])
    if sha256(project_path(config['labels_file'])) != metadata['labels_sha256']:
        raise ValueError('Labels changed after preparing the frozen manifest.')
    if metadata['input'] != config['input']:
        raise ValueError('Input settings differ from the prepared manifest.')
    device = choose_device(device_name)
    model = build_model(config).to(device)
    loader = make_loader(frame[frame.split.eq('train')], metadata, config, train=True,
                         generator=torch.Generator().manual_seed(config['seed']))
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    amp = bool(config['training']['amp'] and device.type == 'cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['training']['learning_rate'])
    images, labels, _ = next(iter(loader))
    images, labels = images.to(device), labels.to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
    if not torch.isfinite(loss):
        raise RuntimeError('Preflight returned a non-finite loss.')
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    result = {'state': 'preflight_passed', 'environment': environment(device),
              'input_batch_shape': list(images.shape), 'output_shape': list(logits.shape),
              'batch_size': len(images), 'amp': amp, 'parameters': sum(p.numel() for p in model.parameters()),
              'peak_allocated_mib': round(torch.cuda.max_memory_allocated(device) / 1024**2, 1) if device.type == 'cuda' else None,
              'note': 'One optimizer step on training input only. No checkpoint or evaluation result is published.'}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/train_3080ti.json')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = parser.parse_args()
    check(args.config, args.device)
