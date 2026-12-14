from pathlib import Path
import argparse
import json
import torch
from .common import project_path, sha256, write_json
from .engine import choose_device, inference, make_loader
from .metrics import summarize, save_predictions, plot_evaluation
from .model import build_model
from .prepare import verify_manifest


def evaluate(checkpoint_path, manifest_path=None, split='test', device_name='cuda', output=None):
    checkpoint_path = Path(checkpoint_path).resolve()
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    manifest = Path(manifest_path or project_path(config['manifest']))
    frame, metadata = verify_manifest(manifest, config['classes'])
    if metadata['manifest_sha256'] != checkpoint['manifest_sha256'] or metadata['input'] != config['input']:
        raise ValueError('Evaluate with the original frozen manifest and input settings.')
    device = choose_device(device_name)
    model = build_model(config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    rows = frame[frame.split.eq(split)]
    ids, labels, probabilities, loss = inference(model, make_loader(rows, metadata, config), device,
                                                 bool(config['training']['amp']))
    metrics = summarize(labels, probabilities, config['classes'])
    directory = Path(output or checkpoint_path.parent / ('evaluation_' + split)).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    result = {'split': split, 'checkpoint_sha256': sha256(checkpoint_path),
              'manifest_sha256': metadata['manifest_sha256'], 'selected_epoch': checkpoint['epoch'],
              'loss': loss, 'classes': config['classes'], **metrics}
    write_json(directory / 'metrics.json', result)
    save_predictions(directory / 'predictions.private.csv', ids, labels, probabilities, config['classes'])
    plot_evaluation(directory, labels, probabilities, metrics)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description='Evaluate a fixed checkpoint without model selection on the test set.')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--manifest')
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--output')
    args = parser.parse_args()
    evaluate(args.checkpoint, args.manifest, args.split, args.device, args.output)
