from pathlib import Path
import argparse
import json
import torch
from osteocls.common import write_json
from osteocls.data import transform
from osteocls.engine import choose_device
from osteocls.model import build_model


def predict(checkpoint_path, paths, device_name='cpu'):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    if len(paths) != 3:
        raise ValueError('Provide T10, T11, T12 in that exact order.')
    images = torch.stack([transform(Path(path), config['input']) for path in paths])[None]
    device = choose_device(device_name)
    model = build_model(config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    with torch.no_grad():
        probabilities = model(images.to(device)).softmax(1)[0].cpu().tolist()
    label = int(max(range(3), key=probabilities.__getitem__))
    return {'label': label, 'class_name': config['classes'][label],
            'probabilities': dict(zip(config['classes'], probabilities)), 'model_epoch': checkpoint['epoch'],
            'vertebrae_order': config['input']['vertebrae'], 'input_spec': config['input']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Single-patient inference with the checkpoint input specification.')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--t10', required=True)
    parser.add_argument('--t11', required=True)
    parser.add_argument('--t12', required=True)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cpu')
    parser.add_argument('--output')
    args = parser.parse_args()
    result = predict(args.checkpoint, [args.t10, args.t11, args.t12], args.device)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
