"""Export small inference assets without identifiers, split tables or optimizer state."""
from pathlib import Path
import argparse
import json
import shutil
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from osteocls.common import sha256, write_json

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    source, destination = Path(args.checkpoint), Path(args.output)
    value = torch.load(source, map_location='cpu', weights_only=True)
    if value.get('format_version') != 1 or 'classes' not in value:
        raise ValueError('Use best_cls_model.pth rather than a resume checkpoint.')
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source, destination / 'best_cls_model.pth')
    specification = {'format_version': 1, 'classes': value['classes'], 'input': value['config']['input'],
                     'model': value['config']['model'], 'selected_epoch': value['epoch'],
                     'checkpoint_sha256': sha256(source), 'manifest_sha256': value['manifest_sha256']}
    write_json(destination / 'model_spec.json', specification)
    write_json(destination / 'validation_metrics.json', value['validation_metrics'])
    print(json.dumps({'output': str(destination), 'files': sorted(p.name for p in destination.iterdir())}))
