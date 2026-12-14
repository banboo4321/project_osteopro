"""Lazy CPU inference with the released three-class checkpoint and its input spec."""
from pathlib import Path
from threading import Lock
import hashlib
import io
import json
import math
import os
import sys

from prediction_service import ModelNotReady

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'classification' / 'three_class' / 'assets'
MODEL_PATH = ASSETS / 'best_cls_model.pth'
MODEL_SPEC_PATH = ASSETS / 'model_spec.json'
CLASSES = ['正常', '骨量减少', '骨质疏松']
INPUT_SPEC = {'vertebrae': ['T10', 'T11', 'T12'], 'shape_dhw': [64, 96, 96],
              'normalization': 'hu_window', 'hu_window': [-1000.0, 2000.0], 'npz_key': 'hu'}
_runtime = None
_load_lock = Lock()
_inference_lock = Lock()


class ClassificationNotReady(ModelNotReady):
    pass


def _signature():
    try:
        return tuple((str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns)
                     for p in (MODEL_PATH, MODEL_SPEC_PATH))
    except FileNotFoundError as exc:
        raise ClassificationNotReady('未找到三分类权重或模型说明，请检查 classification/three_class/assets。') from exc


def get_runtime():
    global _runtime
    with _load_lock:
        signature = _signature()
        if _runtime is not None and _runtime['signature'] == signature:
            return _runtime
        try:
            import numpy as np
            import torch
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            from classification.three_class.osteocls.model import build_model
            from classification.three_class.osteocls.preprocessing import transform_array
            spec = json.loads(MODEL_SPEC_PATH.read_text(encoding='utf-8-sig'))
            digest = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
            if digest != spec['checkpoint_sha256']:
                raise ValueError('权重校验值与 model_spec.json 不一致。')
            checkpoint = torch.load(MODEL_PATH, map_location='cpu', weights_only=True)
            config = checkpoint['config']
            if (checkpoint.get('format_version') != 1 or checkpoint['classes'] != CLASSES
                    or config['classes'] != CLASSES or spec['classes'] != CLASSES
                    or config['input'] != INPUT_SPEC or spec['input'] != INPUT_SPEC
                    or config['model'] != spec['model'] or checkpoint['epoch'] != spec['selected_epoch']):
                raise ValueError('三分类类别、网络或输入配置与发布说明不一致。')
            torch.set_num_threads(min(4, os.cpu_count() or 1))
            model = build_model(config).to('cpu')
            model.load_state_dict(checkpoint['model_state_dict'])
            model.eval()
        except Exception as exc:
            raise ClassificationNotReady('三分类模型加载失败，请检查配套权重、模型说明和 Python 依赖。') from exc
        _runtime = {'signature': signature, 'np': np, 'torch': torch, 'model': model,
                    'transform_array': transform_array, 'input': config['input'],
                    'epoch': int(checkpoint['epoch']), 'sha256': digest}
        return _runtime


def predict_classification(file_contents):
    if len(file_contents) != 3:
        raise ValueError('三分类需要按 T10、T11、T12 顺序提供三个 HU 数组。')
    runtime = get_runtime()
    np, torch = runtime['np'], runtime['torch']
    images = []
    for content in file_contents:
        try:
            array = np.load(io.BytesIO(content), allow_pickle=False)
            images.append(runtime['transform_array'](array, runtime['input']))
        except (ValueError, OSError, EOFError, TypeError) as exc:
            raise ValueError('三分类需要有效的三维 HU NPY 数组，且不能含空值或常量影像。') from exc
        finally:
            if 'array' in locals() and hasattr(array, 'close'):
                array.close()
    with _inference_lock, torch.no_grad():
        scores = runtime['model'](torch.stack(images)[None]).softmax(1)[0].tolist()
    if len(scores) != 3 or not all(math.isfinite(p) and 0 <= p <= 1 for p in scores):
        raise ValueError('分类模型未返回有效的三类得分。')
    label = int(max(range(3), key=scores.__getitem__))
    return {'label': label, 'class_name': CLASSES[label], 'probabilities': dict(zip(CLASSES, scores)),
            'model_epoch': runtime['epoch'], 'model_sha256': runtime['sha256'],
            'input_spec': runtime['input']}
