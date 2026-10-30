"""沿用原项目的模型和预处理；在真正上传时才加载 PyTorch 与模型。"""

import io
import math
from pathlib import Path
from threading import Lock

MODEL_PATH = Path(__file__).resolve().with_name('best_model.pth')
_runtime = None
_load_lock = Lock()
_inference_lock = Lock()


class ModelNotReady(RuntimeError):
    pass


def get_runtime():
    global _runtime
    with _load_lock:
        if _runtime is not None:
            return _runtime
        if not MODEL_PATH.is_file():
            raise ModelNotReady('未找到 application/best_model.pth。请向后端同学取得训练权重；聊天功能仍可使用。')
        try:
            import numpy as np
            import torch
            from model_arch import BoneResNet3D_Stronger
        except ImportError as exc:
            raise ModelNotReady('影像依赖尚未安装，请按说明安装 PyTorch 与 NumPy。聊天功能不需要这些依赖。') from exc
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = BoneResNet3D_Stronger()
        weights = torch.load(MODEL_PATH, map_location=device, weights_only=True)
        model.load_state_dict(weights)
        model.to(device)
        model.eval()
        _runtime = (np, torch, model, device)
        return _runtime


def preprocess_files(file_contents, np, torch, device):
    final_imgs, pos_encodings = [], []
    reference_shape = None
    for index, content in enumerate(file_contents):
        try:
            img = np.load(io.BytesIO(content), allow_pickle=False)
        except (ValueError, OSError, EOFError) as exc:
            raise ValueError('无法读取 .npy 文件，请提供有效的预处理数组。') from exc
        if not isinstance(img, np.ndarray) or img.ndim != 3 or not img.size:
            if hasattr(img, 'close'):
                img.close()
            raise ValueError('每个 .npy 文件必须是非空的三维数组。')
        if not (np.issubdtype(img.dtype, np.integer) or np.issubdtype(img.dtype, np.floating)):
            raise ValueError('影像数组必须是实数数值。')
        img = img.astype(np.float32)
        if not np.isfinite(img).all():
            raise ValueError('影像数组不能包含 NaN 或无穷大。')
        if reference_shape is not None and img.shape[1:] != reference_shape:
            raise ValueError('T10、T11、T12 数组的后两个维度必须一致。')
        reference_shape = img.shape[1:]
        img = (img - img.mean()) / (img.std() + 1e-6)
        if not np.isfinite(img).all():
            raise ValueError('影像数值范围异常，无法完成归一化。')
        final_imgs.append(img)
        pos_encodings.append(np.full_like(img, (index + 1) * 0.1))
    combined = np.stack([
        np.concatenate(final_imgs, axis=0), np.concatenate(pos_encodings, axis=0)
    ], axis=0)
    return torch.tensor(combined, dtype=torch.float32).unsqueeze(0).to(device)


def predict_bmd(file_contents):
    np, torch, model, device = get_runtime()
    tensor = preprocess_files(file_contents, np, torch, device)
    with _inference_lock, torch.no_grad():
        result = float(model(tensor).item())
    if not math.isfinite(result):
        raise ValueError('模型返回了非有限数值，请检查输入与权重。')
    return result
