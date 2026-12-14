import importlib
import json
import platform
import torch

packages = {}
for name in ['numpy', 'pandas', 'openpyxl', 'sklearn', 'matplotlib']:
    module = importlib.import_module(name)
    packages[name] = module.__version__
result = {'python': platform.python_version(), 'torch': str(torch.__version__),
          'torch_cuda_runtime': torch.version.cuda, 'cuda_available': torch.cuda.is_available(),
          'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
          'gpu_total_mib': round(torch.cuda.get_device_properties(0).total_memory / 1024**2) if torch.cuda.is_available() else None,
          'packages': packages}
print(json.dumps(result, indent=2))
if not result['cuda_available']:
    raise SystemExit('GPU training requires a working CUDA-enabled PyTorch image.')
