"""Windows CT preprocessing entry point. No training or label files."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parent
for key, value in {
    'PYTHONUTF8': '1', 'PYTHONDONTWRITEBYTECODE': '1',
    'MPLCONFIGDIR': str(ROOT / 'cache' / 'mpl'),
    'TORCH_HOME': str(ROOT / 'cache' / 'torch'),
    'TOTALSEG_HOME_DIR': str(ROOT / 'weights' / 'totalsegmentator'),
    'TEMP': str(ROOT / 'cache' / 'tmp'), 'TMP': str(ROOT / 'cache' / 'tmp'),
}.items():
    os.environ[key] = value
(ROOT / 'cache' / 'tmp').mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / 'src'))
from ctpipeline.imageio import install_unicode_nifti_bridge
install_unicode_nifti_bridge()
if __name__ == '__main__':
    from ctpipeline.cli import main
    main()
