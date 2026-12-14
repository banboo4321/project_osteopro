from pathlib import Path
import json
import sys
import numpy as np
import pytest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from osteocls.data import raw_array, transform
from osteocls.prepare import index_arrays


def test_patient_subdirectory_and_npz_metadata(tmp_path):
    root = tmp_path / '000123'
    root.mkdir()
    image = np.random.default_rng(1).normal(100, 300, size=(12, 16, 16)).astype(np.float32)
    path = root / 'T10.npz'
    np.savez_compressed(path, hu=image, metadata_json=json.dumps({'status': 'valid'}))
    index = index_arrays(tmp_path)
    assert index[('000123', 'T10')] == [path]
    output = transform(path, {'shape_dhw': [16, 16, 16], 'normalization': 'per_patch_zscore'})
    assert output.shape == (1, 16, 16, 16) and torch.isfinite(output).all()
    assert float(output.mean()) == pytest.approx(0, abs=1e-5)
    assert float(output.std(unbiased=False)) == pytest.approx(1, abs=1e-5)
    np.savez_compressed(path, hu=image, metadata_json=json.dumps({'status': 'review_required'}))
    with pytest.raises(ValueError, match='review'):
        raw_array(path)
