from pathlib import Path
import copy
import sys
import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from osteocls.common import ROOT, load_config, write_json
from osteocls.labels import build_labels
from osteocls.prepare import prepare, verify_manifest
from osteocls.model import build_model
from osteocls import engine
from osteocls.evaluate import evaluate
from predict import predict
from preflight import check


def test_report_classes_and_review_rows(tmp_path):
    source = tmp_path / 'source.xlsx'
    rows = [
        ['0001', '正常', '首图直接判读', ''],
        ['0001', '正常', '首图直接判读', ''],
        ['0002', '骨量减少', '临界首图判读（推断）', ''],
        ['0003', '骨质疏松', '首图直接判读', ''],
        ['0003', '正常', '首图直接判读', ''],
        ['0004', '', '待复核', '无法可靠判断'],
    ]
    pd.DataFrame(rows, columns=['ID', '首图分类', '分类判定方式', '分类备注']).to_excel(source, sheet_name='腰椎骨密度', index=False)
    result = build_labels([source], tmp_path / 'labels')
    assert result['clean_patients'] == 1
    assert result['review_patient_ids'] == 3
    clean = pd.read_csv(tmp_path / 'labels/labels_clean.csv', dtype={'patient_id': str})
    assert clean.patient_id.tolist() == ['0001']
    assert clean.label.tolist() == [0]


@pytest.fixture
def prepared(tmp_path):
    data = tmp_path / 'arrays'
    data.mkdir()
    labels = []
    random = np.random.default_rng(123)
    for i in range(30):
        pid, label = f'{i:06}', i % 3
        labels.append({'patient_id': pid, 'label': label, 'class_name': ['正常', '骨量减少', '骨质疏松'][label]})
        for vertebra in ['T10', 'T11', 'T12']:
            np.save(data / f'{pid}_{vertebra}_patch.npy', random.normal(100, 200, size=(16, 16, 16)).astype(np.float32))
    label_file = tmp_path / 'labels.csv'
    pd.DataFrame(labels).to_csv(label_file, index=False)
    config = load_config(ROOT / 'configs/train_3080ti.json')
    config.update(labels_file=str(label_file), manifest=str(tmp_path / 'manifest/split.csv'))
    config['input']['shape_dhw'] = [16, 16, 16]
    config['model'].update(base_channels=2, dropout=0.)
    config['training'].update(epochs=1, num_workers=0, batch_size=2, accumulation_steps=4, amp=False, augment=False)
    config_path = tmp_path / 'config.json'
    write_json(config_path, config)
    prepare(config, data)
    return config, config_path, data


def test_patient_splits_are_frozen_and_files_verified(prepared):
    config, _, data = prepared
    frame, metadata = verify_manifest(config['manifest'], config['classes'])
    assert len(frame) == 30 and not frame.patient_id.duplicated().any()
    for name in ['train', 'val', 'test']:
        assert set(frame[frame.split.eq(name)].label) == {0, 1, 2}
    with pytest.raises(FileExistsError):
        prepare(config, data)
    row = frame.iloc[0]
    np.save(data / row.T10, np.zeros((16, 16, 16), dtype=np.float32))
    with pytest.raises(ValueError, match='changed'):
        verify_manifest(config['manifest'], config['classes'])


def test_train_resume_evaluate_and_single_inference(prepared, tmp_path, monkeypatch):
    config, config_path, data = prepared
    monkeypatch.setattr(engine, 'ROOT', tmp_path / 'training')
    assert check(config_path, 'cpu')['state'] == 'preflight_passed'
    run = engine.train(config_path, run_name='resume', device_name='cpu')
    config['training']['epochs'] = 2
    write_json(config_path, config)
    engine.train(config_path, resume=run / 'last_checkpoint.pth', device_name='cpu')
    full = engine.train(config_path, run_name='uninterrupted', device_name='cpu')
    resumed = torch.load(run / 'last_checkpoint.pth', map_location='cpu', weights_only=True)
    uninterrupted = torch.load(full / 'last_checkpoint.pth', map_location='cpu', weights_only=True)
    assert resumed['epoch'] == 2
    for key, weight in resumed['model_state_dict'].items():
        torch.testing.assert_close(weight, uninterrupted['model_state_dict'][key], rtol=1e-6, atol=1e-7)
    results = evaluate(run / 'best_cls_model.pth', split='test', device_name='cpu')
    frame, _ = verify_manifest(config['manifest'], config['classes'])
    row = frame[frame.split.eq('test')].iloc[0]
    prediction = predict(run / 'best_cls_model.pth', [data / row[v] for v in ['T10', 'T11', 'T12']])
    assert prediction['class_name'] in config['classes']
    assert sum(prediction['probabilities'].values()) == pytest.approx(1., abs=1e-6)
    assert results['split'] == 'test' and results['patients'] == len(frame[frame.split.eq('test')])
    assert (run / 'evaluation_test/confusion_matrix.png').is_file()
    assert (run / 'evaluation_test/roc_ovr.png').is_file()
