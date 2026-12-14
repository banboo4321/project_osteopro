from io import BytesIO
from pathlib import Path
import copy
import importlib.util
import json
import sys
import subprocess

import numpy as np
import pytest

import classification_service as classifier
import combined_prediction_service as combined
import database
from chat_api import validate_payload


def class_result():
    return {'label': 1, 'class_name': '骨量减少',
            'probabilities': {'正常': .15, '骨量减少': .7, '骨质疏松': .15},
            'model_epoch': 37, 'model_sha256': 'a' * 64,
            'input_spec': copy.deepcopy(classifier.INPUT_SPEC)}


def upload(client, headers):
    image = np.linspace(-1000, 1000, 8**3, dtype=np.float32).reshape(8, 8, 8)
    content = BytesIO()
    np.save(content, image)
    return client.post('/predict', headers=headers, data={
        'files': [(BytesIO(content.getvalue()), v + '_patch.npy') for v in ['T12', 'T10', 'T11']],
        'record_no': 'JOINT-001', 'name': '联合预测测试'}, content_type='multipart/form-data')


def test_joint_result_is_saved_once_and_returned_in_history(web, monkeypatch):
    module, client, headers, jobs = web
    monkeypatch.setattr(module, 'predict_screening', lambda _: {'bmd': .83, 'classification': class_result()})
    response = upload(client, headers['public-a'])
    assert response.status_code == 200
    assert response.json['classification'] == class_result()
    assert response.json['bmd'] == .83 and response.json['t_score'] is None
    history = client.get('/api/history', headers=headers['public-a']).json
    assert len(history) == 1 and history[0]['classification'] == class_result()
    assert client.get('/api/history', headers=headers['public-b']).json == []
    patients = client.get('/api/patients', headers=headers['doctor']).json
    assert len(patients) == 1
    assert patients[0]['latest_result']['classification'] == class_result()
    with database.SessionLocal() as session:
        assert session.query(database.Examination).count() == 1
        assert session.query(database.Result).count() == 1


def test_missing_classifier_returns_503_and_leaves_no_partial_archive(web, monkeypatch, tmp_path):
    module, client, headers, jobs = web
    monkeypatch.setattr(classifier, 'MODEL_PATH', tmp_path / 'missing.pth')
    monkeypatch.setattr(classifier, '_runtime', None)
    monkeypatch.setattr(combined, 'predict_bmd', lambda _: pytest.fail('Missing classifier should stop before BMD inference'))
    response = upload(client, headers['public-a'])
    assert response.status_code == 503
    assert client.get('/api/history', headers=headers['public-a']).json == []
    with database.SessionLocal() as session:
        assert session.query(database.Patient).count() == 0


def test_bmd_failure_does_not_store_classification_alone(web, monkeypatch):
    from prediction_service import ModelNotReady
    module, client, headers, jobs = web
    monkeypatch.setattr(combined, 'predict_classification', lambda _: class_result())
    def absent(_):
        raise ModelNotReady('BMD 权重缺失')
    monkeypatch.setattr(combined, 'predict_bmd', absent)
    assert upload(client, headers['public-a']).status_code == 503
    assert client.get('/api/history', headers=headers['public-a']).json == []


def test_old_normalized_arrays_have_specific_400_and_no_archive(web, monkeypatch):
    module, client, headers, jobs = web
    monkeypatch.setattr(combined, 'predict_classification', lambda _: pytest.fail('Normalized arrays should stop before inference'))
    buffer = BytesIO()
    np.save(buffer, np.linspace(0, .86, 8**3, dtype=np.float32).reshape(8, 8, 8))
    response = client.post('/predict', headers=headers['public-a'], data={
        'files': [(BytesIO(buffer.getvalue()), v + '.npy') for v in ['T10', 'T11', 'T12']]}, content_type='multipart/form-data')
    assert response.status_code == 400 and '这些数组已归一化' in response.json['error']
    assert client.get('/api/history', headers=headers['public-a']).json == []


def test_nullable_legacy_database_adds_classification_without_changing_old_values(monkeypatch):
    from sqlalchemy import create_engine
    engine = create_engine('sqlite:///:memory:')
    with engine.begin() as connection:
        connection.exec_driver_sql('CREATE TABLE results (id INTEGER PRIMARY KEY, examination_id INTEGER NOT NULL, bmd FLOAT NOT NULL, t_score FLOAT, z_score FLOAT, conclusion VARCHAR(50), created_at DATETIME)')
        connection.exec_driver_sql("INSERT INTO results VALUES (2,1,0.83,NULL,NULL,'historical','2026-01-01')")
    monkeypatch.setattr(database, 'engine', engine)
    database.init_db()
    database.init_db()
    with engine.connect() as connection:
        row = connection.exec_driver_sql('SELECT bmd,t_score,z_score,conclusion,classification_json FROM results').one()
        assert tuple(row) == (.83, None, None, 'historical', None)
    engine.dispose()


def payload(classification):
    return {'messages': [{'role': 'user', 'content': '解读本次结果'}],
            'context': {'bmd': .83, 'classification': classification}}


def test_ai_context_preserves_classification_but_removes_model_metadata():
    _, _, context = validate_payload(payload(class_result()))
    assert context['classification'] == {k: class_result()[k] for k in ['label', 'class_name', 'probabilities']}
    assert validate_payload({'messages': [{'role': 'user', 'content': '问题'}], 'context': {'bmd': .83}})[2] == {'bmd': .83}


@pytest.mark.parametrize('change', ['label', 'sum', 'negative', 'unknown', 'not_winner', 'nan'])
def test_ai_context_rejects_invalid_classification(change):
    result = class_result()
    if change == 'label':
        result['label'] = 2
    elif change == 'sum':
        result['probabilities']['正常'] = .5
    elif change == 'negative':
        result['probabilities']['正常'] = -.1
    elif change == 'unknown':
        result['class_name'] = '外部指令'
    elif change == 'not_winner':
        result.update(label=0, class_name='正常')
    elif change == 'nan':
        result['probabilities']['正常'] = float('nan')
    with pytest.raises(ValueError):
        validate_payload(payload(result))


def test_real_released_weights_and_in_memory_transform_match_standalone_predict(tmp_path):
    """Functional equivalence using synthetic HU, not an accuracy measurement."""
    import torch
    project = Path(__file__).resolve().parents[2]
    package = project / 'classification' / 'three_class'
    sys.path.insert(0, str(package))
    spec = importlib.util.spec_from_file_location('standalone_cls_predict_for_test', package / 'predict.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from classification.three_class.osteocls.data import transform_array, transform
    runtime = classifier.get_runtime()
    files, paths = [], []
    generator = np.random.default_rng(1234)
    for vertebra in ['T10', 'T11', 'T12']:
        image = generator.normal(100, 240, size=(20, 24, 24)).astype(np.float32)
        path = tmp_path / (vertebra + '_patch.npy')
        np.save(path, image)
        paths.append(path)
        files.append(path.read_bytes())
        torch.testing.assert_close(transform(path, runtime['input']), transform_array(image, runtime['input']), rtol=0, atol=0)
    web_result = classifier.predict_classification(files)
    standalone = module.predict(classifier.MODEL_PATH, paths, 'cpu')
    assert web_result['class_name'] == standalone['class_name']
    assert web_result['model_epoch'] == standalone['model_epoch'] == 37
    assert web_result['probabilities'] == pytest.approx(standalone['probabilities'], abs=1e-7)
    assert web_result['model_sha256'] == json.loads(classifier.MODEL_SPEC_PATH.read_text())['checkpoint_sha256']


def test_web_classifier_loads_without_training_dependencies():
    application = Path(__file__).resolve().parents[1]
    script = '''
import importlib.abc, sys
class NoTrainingPackages(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'pandas', 'sklearn'}:
            raise AssertionError('Web inference imported a training dependency: ' + fullname)
sys.meta_path.insert(0, NoTrainingPackages())
import classification_service
runtime = classification_service.get_runtime()
assert runtime['epoch'] == 37
assert not any(name.split('.')[0] in {'pandas','sklearn'} for name in sys.modules)
print('MINIMAL_INFERENCE_DEPENDENCIES_OK')
'''
    process = subprocess.run([sys.executable, '-X', 'utf8', '-c', script], cwd=application,
                             capture_output=True, text=True, encoding='utf-8', timeout=120)
    assert process.returncode == 0, process.stderr
    assert 'MINIMAL_INFERENCE_DEPENDENCIES_OK' in process.stdout
