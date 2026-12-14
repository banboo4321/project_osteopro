from io import BytesIO
from pathlib import Path
import json
import stat
import time
import zipfile
import pytest
from werkzeug.datastructures import FileStorage
import dicom_service as service
import database


def zip_upload(entries):
    data = BytesIO()
    with zipfile.ZipFile(data, 'w') as archive:
        for key, value in entries:
            archive.writestr(key, value)
    data.seek(0)
    return FileStorage(stream=data, filename='ct.zip')


@pytest.mark.parametrize('name', ['../outside', 'a/../../outside', '/absolute', 'C:/file', 'a:b', 'CON.dcm', 'folder./x'])
def test_archive_paths_do_not_escape(tmp_path, name):
    with pytest.raises(ValueError):
        service.save_uploads([zip_upload([(name, b'dicom')])], tmp_path / 'input')
    assert not (tmp_path / 'outside').exists()


def test_zip_links_and_duplicate_paths_rejected(tmp_path):
    info = zipfile.ZipInfo('link')
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with pytest.raises(ValueError):
        service.save_uploads([zip_upload([(info, b'elsewhere')])], tmp_path / 'links')
    with pytest.raises(ValueError):
        service.save_uploads([zip_upload([('a/CT', b'1'), ('a/ct', b'2')])], tmp_path / 'duplicates')


def test_upload_budget_and_directory_structure(tmp_path, monkeypatch):
    service.save_uploads([FileStorage(stream=BytesIO(b'dicom'), filename='scan/series/001')], tmp_path / 'folder')
    assert (tmp_path / 'folder/scan/series/001').read_bytes() == b'dicom'
    monkeypatch.setattr(service, 'MAX_BYTES', 4)
    with pytest.raises(ValueError):
        service.save_uploads([zip_upload([('001.dcm', b'12345')])], tmp_path / 'oversize')


def fake_worker(command, env, log, timeout, *, code=0):
    job = Path(command[-1])
    for name in ['T10', 'T11', 'T12']:
        (job / (name + '.npy')).write_bytes(b'checked-model-input')
    (job / 'preview.png').write_bytes(b'\x89PNG\r\n\x1a\nfixture')
    service.write_json(job / 'output.json', {
        'npy': [v + '.npy' for v in ['T10', 'T11', 'T12']],
        'previews': {'overview': 'preview.png'},
        'quality': [{'vertebra': 'T10', 'status': 'valid' if code == 0 else 'review_required'}],
        'preprocessing': {'profile': 'test-isolated-worker'}})
    service.write_json(job / 'progress.json', {'stage': 'qc', 'progress': 88, 'message': '质控结果'})
    return code


def submit(client, headers):
    return client.post('/api/dicom/tasks', headers=headers, data={
        'files': (BytesIO(b'dicom'), 'scan/001.dcm'), 'name': '测试病例',
        'record_no': 'TEST-001', 'dxa_t_score': '-1.1'}, content_type='multipart/form-data')


def wait(jobs, task_id):
    for _ in range(500):
        result = jobs.load(task_id)
        if result['state'] not in ('queued', 'running') and jobs.futures[task_id].done():
            return result
        time.sleep(.01)
    raise AssertionError('Test worker did not finish')


def test_job_owner_preview_and_single_archive(web, monkeypatch):
    module, client, headers, jobs = web
    monkeypatch.setattr(service, 'run_worker', fake_worker)
    assert client.get('/api/dicom/tasks').status_code == 401
    response = submit(client, headers['public-a'])
    assert response.status_code == 202
    task_id = response.json['id']
    task = wait(jobs, task_id)
    assert task['state'] == 'completed'
    assert task['result']['bmd'] == 1.31
    assert task['result']['classification']['class_name'] == '骨量减少'
    assert task['result']['t_score'] == -1.1
    assert task['result']['t_score_is_estimate'] is False
    assert client.get('/api/dicom/tasks/' + task_id, headers=headers['public-b']).status_code == 404
    assert client.get(f'/api/dicom/tasks/{task_id}/previews/overview', headers=headers['public-b']).status_code == 404
    assert client.get(f'/api/dicom/tasks/{task_id}/previews/overview', headers=headers['public-a']).data.startswith(b'\x89PNG')
    assert client.get('/api/dicom/tasks', headers=headers['public-b']).json == []
    assert len(client.get('/api/dicom/tasks', headers=headers['doctor']).json) == 1
    assert client.post(f'/api/dicom/tasks/{task_id}/retry', headers=headers['public-a'], json={}).status_code == 400
    assert len(client.get('/api/history', headers=headers['public-a']).json) == 1


def test_qc_rejection_does_not_predict_or_archive(web, monkeypatch):
    module, client, headers, jobs = web
    monkeypatch.setattr(service, 'run_worker', lambda *args: fake_worker(*args, code=20))
    monkeypatch.setattr(jobs, 'predictor', lambda _: pytest.fail('QC-rejected input reached predictor'))
    response = submit(client, headers['public-a'])
    assert wait(jobs, response.json['id'])['state'] == 'review_required'
    assert client.get('/api/history', headers=headers['public-a']).json == []


def test_ambiguous_series_can_be_selected_and_retried(web, monkeypatch):
    module, client, headers, jobs = web
    def worker(command, env, log, timeout):
        job = Path(command[-1])
        config = service.read_json(job / 'config.json')
        if not config['series_overrides']:
            service.write_json(job / 'progress.json', {'stage': 'inventory', 'progress': 10,
                'message': '选择序列', 'series_options': [{'case_id': 'case_a', 'series_id': 'series_a'}]})
            return 10
        assert config['series_overrides'] == {'case_a': 'series_a'}
        return fake_worker(command, env, log, timeout)
    monkeypatch.setattr(service, 'run_worker', worker)
    task_id = submit(client, headers['public-a']).json['id']
    assert wait(jobs, task_id)['state'] == 'awaiting_series'
    url = f'/api/dicom/tasks/{task_id}/retry'
    assert client.post(url, headers=headers['public-a'], json={'series_id': 'unrelated'}).status_code == 400
    assert client.post(url, headers=headers['public-a'], json={'series_id': 'series_a'}).status_code == 202
    assert wait(jobs, task_id)['state'] == 'completed'
    assert len(client.get('/api/history', headers=headers['public-a']).json) == 1


def test_npy_still_saves_result_and_optional_dxa(web, monkeypatch):
    module, client, headers, jobs = web
    monkeypatch.setattr(module, 'predict_screening', lambda _: {'bmd': 1.23,
        'classification': {'label': 0, 'class_name': '正常', 'probabilities': {'正常': .8, '骨量减少': .15, '骨质疏松': .05}}})
    response = client.post('/predict', headers=headers['public-a'], data={
        'files': [(BytesIO(b'array'), v + '.npy') for v in ['T12', 'T10', 'T11']],
        'record_no': 'NPY-001'}, content_type='multipart/form-data')
    assert response.status_code == 200
    assert response.json['bmd'] == 1.23 and response.json['t_score'] is None
    assert response.json['classification']['class_name'] == '正常'
    assert client.post('/predict', headers=headers['public-a'], data={'dxa_t_score': 'nan'}).status_code == 400


def test_legacy_score_migration_preserves_rows(web, monkeypatch):
    from sqlalchemy import create_engine
    engine = create_engine('sqlite:///:memory:')
    with engine.begin() as c:
        c.exec_driver_sql('CREATE TABLE results (id INTEGER PRIMARY KEY, examination_id INTEGER NOT NULL, bmd FLOAT NOT NULL, t_score FLOAT NOT NULL, z_score FLOAT NOT NULL, conclusion VARCHAR(50), created_at DATETIME)')
        c.exec_driver_sql("INSERT INTO results VALUES (7,2,1.2,-7.9,0,'old','2026-01-01')")
    monkeypatch.setattr(database, 'engine', engine)
    database.init_db()
    with engine.connect() as c:
        row = c.exec_driver_sql('SELECT id,bmd,t_score FROM results').one()
        assert tuple(row) == (7, 1.2, -7.9)
        assert all(r['notnull'] == 0 for r in c.exec_driver_sql('PRAGMA table_info(results)').mappings() if r['name'] in ('t_score', 'z_score'))
