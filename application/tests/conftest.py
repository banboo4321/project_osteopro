from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import contextlib
import io
import os
import sys
import tempfile
import pytest

SANDBOX = tempfile.TemporaryDirectory(prefix='osteopro-tests-')
TEST_ROOT = Path(SANDBOX.name)
os.environ['OSTEOPRO_DB_PATH'] = str(TEST_ROOT / 'test.db')
os.environ['OSTEOPRO_SECRET_PATH'] = str(TEST_ROOT / 'test.secret')
os.environ['OSTEOPRO_RUNTIME_DIR'] = str(TEST_ROOT / 'runtime')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
with contextlib.redirect_stdout(io.StringIO()):
    import app as application
import database
from werkzeug.security import generate_password_hash


@pytest.fixture(scope='session', autouse=True)
def close_test_database():
    yield
    database.engine.dispose()
    SANDBOX.cleanup()


@pytest.fixture
def web(tmp_path, monkeypatch):
    assert Path(database.DB_PATH).is_relative_to(TEST_ROOT)
    with database.engine.begin() as connection:
        for table in reversed(database.Base.metadata.sorted_tables):
            connection.execute(table.delete())
    headers = {}
    with database.SessionLocal() as session:
        for username, role in [('public-a', 'public'), ('public-b', 'public'), ('doctor', 'doctor')]:
            user = database.User(username=username, display_name=username, role=role,
                                 password_hash=generate_password_hash('test-password'))
            session.add(user)
            session.flush()
            headers[username] = {'Authorization': 'Bearer ' + application.issue_token(user)}
        session.commit()
    jobs = application.dicom_jobs
    executor = ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(jobs, 'root', tmp_path / 'jobs')
    monkeypatch.setattr(jobs, 'futures', {})
    monkeypatch.setattr(jobs, 'executor', executor)
    classification = {'label': 1, 'class_name': '骨量减少',
                      'probabilities': {'正常': .1, '骨量减少': .7, '骨质疏松': .2}, 'model_epoch': 37}
    monkeypatch.setattr(jobs, 'predictor', lambda contents: {'bmd': 1.31, 'classification': classification})
    yield application, application.app.test_client(), headers, jobs
    executor.shutdown(wait=True)
