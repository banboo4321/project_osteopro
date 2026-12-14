"""Single-computer DICOM jobs; inputs and products stay in ignored runtime/."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from threading import Lock
import json
import os
import re
import stat
import subprocess
import sys
import uuid
import zipfile

ROOT = Path(__file__).resolve().parent
PIPELINE = ROOT.parent / 'ct_pipeline'
MAX_FILES = 10000
MAX_BYTES = 2 * 1024 ** 3


class PipelineUnavailable(RuntimeError):
    pass


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def inside(root, relative):
    """Validate archive entries and worker output paths on Windows and Linux."""
    name = str(relative).replace('\\', '/')
    parts = PurePosixPath(name)
    if not name or parts.is_absolute() or ':' in name or '\x00' in name or any(p in ('.', '..') for p in name.split('/')):
        raise ValueError('文件路径无效，请重新整理影像目录。')
    reserved = {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(10)), *(f'LPT{i}' for i in range(10))}
    if any(p.rstrip(' .') != p or p.split('.')[0].upper() in reserved for p in parts.parts):
        raise ValueError('影像文件名包含系统保留名称。')
    path = root.joinpath(*parts.parts).resolve()
    if not path.is_relative_to(root.resolve()) or path == root.resolve():
        raise ValueError('文件路径超出影像目录。')
    return path


def save_uploads(files, destination):
    """Stream files, retain relative folders, and bound decompressed data size."""
    if not files:
        raise ValueError('请选择 DICOM 文件夹或一个 ZIP 压缩包。')
    if len(files) > MAX_FILES:
        raise ValueError('单次影像文件数量过多。')
    destination.mkdir(parents=True, exist_ok=True)
    count = total = 0
    seen = set()

    def write_stream(name, stream):
        nonlocal count, total
        path = inside(destination, name)
        key = str(path).casefold()
        if key in seen:
            raise ValueError('存在重复的影像文件路径。')
        seen.add(key)
        count += 1
        if count > MAX_FILES:
            raise ValueError('解压后的文件数量过多。')
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as target:
            while block := stream.read(1024 * 1024):
                total += len(block)
                if total > MAX_BYTES:
                    raise ValueError('影像解压后超过 2 GB，请仅选择本次 CT 序列。')
                target.write(block)

    if len(files) == 1 and (files[0].filename or '').lower().endswith('.zip'):
        try:
            with zipfile.ZipFile(files[0].stream) as archive:
                infos = archive.infolist()
                if len(infos) > MAX_FILES or sum(i.file_size for i in infos) > MAX_BYTES:
                    raise ValueError('ZIP 解压后的文件数量或总大小过大。')
                for info in infos:
                    if info.is_dir():
                        inside(destination, info.filename.rstrip('/\\'))
                        continue
                    if stat.S_ISLNK(info.external_attr >> 16) or info.flag_bits & 1:
                        raise ValueError('请选择未加密且不含符号链接的 ZIP。')
                    with archive.open(info) as stream:
                        write_stream(info.filename, stream)
        except (zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
            raise ValueError('ZIP 文件无法读取，请检查压缩包。') from exc
    else:
        if any((f.filename or '').lower().endswith('.zip') for f in files):
            raise ValueError('ZIP 请单独上传；文件夹请直接选择 DICOM 文件。')
        for file in files:
            write_stream(file.filename or '', file.stream)
    if not count:
        raise ValueError('所选影像目录为空。')
    return {'files': count, 'bytes': total}


def settings():
    config = read_json(ROOT / 'pipeline.local.json') if (ROOT / 'pipeline.local.json').is_file() else {}
    python = os.environ.get('CT_PIPELINE_PYTHON') or config.get('python_executable') or sys.executable
    weights = os.environ.get('CT_PIPELINE_WEIGHTS_DIR') or config.get('weights_dir') or str(PIPELINE / 'weights' / 'totalsegmentator')
    return dict(python=python, weights=str(Path(weights).resolve()),
                threads=max(1, min(int(config.get('threads', 4)), os.cpu_count() or 1)),
                timeout=int(config.get('timeout_seconds', 3600)))


def pipeline_status():
    values = settings()
    weights = Path(values['weights'])
    return {'python_configured': Path(values['python']).is_file(),
            'weights_present': (weights / 'nnunet' / 'results').is_dir() or any(weights.glob('Dataset*')),
            'configured': (ROOT / 'pipeline.local.json').is_file() or bool(os.environ.get('CT_PIPELINE_PYTHON'))}


def run_worker(command, env, log, timeout):
    with subprocess.Popen(command, env=env, cwd=str(PIPELINE), stdout=log, stderr=subprocess.STDOUT,
                          creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0) as process:
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            import psutil
            try:
                for child in psutil.Process(process.pid).children(recursive=True):
                    try:
                        child.kill()
                    except psutil.NoSuchProcess:
                        pass
            except psutil.NoSuchProcess:
                pass
            process.kill()
            process.wait()
            raise


class DicomJobs:
    def __init__(self, predictor, archive, runtime=None):
        self.root = Path(runtime or os.environ.get('OSTEOPRO_RUNTIME_DIR') or ROOT / 'runtime') / 'dicom'
        self.predictor, self.archive = predictor, archive
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='ct-job')
        self.lock, self.futures = Lock(), {}

    def directory(self, task_id):
        if not re.fullmatch(r'[a-f0-9]{32}', task_id):
            raise FileNotFoundError
        directory = self.root / task_id
        if not (directory / 'task.json').is_file():
            raise FileNotFoundError
        return directory

    def load(self, task_id):
        directory = self.directory(task_id)
        with self.lock:
            task = read_json(directory / 'task.json')
            if task['state'] in ('queued', 'running') and task_id not in self.futures:
                task.update(state='failed', message='上次任务因服务退出而中断，可点击重试继续。')
                write_json(directory / 'task.json', task)
        progress = directory / 'progress.json'
        if progress.is_file() and task['state'] == 'running':
            task.update({k: v for k, v in read_json(progress).items() if k in ('stage', 'progress', 'message')})
        return task

    def public(self, task_id):
        task = self.load(task_id)
        value = {k: v for k, v in task.items() if k not in ('fields', 'operator', 'owner_id', 'series_override')}
        value['patient_info'] = task['fields']
        return value

    def _queue(self, directory):
        with self.lock:
            if sum(not f.done() for f in self.futures.values()) >= 4:
                self._update(directory, state='failed', message='当前处理队列已满，请稍后重试。')
                raise ValueError('当前处理队列已满，请等待已有任务完成。')
            self.futures[directory.name] = self.executor.submit(self._run, directory.name)

    def create(self, files, fields, user):
        if not Path(settings()['python']).is_file():
            raise PipelineUnavailable('请先在后端配置 CT 数据处理的 Python 环境。')
        directory = self.root / uuid.uuid4().hex
        directory.mkdir(parents=True)
        try:
            info = save_uploads(files, directory / 'input')
        except Exception:
            write_json(directory / 'intake_error.json', {'state': 'invalid_upload'})
            raise
        task = dict(id=directory.name, owner_id=user.id, operator=user.username, fields=fields,
                    state='queued', stage='queued', progress=0, message='影像已接收，等待处理。',
                    input_info=info, series_options=[], previews=[], result=None)
        write_json(directory / 'task.json', task)
        self._queue(directory)
        return self.public(directory.name)

    def recent(self, user):
        rows = []
        if self.root.exists():
            for path in sorted(self.root.glob('*/task.json'), key=lambda p: p.stat().st_mtime, reverse=True):
                task = read_json(path)
                if user.role != 'public' or task['owner_id'] == user.id:
                    rows.append(self.public(path.parent.name))
                if len(rows) >= 20:
                    break
        return rows

    def restart(self, task_id, series_id=None):
        directory = self.directory(task_id)
        with self.lock:
            task = read_json(directory / 'task.json')
            future = self.futures.get(task_id)
            if future is not None and not future.done():
                raise ValueError('任务仍在处理中。')
            if task['state'] == 'completed':
                raise ValueError('该任务已经完成，请直接查看结果。')
            if series_id is not None:
                options = {x['series_id']: x for x in task['series_options']}
                if series_id not in options:
                    raise ValueError('请选择当前任务中的一个可用 CT 序列。')
                option = options[series_id]
                task['series_override'] = {option['case_id']: series_id}
            task.update(state='queued', stage='queued', progress=0, message='任务已重新排队。')
            write_json(directory / 'task.json', task)
        self._queue(directory)
        return self.public(task_id)

    def preview_path(self, task_id, name):
        task = self.load(task_id)
        if not any(x['name'] == name for x in task['previews']):
            raise FileNotFoundError
        manifest = read_json(self.directory(task_id) / 'output.json')
        return inside(self.directory(task_id), manifest['previews'][name])

    def _update(self, directory, **values):
        task = read_json(directory / 'task.json')
        task.update(values)
        write_json(directory / 'task.json', task)
        return task

    def _run(self, task_id):
        directory = self.directory(task_id)
        try:
            task = self._update(directory, state='running', stage='inventory', progress=5, message='正在识别 CT 序列。')
            cfg = settings()
            config = read_json(PIPELINE / 'configs' / 'web.template.json')
            config.update(input_dir=str(directory / 'input'), output_dir=str(directory / 'output'),
                          series_overrides=task.get('series_override', {}))
            config['segmentation']['threads'] = cfg['threads']
            write_json(directory / 'config.json', config)
            env = os.environ.copy()
            env.update(PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg',
                       TOTALSEG_HOME_DIR=cfg['weights'], MPLCONFIGDIR=str(directory / 'cache' / 'mpl'),
                       TORCH_HOME=str(directory / 'cache' / 'torch'))
            with (directory / 'worker.log').open('w', encoding='utf-8') as log:
                returncode = run_worker([cfg['python'], '-B', str(PIPELINE / 'web_worker.py'),
                                         '--job-dir', str(directory)], env, log, cfg['timeout'])
            progress = read_json(directory / 'progress.json') if (directory / 'progress.json').exists() else {}
            if returncode == 10:
                self._update(directory, state='awaiting_series', **progress)
                return
            if returncode not in (0, 20):
                self._update(directory, state='failed', stage=progress.get('stage', 'pipeline'),
                             message=progress.get('message', '影像处理失败，请检查处理环境或重试。'))
                return
            output = read_json(directory / 'output.json')
            previews = [dict(name=k, label='脊柱概览' if k == 'overview' else k + ' 三视图') for k in output['previews']]
            self._update(directory, previews=previews, quality=output['quality'])
            if returncode == 20:
                self._update(directory, state='review_required', stage='qc', progress=85, message=progress['message'])
                return
            self._update(directory, stage='predict', progress=92, message='预处理完成，正在进行 BMD 回归与三分类预测。')
            paths = [inside(directory, p) for p in output['npy']]
            result = self.archive(self.predictor([p.read_bytes() for p in paths]),
                                  [p.name for p in paths], task['operator'], task['fields'])
            result.update(input_kind='dicom', preprocessing=output['preprocessing'])
            self._update(directory, state='completed', stage='completed', progress=100,
                         message='CT 处理、BMD 回归、三分类预测和档案保存已完成。', result=result)
        except subprocess.TimeoutExpired:
            self._update(directory, state='failed', message='处理超过配置时限，可调整后重试。')
        except Exception:
            import traceback
            with (directory / 'error.log').open('w', encoding='utf-8') as log:
                traceback.print_exc(file=log)
            self._update(directory, state='failed', message='处理未完成，请检查本地处理日志和模型环境后重试。')
