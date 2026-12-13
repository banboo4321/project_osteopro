from flask import Blueprint, jsonify, request, send_file
from werkzeug.exceptions import HTTPException, NotFound
from dicom_service import PipelineUnavailable
from record_service import patient_fields


def register_dicom_routes(app, auth_required, jobs):
    bp = Blueprint('dicom_jobs', __name__)

    def authorize(task_id, user):
        try:
            task = jobs.load(task_id)
        except FileNotFoundError as exc:
            raise NotFound('任务不存在。') from exc
        if user.role == 'public' and task['owner_id'] != user.id:
            raise NotFound('任务不存在。')
        return task

    @bp.errorhandler(HTTPException)
    def http_error(error):
        return jsonify(success=False, error=error.description), error.code

    @bp.get('/api/dicom/tasks')
    @auth_required()
    def recent(user):
        return jsonify(jobs.recent(user))

    @bp.post('/api/dicom/tasks')
    @auth_required()
    def create(user):
        try:
            fields = patient_fields(request.form)
            files = request.files.getlist('files')
            return jsonify(jobs.create(files, fields, user)), 202
        except ValueError as exc:
            return jsonify(success=False, error=str(exc)), 400
        except PipelineUnavailable as exc:
            return jsonify(success=False, error=str(exc)), 503

    @bp.get('/api/dicom/tasks/<task_id>')
    @auth_required()
    def status(user, task_id):
        authorize(task_id, user)
        return jsonify(jobs.public(task_id))

    @bp.post('/api/dicom/tasks/<task_id>/retry')
    @auth_required()
    def retry(user, task_id):
        authorize(task_id, user)
        try:
            payload = request.get_json(silent=True) or {}
            if not isinstance(payload, dict):
                raise ValueError('请求内容应为 JSON 对象。')
            if payload.get('series_id') is not None and not isinstance(payload['series_id'], str):
                raise ValueError('序列编号应为字符串。')
            return jsonify(jobs.restart(task_id, payload.get('series_id'))), 202
        except (ValueError, TypeError) as exc:
            return jsonify(success=False, error=str(exc)), 400

    @bp.get('/api/dicom/tasks/<task_id>/previews/<name>')
    @auth_required()
    def preview(user, task_id, name):
        authorize(task_id, user)
        try:
            response = send_file(jobs.preview_path(task_id, name), mimetype='image/png')
            response.headers['Cache-Control'] = 'private, no-store'
            return response
        except FileNotFoundError as exc:
            raise NotFound('该质控图片尚未生成。') from exc

    app.register_blueprint(bp)
