from datetime import datetime
from functools import wraps

import os
from pathlib import Path
import re

from flask import Flask, g, jsonify, request, send_file
from werkzeug.exceptions import RequestEntityTooLarge
from chat_api import chat_bp
from prediction_service import MODEL_PATH, ModelNotReady, predict_bmd
from database import (
    Patient, Examination, Result, User, SessionLocal, init_db,
    seed_admin_if_empty,
)
from sqlalchemy import func
from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__, static_folder=None)
app.config['MAX_CONTENT_LENGTH'] = 256 * 1024 * 1024
init_db()

# ==========================================
# --- 0. 认证 ---
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SECRET_PATH = os.path.join(BASE_DIR, '.secret_key')
TOKEN_MAX_AGE = 7 * 24 * 3600  # 7 天


def load_secret():
    if not os.path.exists(SECRET_PATH):
        with open(SECRET_PATH, 'w') as f:
            f.write(os.urandom(32).hex())
    with open(SECRET_PATH) as f:
        return f.read().strip()


serializer = URLSafeTimedSerializer(load_secret())

initial_admin_password = seed_admin_if_empty()
if initial_admin_password:
    print(f"✅ 首次运行已创建管理员账号：admin / {initial_admin_password}")
    print("   请登录后尽快修改密码。")


def issue_token(user):
    return serializer.dumps({'uid': user.id, 'hp': user.password_hash})


def get_current_user():
    header = request.headers.get('Authorization') or ''
    token = header[7:].strip() if header.startswith('Bearer ') else ''
    if not token:
        return None
    try:
        payload = serializer.loads(token, max_age=TOKEN_MAX_AGE)
    except (BadSignature, SignatureExpired):
        return None
    session = SessionLocal()
    try:
        user = session.get(User, payload['uid'])
        if user is None or user.password_hash != payload['hp']:
            return None
        return user
    finally:
        session.close()


def auth_required(roles=None):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            user = get_current_user()
            if user is None:
                return jsonify({"success": False, "error": "未登录或登录已过期"}), 401
            if roles and user.role not in roles:
                return jsonify({"success": False, "error": "无权限执行此操作"}), 403
            return fn(user, *args, **kwargs)
        return wrapper
    return decorator

@chat_bp.before_request
@auth_required()
def require_chat_user(user):
    g.chat_audience = 'public' if user.role == 'public' else 'doctor'
    request.max_content_length = 128 * 1024


app.register_blueprint(chat_bp)


@app.errorhandler(413)
def too_large(_error):
    return jsonify(success=False, error='请求过大：聊天上限 128 KB，影像上传上限 256 MB。'), 413


@app.get('/')
def index():
    return send_file(Path(BASE_DIR) / 'index.html')


@app.get('/api/status')
@auth_required()
def status(user):
    return jsonify(
        chat_key_configured=bool(os.environ.get('DEEPSEEK_API_KEY', '').strip()),
        image_weights_present=MODEL_PATH.is_file(),
    )


def select_uploaded_files():
    files = request.files.getlist('files')
    # 兼容原 HTML 的 T10/T11/T12 字段；整合后的网页统一使用 files。
    if not files:
        files = [request.files.get(name) for name in ('T10', 'T11', 'T12')]
        files = [file for file in files if file is not None]
    if len(files) != 3:
        raise ValueError('请上传 T10、T11、T12 各一个 .npy 文件，共 3 个。')
    ordered = {}
    for file in files:
        name = file.filename or ''
        if not name.lower().endswith('.npy'):
            raise ValueError('影像接口只接受预处理后的 .npy 文件，不能直接上传 DICOM。')
        matches = re.findall(r'T(10|11|12)(?!\d)', name, re.I)
        if len(matches) != 1 or matches[0] in ordered:
            raise ValueError('文件名必须分别包含唯一的 T10、T11、T12，且不能重复。')
        ordered[matches[0]] = file
    if set(ordered) != {'10', '11', '12'}:
        raise ValueError('缺少 T10、T11 或 T12 文件。')
    return [ordered[key] for key in ('10', '11', '12')]


@app.route('/api/login', methods=['POST'])
def api_login():
    data = request.get_json(silent=True) or {}
    username = (data.get('username') or '').strip()
    password = data.get('password') or ''
    if not username or not password:
        return jsonify({"success": False, "error": "请输入用户名和密码"}), 400
    session = SessionLocal()
    try:
        user = session.query(User).filter_by(username=username).first()
        if user is None or not check_password_hash(user.password_hash, password):
            return jsonify({"success": False, "error": "用户名或密码错误"}), 401
        user.last_login = datetime.utcnow()
        session.commit()
        return jsonify({
            "success": True,
            "token": issue_token(user),
            "username": user.username,
            "name": user.display_name,
            "role": user.role,
        })
    finally:
        session.close()


@app.route('/api/me', methods=['GET'])
@auth_required()
def api_me(user):
    return jsonify({
        "success": True,
        "username": user.username,
        "name": user.display_name,
        "role": user.role,
    })


@app.route('/api/change-password', methods=['POST'])
@auth_required()
def api_change_password(user):
    data = request.get_json(silent=True) or {}
    old_password = data.get('old_password') or ''
    new_password = data.get('new_password') or ''
    if len(new_password) < 6:
        return jsonify({"success": False, "error": "新密码长度至少 6 位"}), 400
    session = SessionLocal()
    try:
        current = session.get(User, user.id)
        if not check_password_hash(current.password_hash, old_password):
            return jsonify({"success": False, "error": "原密码错误"}), 400
        current.password_hash = generate_password_hash(new_password)
        session.commit()
        return jsonify({"success": True})
    finally:
        session.close()


@app.route('/api/users', methods=['GET'])
@auth_required(['admin'])
def api_users(user):
    session = SessionLocal()
    try:
        users = session.query(User).order_by(User.created_at).all()
        return jsonify([{
            "id": u.id,
            "username": u.username,
            "name": u.display_name,
            "role": u.role,
            "last_login": u.last_login.strftime('%Y-%m-%d %H:%M') if u.last_login else None,
        } for u in users])
    finally:
        session.close()


@app.route('/api/users', methods=['POST'])
@auth_required(['admin'])
def api_create_user(user):
    data = request.get_json(silent=True) or {}
    username = (data.get('username') or '').strip()
    password = data.get('password') or ''
    display_name = (data.get('display_name') or '').strip() or username
    role = data.get('role') or 'doctor'
    if not username or len(password) < 6:
        return jsonify({"success": False, "error": "用户名不能为空，密码至少 6 位"}), 400
    if role not in ('admin', 'doctor', 'public'):
        return jsonify({"success": False, "error": "无效角色"}), 400
    session = SessionLocal()
    try:
        if session.query(User).filter_by(username=username).first() is not None:
            return jsonify({"success": False, "error": "用户名已存在"}), 400
        session.add(User(
            username=username,
            password_hash=generate_password_hash(password),
            display_name=display_name,
            role=role,
        ))
        session.commit()
        return jsonify({"success": True})
    finally:
        session.close()


@app.route('/api/users/<int:user_id>', methods=['DELETE'])
@auth_required(['admin'])
def api_delete_user(user, user_id):
    if user.id == user_id:
        return jsonify({"success": False, "error": "不能删除当前登录账号"}), 400
    session = SessionLocal()
    try:
        target = session.get(User, user_id)
        if target is None:
            return jsonify({"success": False, "error": "用户不存在"}), 404
        session.delete(target)
        session.commit()
        return jsonify({"success": True})
    finally:
        session.close()


@app.route('/predict', methods=['POST'])
@auth_required()
def predict(user):
    session = SessionLocal()
    try:
        files = select_uploaded_files()
        bmd_val = predict_bmd([file.read() for file in files])
        t_score = round((bmd_val - 120) / 15, 2)
        conclusion = '模型结果待评估（T值为估算）'

        # 持久化：患者 / 检查 / 结果
        record_no = (request.form.get('record_no') or '').strip()
        name = (request.form.get('name') or '').strip() or '匿名患者'
        gender = (request.form.get('gender') or '').strip()
        age_raw = (request.form.get('age') or '').strip()
        age = int(age_raw) if age_raw.isdigit() else None
        fracture_history = (request.form.get('history') or '').strip() or '无'
        operator = user.username

        if record_no:
            patient = session.query(Patient).filter_by(record_no=record_no).first()
        else:
            patient = None
        if patient is None:
            patient = Patient(
                name=name, gender=gender, age=age,
                record_no=record_no, fracture_history=fracture_history,
            )
            session.add(patient)
            session.flush()

        examination = Examination(
            patient_id=patient.id,
            t10_file=files[0].filename or '',
            t11_file=files[1].filename or '',
            t12_file=files[2].filename or '',
            operator=operator,
        )
        session.add(examination)
        session.flush()

        result = Result(
            examination_id=examination.id,
            bmd=round(bmd_val, 2),
            t_score=t_score,
            z_score=None,
            conclusion=conclusion,
        )
        session.add(result)
        session.commit()

        return jsonify({
            "success": True,
            "bmd": round(bmd_val, 2),
            "t_score": t_score,
            "t_score_is_estimate": True,
            "z_score": None,
            "conclusion": conclusion,
            "examination_id": examination.id,
            "patient_id": patient.id,
        })
    except ValueError as e:
        session.rollback()
        return jsonify({"success": False, "error": str(e)}), 400
    except RequestEntityTooLarge:
        raise
    except ModelNotReady as e:
        session.rollback()
        return jsonify(success=False, error=str(e)), 503
    except Exception:
        session.rollback()
        app.logger.exception('Prediction or archive write failed')
        return jsonify(success=False, error='分析失败，请检查模型、影像和数据库。'), 500
    finally:
        session.close()


@app.route('/api/history', methods=['GET'])
@auth_required()
def api_history(user):
    session = SessionLocal()
    try:
        query = session.query(Examination)
        if user.role == 'public':
            query = query.filter(
                Examination.operator.in_([user.username, user.display_name])
            )
        exams = (
            query
            .order_by(Examination.exam_date.desc())
            .limit(500)
            .all()
        )
        rows = []
        for exam in exams:
            latest = (
                session.query(Result)
                .filter_by(examination_id=exam.id)
                .order_by(Result.created_at.desc())
                .first()
            )
            if latest is None:
                continue
            rows.append({
                "examination_id": exam.id,
                "patient_id": exam.patient_id,
                "exam_date": exam.exam_date.strftime('%Y-%m-%d %H:%M'),
                "name": exam.patient.name,
                "record_no": exam.patient.record_no,
                "bmd": latest.bmd,
                "t_score": latest.t_score,
                "z_score": latest.z_score,
                "conclusion": latest.conclusion,
            })
        return jsonify(rows)
    finally:
        session.close()


@app.route('/api/patients', methods=['GET'])
@auth_required(['admin', 'doctor'])
def api_patients(user):
    session = SessionLocal()
    try:
        rows = (
            session.query(Patient, func.count(Examination.id))
            .outerjoin(Examination)
            .group_by(Patient.id)
            .order_by(Patient.created_at.desc())
            .all()
        )
        return jsonify([{
            "id": p.id,
            "name": p.name,
            "gender": p.gender,
            "age": p.age,
            "record_no": p.record_no,
            "fracture_history": p.fracture_history,
            "exam_count": count,
            "created_at": p.created_at.strftime('%Y-%m-%d %H:%M'),
        } for p, count in rows])
    finally:
        session.close()


@app.route('/api/patients/<int:patient_id>', methods=['DELETE'])
@auth_required(['admin', 'doctor'])
def api_delete_patient(user, patient_id):
    session = SessionLocal()
    try:
        patient = session.get(Patient, patient_id)
        if patient is None:
            return jsonify({"success": False, "error": "患者不存在"}), 404
        session.delete(patient)
        session.commit()
        return jsonify({"success": True})
    finally:
        session.close()


# ==========================================
# --- 4. 启动 (核心缩进点) ---
# ==========================================
if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
