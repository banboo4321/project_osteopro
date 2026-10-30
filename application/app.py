"""OsteoPro 本地整合入口：网页、DeepSeek 聊天、原项目影像推理。"""

import os
from pathlib import Path
import re

from flask import Flask, jsonify, request, send_file

from chat_api import chat_bp
from prediction_service import ModelNotReady, predict_bmd, MODEL_PATH

ROOT = Path(__file__).resolve().parent
app = Flask(__name__, static_folder=None)
app.config['MAX_CONTENT_LENGTH'] = 256 * 1024 * 1024
app.register_blueprint(chat_bp)


@app.before_request
def request_size_limit():
    if request.path == '/api/chat':
        request.max_content_length = 128 * 1024


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error='请求内容超过大小限制：聊天 128KB，影像上传 256MB。'), 413


@app.get('/')
def index():
    return send_file(ROOT / 'index.html')


@app.get('/api/status')
def status():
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


@app.post('/predict')
def predict():
    try:
        files = select_uploaded_files()
        bmd_val = predict_bmd([file.read() for file in files])
        # 保留原项目的演示公式，明确标记为估算；不是经校准的临床 T-Score。
        t_score = (bmd_val - 120) / 15
        return jsonify(
            success=True, bmd=round(bmd_val, 2), t_score=round(t_score, 2),
            t_score_is_estimate=True, z_score=None,
            note='T值来自原项目固定公式 (BMD-120)/15，未经临床校准；不估算Z值。',
        )
    except ValueError as exc:
        return jsonify(success=False, error=str(exc)), 400
    except ModelNotReady as exc:
        return jsonify(success=False, error=str(exc)), 503
    except Exception:
        app.logger.exception('Image prediction failed')
        return jsonify(success=False, error='影像推理失败，请检查模型权重与预处理数据是否匹配。'), 500


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
