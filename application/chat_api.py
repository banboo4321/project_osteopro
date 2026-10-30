"""可注册到现有 Flask 项目的聊天接口；不依赖影像模型。"""

import json
import math
import os

import requests
from flask import Blueprint, jsonify, request

chat_bp = Blueprint("deepseek_chat", __name__)

MODE_INSTRUCTIONS = {
    "public_interpretation": "用通俗中文解释用户提供的骨健康检查信息。",
    "medical_guide": "帮助用户整理就诊问题、就诊准备和科室选择。",
    "knowledge_base": "解答骨健康知识问题，清楚区分一般知识与个体结论。",
    "life_advice": "提供一般骨健康生活建议，结合已知信息说明适用条件。",
    "prof_analysis": "面向医务人员解释已提供的检查数据，明确证据和信息缺口。",
    "diag_advice": "面向医务人员整理需要进一步核实的诊疗思路和检查问题。",
}

SYSTEM_PROMPT = """你是 OsteoPro 网页中的中文骨健康问答助手。
本项目附带的 t_score 来自固定演示公式 (BMD-120)/15，未经过临床校准，不能用它套用诊断阈值或作出诊断；不提供真实 Z 值。
围绕用户问题回答；不足以判断时说明缺少什么，不要编造数据或检查发现。
当前接口仅提供文字与可选的数值，未向你提供 CT 图像，不能声称已经阅片，
不能编造椎体形态、骨折、微结构、有限元模拟、风险百分比或指南出处。
不要把 QCT 与 DXA 的单位、阈值或适用人群混为一谈。
数值的测量方法、单位、年龄等未知时，明确限制，不据此直接作出诊断。
提供健康科普和辅助讨论，不能替代临床诊断，不直接为个人开处方或给药物剂量。
对需要紧急评估的症状提醒及时就医。答案尽量清晰简洁。
"""


def validate_payload(body):
    if not isinstance(body, dict):
        raise ValueError("请求体必须是 JSON 对象。")
    mode = body.get("mode", "public_interpretation")
    if not isinstance(mode, str) or mode not in MODE_INSTRUCTIONS:
        raise ValueError("无效的问答模块。")
    audience = body.get("audience", "public")
    if audience not in ("public", "doctor"):
        raise ValueError("无效的回答风格。")
    items = body.get("messages")
    if not isinstance(items, list) or not 1 <= len(items) <= 41:
        raise ValueError("messages 必须包含 1 至 41 条消息。")
    messages = []
    for index, item in enumerate(items):
        expected = "user" if index % 2 == 0 else "assistant"
        if not isinstance(item, dict) or item.get("role") != expected:
            raise ValueError("消息必须以 user 开始，按 user、assistant 顺序交替。")
        content = item.get("content")
        limit = 4000 if expected == "user" else 12000
        if not isinstance(content, str) or not content.strip() or len(content) > limit:
            raise ValueError(f"{expected} 消息不能为空，且不能超过 {limit} 字符。")
        messages.append({"role": expected, "content": content})
    if messages[-1]["role"] != "user":
        raise ValueError("最后一条消息必须是用户问题。")
    if sum(len(item["content"]) for item in messages) > 30000:
        raise ValueError("对话过长，请清空对话后重新提问。")
    context = body.get("context")
    if context is not None:
        if not isinstance(context, dict) or not context:
            raise ValueError("context 必须是非空数值对象或 null。")
        if set(context) - {"bmd", "t_score", "z_score"}:
            raise ValueError("仅允许附带 bmd、t_score、z_score 数值。")
        for value in context.values():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("检查结果必须是有限数值。")
            if not math.isfinite(value) or abs(value) > 100000:
                raise ValueError("检查结果数值无效。")
    return mode, audience, messages, context


@chat_bp.post("/api/chat")
def chat():
    try:
        mode, audience, messages, context = validate_payload(request.get_json(silent=True))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400

    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        return jsonify(error="后端尚未设置 DEEPSEEK_API_KEY，请在启动服务的终端配置。"), 503

    prompt = SYSTEM_PROMPT + "\n当前模块：" + MODE_INSTRUCTIONS[mode]
    prompt += "\n表达风格：" + ("面向医务人员。" if audience == "doctor" else "面向普通用户，少用术语。")
    if context:
        prompt += "\n用户选择附带的预测接口数值（未验证；测量方法及单位未知）："
        prompt += json.dumps(context, ensure_ascii=False, allow_nan=False)
    else:
        prompt += "\n未附带检查结果。不要假定用户有某项检查结果。"

    # audience 是显示风格，不是身份认证。接入正式项目时使用项目真实登录与限流机制。
    try:
        response = requests.post(
            "https://api.deepseek.com/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": os.environ.get("DEEPSEEK_MODEL", "deepseek-flash"),
                "messages": [{"role": "system", "content": prompt}, *messages],
                "thinking": {"type": "disabled"},
                "stream": False,
                "max_tokens": 2048,
            },
            timeout=(10, 90),
        )
    except requests.Timeout:
        return jsonify(error="DeepSeek 响应超时，请稍后重试。"), 504
    except requests.RequestException:
        return jsonify(error="后端无法连接 DeepSeek，请检查服务器网络。"), 502

    if response.status_code != 200:
        errors = {
            401: "DeepSeek API Key 无效，请检查后端配置。",
            402: "DeepSeek API 余额不足，请检查开放平台账户。",
            403: "DeepSeek 拒绝了请求，请检查 API Key 权限。",
            429: "请求过于频繁，请稍后重试。",
        }
        code = 429 if response.status_code == 429 else 502
        return jsonify(error=errors.get(response.status_code, "DeepSeek 暂时无法处理请求，请稍后重试。")), code
    try:
        choice = response.json()["choices"][0]
        reply = choice["message"]["content"]
        if not isinstance(reply, str) or not reply.strip():
            raise ValueError("empty reply")
        if choice.get("finish_reason") == "length":
            reply += "\n\n（本次回答达到长度限制，可以继续追问。）"
        if len(reply) > 12000:
            reply = reply[:11950] + "\n\n（回答过长，已截断，可以继续追问。）"
    except (ValueError, KeyError, IndexError, TypeError):
        return jsonify(error="DeepSeek 没有返回有效回答，请重试。"), 502
    return jsonify(reply=reply)
