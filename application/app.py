from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import numpy as np
import io
import os
from model_arch import BoneResNet3D_Stronger

app = Flask(__name__)
CORS(app)

# ==========================================
# --- 1. 模型初始化 ---
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BoneResNet3D_Stronger()

MODEL_PATH = 'best_model.pth'
if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    print(f"✅ 模型加载成功！运行设备: {device}")
else:
    print(f"❌ 警告：未找到 {MODEL_PATH}，请确保权重文件在当前目录下。")

# ==========================================
# --- 2. 预处理函数 (确保缩进正确) ---
# ==========================================
def preprocess_files(file_contents):
    final_imgs = []
    pos_encodings = []

    for i, content in enumerate(file_contents):
        # 加载 .npy
        img = np.load(io.BytesIO(content))
        img = img.astype(np.float32)

        # Z-Score 归一化
        img = (img - img.mean()) / (img.std() + 1e-6)
        final_imgs.append(img)

        # 位置编码 (0.1, 0.2, 0.3)
        pos_val = (i + 1) * 0.1
        pos_enc = np.full_like(img, pos_val)
        pos_encodings.append(pos_enc)

    # 堆叠
    img_stack = np.concatenate(final_imgs, axis=0)
    pos_stack = np.concatenate(pos_encodings, axis=0)
    combined = np.stack([img_stack, pos_stack], axis=0)
    
    return torch.tensor(combined, dtype=torch.float32).unsqueeze(0).to(device)

# ==========================================
# --- 3. 路由接口 ---
# ==========================================
@app.route('/predict', methods=['POST'])
def predict():
    try:
        files = request.files.getlist("files")
        if len(files) != 3:
            return jsonify({"success": False, "error": "请同时上传3个.npy文件"}), 400

        # 按文件名排序确保顺序一致
        files.sort(key=lambda x: x.filename)
        contents = [f.read() for f in files]

        # 推理
        input_tensor = preprocess_files(contents)
        with torch.no_grad():
            output = model(input_tensor)
            bmd_val = float(output.item())

        # 计算分数 (逻辑同前)
        t_score = (bmd_val - 120) / 15
        
        return jsonify({
            "success": True,
            "bmd": round(bmd_val, 2),
            "t_score": round(t_score, 2),
            "z_score": round(t_score + 0.5, 2)
        })
    except Exception as e:
        print(f"❌ 推理错误: {str(e)}")
        return jsonify({"success": False, "error": str(e)}), 500

# ==========================================
# --- 4. 启动 (核心缩进点) ---
# ==========================================
if __name__ == '__main__':
    # 确保这一行相对于 if 有一个 Tab 或 4个空格的缩进
    app.run(host='0.0.0.0', port=5000, debug=False)