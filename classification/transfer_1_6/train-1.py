import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc

# --- 1. 定义 Focal Loss (解决难样本问题) ---
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()

# --- 2. 模型定义 (适配迁移学习) ---
class ResidualBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock3D, self).__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels)
            )

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return self.relu(out)

class BoneResNet3D_Classification(nn.Module):
    def __init__(self, num_classes=2):
        super(BoneResNet3D_Classification, self).__init__()
        self.in_channels = 32
        self.conv1 = nn.Conv3d(2, 32, kernel_size=3, stride=(3, 2, 2), padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(32)
        self.relu = nn.ReLU(inplace=True)
        
        self.layer1 = self._make_layer(32, 32, blocks=2, stride=1)
        self.layer2 = self._make_layer(32, 64, blocks=2, stride=2)
        self.layer3 = self._make_layer(64, 128, blocks=2, stride=2)
        self.layer4 = self._make_layer(128, 256, blocks=2, stride=2)
        
        self.avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        # 分类头：增加 Dropout 强度防止过拟合
        self.fc = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5), 
            nn.Linear(64, num_classes)
        )

    def _make_layer(self, in_ch, out_ch, blocks, stride):
        layers = []
        layers.append(ResidualBlock3D(in_ch, out_ch, stride))
        for _ in range(1, blocks):
            layers.append(ResidualBlock3D(out_ch, out_ch))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# --- 3. 核心：权重加载与迁移逻辑 ---
def load_pretrained_regression(model, checkpoint_path):
    print(f"正在尝试加载回归权重: {checkpoint_path}")
    pretrained_dict = torch.load(checkpoint_path)
    model_dict = model.state_dict()

    # 1. 过滤掉最后的全连接层（因为回归输出是1，分类是2）
    # 核心是将除了 fc 以外的权重全部继承
    pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict and "fc.3" not in k}
    
    # 2. 更新现有的权重字典
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)
    print("✅ 成功继承回归模型特征提取权重！")
    return model

# --- 4. 数据集定义 (保持原样) ---
class BoneMultiSliceDataset(Dataset):
    def __init__(self, df, npy_dir, target_slices=['T10', 'T11', 'T12']):
        self.npy_dir = npy_dir
        self.target_slices = target_slices
        self.data_list = []
        all_files = [f for f in os.listdir(npy_dir) if f.endswith('.npy')]
        from collections import defaultdict
        patient_files = defaultdict(list)
        for f in all_files:
            pid = f.split('_')[0].strip().zfill(10)
            patient_files[pid].append(f)
        for _, row in df.iterrows():
            pid = row['ID']
            if pid in patient_files:
                matched_files = {}
                for f in patient_files[pid]:
                    for s in self.target_slices:
                        if f"_{s}_" in f: matched_files[s] = os.path.join(npy_dir, f)
                if matched_files:
                    # 分类逻辑：T > -1 为正常(1)，否则为异常(0)
                    avg_val = row['avg_BMD']
                    label = 1 if avg_val > -1.0 else 0
                    self.data_list.append({'slice_paths': matched_files, 'label': label})

    def __getitem__(self, idx):
        item = self.data_list[idx]
        slice_dict = item['slice_paths']
        loaded_imgs = [np.load(slice_dict[s]) if s in slice_dict else None for s in self.target_slices]
        valid_imgs = [img for img in loaded_imgs if img is not None]
        default_img = valid_imgs[0]
        final_imgs, pos_encodings = [], []
        last_valid = default_img
        for i, img in enumerate(loaded_imgs):
            curr_img = img if img is not None else last_valid
            curr_img = curr_img.astype(np.float32)
            curr_img = (curr_img - curr_img.mean()) / (curr_img.std() + 1e-6)
            final_imgs.append(curr_img)
            pos_val = (i + 1) * 0.1
            pos_enc = np.full_like(curr_img, pos_val)
            pos_encodings.append(pos_enc)
            if img is not None: last_valid = img
        img_stack = np.concatenate(final_imgs, axis=0)
        pos_stack = np.concatenate(pos_encodings, axis=0)
        combined = np.stack([img_stack, pos_stack], axis=0)
        return torch.tensor(combined, dtype=torch.float32), torch.tensor(item['label'], dtype=torch.long)

    def __len__(self):
        return len(self.data_list)

def train_classification(train_ds, val_ds, device, regression_path):
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=4)
    
    model = BoneResNet3D_Classification().to(device)
    
    if os.path.exists(regression_path):
        model = load_pretrained_regression(model, regression_path)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-1)
    criterion = FocalLoss(alpha=0.25, gamma=2)
    
    best_val_loss = float('inf')
    # 【新增】用于记录 Loss 历史以便画图
    history = {'train_loss': [], 'val_loss': []} 

    for epoch in range(50):
        model.train()
        t_loss = 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            t_loss += loss.item()
            
        model.eval()
        v_loss = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                out = model(imgs)
                v_loss += criterion(out, labels).item()
        
        avg_t_loss = t_loss/len(train_loader)
        avg_v_loss = v_loss/len(val_loader)
        history['train_loss'].append(avg_t_loss)
        history['val_loss'].append(avg_v_loss)
        
        print(f"Epoch [{epoch+1}/50] - T-Loss: {avg_t_loss:.4f}, V-Loss: {avg_v_loss:.4f}")
        
        if avg_v_loss < best_val_loss:
            best_val_loss = avg_v_loss
            torch.save(model.state_dict(), 'best_cls_model.pth')

    # 评估与素材收集
    model.load_state_dict(torch.load('best_cls_model.pth'))
    model.eval()
    all_targets, all_probs, all_preds = [], [], []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out = model(imgs)
            probs = torch.softmax(out, dim=1)[:, 1] # 获取正类（异常）概率
            all_targets.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(torch.argmax(out, dim=1).cpu().numpy())

    fpr, tpr, _ = roc_curve(all_targets, all_probs)
    auc_val = auc(fpr, tpr)
    print(f"\n✅ 最终验证集 AUC: {auc_val:.4f}")
    
    # 【修改】返回 history, probs 等所有绘图所需数据
    return auc_val, all_preds, all_targets, all_probs, history

def main():
    EXCEL_PATH = '/root/autodl-tmp/data/bmd_T.xlsx'
    NPY_DIR = '/root/autodl-tmp/data/ROI'
    REGRESSION_WEIGHTS = '/root/autodl-tmp/data/best_model.pth' 
    device = torch.device("cuda")
    
    df = pd.read_excel(EXCEL_PATH)
    df['ID'] = df['ID'].astype(str).str.strip().str.zfill(10)
    df['avg_BMD'] = df[['L1', 'L2', 'L3', 'L4']].mean(axis=1)
    df = df.dropna(subset=['avg_BMD'])
    
    pids = df['ID'].unique()
    np.random.seed(42)
    np.random.shuffle(pids)
    split = int(len(pids) * 0.7)
    
    train_ds = BoneMultiSliceDataset(df[df['ID'].isin(pids[:split])], NPY_DIR)
    val_ds = BoneMultiSliceDataset(df[df['ID'].isin(pids[split:])], NPY_DIR)
    
    # 执行训练并获取绘图素材
    auc_score, preds, targets, probs, history = train_classification(train_ds, val_ds, device, REGRESSION_WEIGHTS)

    # 【核心：保存绘图素材文件】
    plot_assets = {
        'all_labels': targets,      # 真实标签
        'all_preds': preds,        # 预测类别
        'all_probs': probs,        # 预测概率（画ROC必备）
        'histories': [history],    # Loss 曲线
        'auc_score': auc_score     # AUC 分数
    }
    asset_path = '/root/autodl-tmp/plot_assets_cls.pth'
    torch.save(plot_assets, asset_path)
    print(f"✅ 绘图素材已保存至: {asset_path}")

if __name__ == "__main__":
    main()