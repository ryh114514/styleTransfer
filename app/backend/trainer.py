"""
MobileStyleNet 训练服务
封装训练流程，支持异步训练 + 进度查询
"""
import os
import sys
import time
import json
import threading
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
import numpy as np
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mobile_net import MobileNet
from preset_manager import register_trained_model, TRAINED_DIR

# ==================== 配置 ====================
VGG_MEAN = (0.485, 0.456, 0.406)
VGG_STD = (0.229, 0.224, 0.225)

VGG_LAYERS = {
    'conv1_1': 0, 'conv1_2': 2,
    'conv2_1': 5, 'conv2_2': 7,
    'conv3_1': 10, 'conv3_2': 12, 'conv3_3': 14, 'conv3_4': 16,
    'conv4_1': 19, 'conv4_2': 21, 'conv4_3': 23, 'conv4_4': 25,
    'conv5_1': 28, 'conv5_2': 30, 'conv5_3': 32, 'conv5_4': 34,
}

DEFAULT_STYLE_LAYERS = ['conv1_1', 'conv1_2', 'conv2_1', 'conv2_2',
                        'conv3_1', 'conv3_2', 'conv4_1', 'conv4_2',
                        'conv5_1', 'conv5_2']
DEFAULT_CONTENT_LAYER = 'conv4_2'
EARLY_STOP_PATIENCE = 10
MAX_EPOCHS = 100

# ==================== 训练状态管理 ====================
_training_tasks: dict[str, dict] = {}
_tasks_lock = threading.Lock()


def get_task_status(task_id: str) -> dict | None:
    with _tasks_lock:
        return _training_tasks.get(task_id)


def get_all_tasks() -> list[dict]:
    with _tasks_lock:
        return [
            {"task_id": tid, "status": t["status"], "progress": t.get("progress", {}),
             "model_name": t.get("model_name", ""),
             "created_at": t.get("created_at", "")}
            for tid, t in _training_tasks.items()
        ]


# ==================== 数据集 ====================
class ImageFolderDataset(Dataset):
    def __init__(self, folder_path, img_size=256):
        self.img_size = img_size
        self.image_paths = []
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        folder = Path(folder_path)
        for ext in valid_extensions:
            self.image_paths.extend(folder.rglob(f'*{ext}'))
        if not self.image_paths:
            raise RuntimeError(f"在 {folder_path} 中未找到任何图片文件")
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(VGG_MEAN, VGG_STD),
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            img = Image.open(img_path).convert('RGB')
            return self.transform(img)
        except Exception:
            return self.__getitem__((idx + 1) % len(self))


# ==================== VGG 特征提取器 ====================
class VGG19FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = models.vgg19(pretrained=True)
        self.features = vgg.features
        for param in self.features.parameters():
            param.requires_grad = False
        self.eval()

    def forward(self, x, layer_names):
        target_indices = set()
        for name in layer_names:
            if name in VGG_LAYERS:
                target_indices.add(VGG_LAYERS[name])
        max_idx = max(target_indices) if target_indices else 0
        features = {}
        x_out = x
        for idx, layer in enumerate(self.features.named_children()):
            name, module = layer
            x_out = module(x_out)
            for layer_name, layer_idx in VGG_LAYERS.items():
                if layer_idx == idx and layer_name in layer_names:
                    features[layer_name] = x_out
            if idx >= max_idx:
                break
        return features


def gram_matrix(features):
    N, C, H, W = features.size()
    features_flat = features.view(N, C, H * W)
    gram = torch.bmm(features_flat, features_flat.transpose(1, 2))
    return gram / (C * H * W)


class StyleTransferLoss:
    def __init__(self, style_img_tensor, content_layers, style_layers,
                 style_weight=1e6, content_weight=1.0, device='cuda'):
        self.device = device
        self.content_layers = content_layers
        self.style_layers = style_layers
        self.style_weight = style_weight
        self.content_weight = content_weight
        self.vgg = VGG19FeatureExtractor().to(device)
        self.vgg.eval()
        with torch.no_grad():
            style_features = self.vgg(style_img_tensor, style_layers)
            self.style_grams = {}
            for name in style_layers:
                if name in style_features:
                    self.style_grams[name] = gram_matrix(style_features[name])

    def __call__(self, stylized_img, content_img):
        all_layers = list(set(self.content_layers + self.style_layers))
        stylized_features = self.vgg(stylized_img, all_layers)
        content_features = self.vgg(content_img, self.content_layers)
        content_loss = 0.0
        for name in self.content_layers:
            if name in stylized_features and name in content_features:
                content_loss += nn.functional.mse_loss(
                    stylized_features[name], content_features[name])
        style_loss = 0.0
        for name in self.style_layers:
            if name in stylized_features and name in self.style_grams:
                stylized_gram = gram_matrix(stylized_features[name])
                style_loss += nn.functional.mse_loss(
                    stylized_gram, self.style_grams[name].expand_as(stylized_gram))
        total_loss = self.content_weight * content_loss + self.style_weight * style_loss
        return total_loss, content_loss, style_loss


# ==================== 训练函数（在线程中运行）====================
def train_in_thread(task_id: str, style_path: str, model_name: str,
                    img_size=256, batch_size=8, epochs=100,
                    lr=0.001, style_weight=20000, content_weight=1.0,
                    content_folder=None):
    """在线程中运行训练，更新 _training_tasks 状态"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    with _tasks_lock:
        _training_tasks[task_id] = {
            "status": "preparing",
            "progress": {"epoch": 0, "max_epochs": epochs, "total_loss": None,
                         "content_loss": None, "style_loss": None, "lr": None,
                         "epoch_time_s": 0, "eta_s": 0},
            "model_name": model_name,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    try:
        # 内容图片文件夹
        if content_folder is None:
            content_folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                          "..", "MobileStyleNet", "val2017")
        if not os.path.isdir(content_folder):
            # fallback to parent directory's MobileStyleNet/val2017
            content_folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                          "..", "..", "MobileStyleNet", "val2017")
        if not os.path.isdir(content_folder):
            raise RuntimeError(f"内容图片文件夹不存在: {content_folder}，请确保 MobileStyleNet/val2017/ 目录存在")

        with _tasks_lock:
            _training_tasks[task_id]["status"] = "loading_data"

        # 加载数据集
        dataset = ImageFolderDataset(content_folder, img_size)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                                num_workers=0, drop_last=True,
                                pin_memory=(device == 'cuda'))

        # 加载风格图
        style_img = Image.open(style_path).convert('RGB')
        style_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(VGG_MEAN, VGG_STD),
        ])
        style_tensor = style_transform(style_img).unsqueeze(0).to(device)

        # 初始化模型
        model = MobileNet().to(device)
        loss_fn = StyleTransferLoss(
            style_img_tensor=style_tensor,
            content_layers=[DEFAULT_CONTENT_LAYER],
            style_layers=DEFAULT_STYLE_LAYERS,
            style_weight=style_weight,
            content_weight=content_weight,
            device=device,
        )
        optimizer = optim.Adam(model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs * len(dataloader), eta_min=lr * 0.1)

        with _tasks_lock:
            _training_tasks[task_id]["status"] = "training"

        best_total_loss = float('inf')
        epochs_without_improvement = 0
        total_batches = len(dataloader)
        global_step = 0

        for epoch in range(epochs):
            epoch_start = time.time()
            model.train()
            epoch_total_loss = 0.0
            epoch_content_loss = 0.0
            epoch_style_loss = 0.0
            num_batches = 0

            for content_batch in dataloader:
                content_batch = content_batch.to(device)
                stylized_batch = model(content_batch)
                total_loss, content_loss, style_loss = loss_fn(stylized_batch, content_batch)
                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()
                scheduler.step()

                epoch_total_loss += total_loss.item()
                epoch_content_loss += content_loss.item()
                epoch_style_loss += style_loss.item()
                num_batches += 1
                global_step += 1

            avg_total = epoch_total_loss / num_batches
            epoch_time = time.time() - epoch_start
            eta_total = epoch_time * (epochs - epoch - 1)

            with _tasks_lock:
                _training_tasks[task_id]["progress"] = {
                    "epoch": epoch + 1,
                    "max_epochs": epochs,
                    "total_loss": round(avg_total, 4),
                    "content_loss": round(epoch_content_loss / num_batches, 4),
                    "style_loss": round(epoch_style_loss / num_batches, 6),
                    "lr": scheduler.get_last_lr()[0],
                    "epoch_time_s": round(epoch_time, 1),
                    "eta_s": round(max(0, eta_total), 0),
                }

            # 保存最佳模型
            task_dir = TRAINED_DIR / task_id
            task_dir.mkdir(parents=True, exist_ok=True)
            if avg_total < best_total_loss:
                best_total_loss = avg_total
                epochs_without_improvement = 0
                torch.save(model.state_dict(), task_dir / "model.pth")
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= EARLY_STOP_PATIENCE:
                with _tasks_lock:
                    _training_tasks[task_id]["progress"]["epoch"] = epoch + 1
                break

        # 注册模型
        register_trained_model(task_id, model_name, style_path, style_weight, content_weight)

        # 确保模型已保存
        model_path = task_dir / "model.pth"
        if not model_path.exists():
            torch.save(model.state_dict(), model_path)

        with _tasks_lock:
            _training_tasks[task_id]["status"] = "completed"
            _training_tasks[task_id]["progress"]["epoch"] = min(epoch + 1, epochs)

    except Exception as e:
        with _tasks_lock:
            _training_tasks[task_id]["status"] = "failed"
            _training_tasks[task_id]["error"] = str(e)


def start_training(task_id: str, style_path: str, model_name: str,
                   img_size=256, batch_size=8, epochs=100,
                   lr=0.001, style_weight=20000, content_weight=1.0,
                   content_folder=None) -> threading.Thread:
    """启动异步训练，返回训练线程"""
    thread = threading.Thread(
        target=train_in_thread,
        args=(task_id, style_path, model_name, img_size, batch_size, epochs,
              lr, style_weight, content_weight, content_folder),
        daemon=True
    )
    thread.start()
    return thread