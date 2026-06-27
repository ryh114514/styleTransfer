"""
预设模型动态管理器
扫描 app/models/presets/ 目录，自动发现所有预设模型
支持动态扩充：新建文件夹放入 model.pth + style.jpg + meta.json 即可
"""
import os
import json
from pathlib import Path


# 模型根目录（相对于 backend/）
MODELS_ROOT = Path(__file__).parent.parent / "models"
PRESETS_DIR = MODELS_ROOT / "presets"
TRAINED_DIR = MODELS_ROOT / "trained"


def ensure_dirs():
    """确保模型目录结构存在"""
    PRESETS_DIR.mkdir(parents=True, exist_ok=True)
    TRAINED_DIR.mkdir(parents=True, exist_ok=True)


def discover_presets() -> list[dict]:
    """扫描预设模型目录，返回所有预设模型信息"""
    ensure_dirs()
    presets = []
    
    if not PRESETS_DIR.exists():
        return presets
    
    for model_dir in sorted(PRESETS_DIR.iterdir()):
        if not model_dir.is_dir():
            continue
        
        model_id = model_dir.name
        model_path = model_dir / "model.pth"
        style_path = model_dir / "style.jpg"
        meta_path = model_dir / "meta.json"
        
        # 必须有权重文件
        if not model_path.exists():
            continue
        
        meta = {}
        if meta_path.exists():
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
            except json.JSONDecodeError:
                pass
        
        presets.append({
            "id": model_id,
            "name": meta.get("name", model_id),
            "style_preview": f"/api/models/presets/{model_id}/style.jpg",
            "style_weight": meta.get("style_weight", 20000),
            "content_weight": meta.get("content_weight", 1.0),
            "created_at": meta.get("created_at", ""),
            "is_preset": True,
        })
    
    return presets


def discover_trained_models() -> list[dict]:
    """扫描自定义训练后的模型目录"""
    ensure_dirs()
    trained = []
    
    if not TRAINED_DIR.exists():
        return trained
    
    for model_dir in sorted(TRAINED_DIR.iterdir()):
        if not model_dir.is_dir():
            continue
        
        task_id = model_dir.name
        model_path = model_dir / "model.pth"
        style_path = model_dir / "style.jpg"
        meta_path = model_dir / "meta.json"
        
        if not model_path.exists():
            continue
        
        meta = {}
        if meta_path.exists():
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
            except json.JSONDecodeError:
                pass
        
        trained.append({
            "id": task_id,
            "name": meta.get("name", f"自定义风格 ({task_id[:8]})"),
            "style_preview": f"/api/models/trained/{task_id}/style.jpg",
            "style_weight": meta.get("style_weight", 20000),
            "content_weight": meta.get("content_weight", 1.0),
            "created_at": meta.get("created_at", ""),
            "is_preset": False,
        })
    
    return trained


def get_all_models() -> list[dict]:
    """获取所有可用模型（预设 + 训练后）"""
    return discover_presets() + discover_trained_models()


def get_model_path(model_id: str) -> Path | None:
    """根据 model_id 查找模型权重文件路径"""
    # 先在 presets 中找
    preset_path = PRESETS_DIR / model_id / "model.pth"
    if preset_path.exists():
        return preset_path
    
    # 再在 trained 中找
    trained_path = TRAINED_DIR / model_id / "model.pth"
    if trained_path.exists():
        return trained_path
    
    return None


def get_style_image_path(model_id: str) -> Path | None:
    """获取模型对应的风格预览图路径"""
    for base in [PRESETS_DIR, TRAINED_DIR]:
        path = base / model_id / "style.jpg"
        if path.exists():
            return path
    return None


def register_trained_model(task_id: str, model_name: str, style_path: str,
                           style_weight=20000, content_weight=1.0):
    """注册新训练的模型到 trained 目录"""
    from datetime import datetime
    ensure_dirs()
    
    task_dir = TRAINED_DIR / task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    
    # 复制风格预览图
    import shutil
    src_style = Path(style_path)
    if src_style.exists():
        dest_style = task_dir / "style.jpg"
        if not dest_style.exists():
            shutil.copy(src_style, dest_style)
    
    # 写入元数据
    meta = {
        "name": model_name,
        "style_weight": style_weight,
        "content_weight": content_weight,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(task_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)