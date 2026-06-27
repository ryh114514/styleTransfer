"""
Neural Style Transfer Backend Server
FastAPI + WebSocket 视频实时风格迁移服务

启动方式:
    cd app/backend
    python main.py
    # 或: uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""
import os
import io
import sys
import json
import uuid
import shutil
import asyncio
from pathlib import Path
from datetime import datetime

import uvicorn
from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

# 确保当前目录在 path 中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preset_manager import (
    get_all_models, get_model_path, get_style_image_path,
    discover_presets, discover_trained_models,
    register_trained_model, ensure_dirs,
    MODELS_ROOT, PRESETS_DIR, TRAINED_DIR
)
from trainer import start_training, get_task_status, get_all_tasks
from stream_handler import handle_style_stream
from adain_service import adain_service

# ==================== 应用初始化 ====================

app = FastAPI(
    title="Neural Style Transfer API",
    description="MobileStyleNet + AdaIN 实时风格迁移后端",
    version="1.0.0",
)

# CORS 允许移动端访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== 启动事件 ====================

@app.on_event("startup")
async def startup():
    """服务启动时初始化"""
    ensure_dirs()
    print("=" * 60)
    print("  Neural Style Transfer Backend")
    print("=" * 60)

    # 检查 AdaIN 模型
    ada_models_dir = Path(__file__).parent / "ada_models"
    vgg_path = ada_models_dir / "vgg_normalised.pth"
    decoder_path = ada_models_dir / "decoder.pth"
    if not vgg_path.exists() or not decoder_path.exists():
        print(f"[WARNING] AdaIN models not found in {ada_models_dir}")
        print("  Please copy vgg_normalised.pth and decoder.pth from AdaIN/ to app/backend/ada_models/")
    else:
        print(f"[OK] AdaIN models found")

    # 扫描模型
    presets = discover_presets()
    trained = discover_trained_models()
    print(f"[OK] Found {len(presets)} preset models + {len(trained)} trained models")

    # 检查 CUDA
    import torch
    if torch.cuda.is_available():
        print(f"[OK] GPU: {torch.cuda.get_device_name(0)}")
        print(f"     VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("[WARNING] No GPU found, using CPU (will be slow)")

    # 检查内容图片文件夹
    content_dirs = [
        Path(__file__).parent.parent.parent / "MobileStyleNet" / "val2017",
        Path(__file__).parent.parent / "MobileStyleNet" / "val2017",
    ]
    found = False
    for d in content_dirs:
        if d.exists() and any(d.iterdir()):
            print(f"[OK] Content images: {d}")
            found = True
            break
    if not found:
        print("[WARNING] No content image folder (val2017/) found, training may fail")

    print("=" * 60)


# ==================== 静态文件服务（模型预览图） ====================
# 模型目录直接提供静态文件访问
@app.get("/api/models/{model_type}/{model_id}/style.jpg")
async def serve_style_preview(model_type: str, model_id: str):
    """提供模型风格预览图"""
    path = get_style_image_path(model_id)
    if path and path.exists():
        return FileResponse(path, media_type="image/jpeg")
    return JSONResponse({"error": "Preview not found"}, status_code=404)


# ==================== REST API ====================

@app.get("/api/health")
async def health_check():
    """健康检查 + GPU 信息"""
    import torch
    gpu_info = {}
    if torch.cuda.is_available():
        gpu_info = {
            "name": torch.cuda.get_device_name(0),
            "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
            "cuda_version": torch.version.cuda,
        }
    return {
        "status": "ok",
        "time": datetime.now().isoformat(),
        "gpu": gpu_info,
        "pytorch_version": torch.__version__,
    }


@app.get("/api/models")
async def list_models():
    """获取所有可用模型列表（预设 + 已训练的）"""
    return {"models": get_all_models()}


@app.get("/api/models/presets")
async def list_presets():
    """获取预设模型列表"""
    return {"models": discover_presets()}


@app.get("/api/models/trained")
async def list_trained():
    """获取用户训练后的模型列表"""
    return {"models": discover_trained_models()}


@app.post("/api/upload-style")
async def upload_style_image(
    file: UploadFile = File(...),
    model_name: str = Form("Custom Style"),
    img_size: int = Form(256),
    style_weight: float = Form(20000),
    content_weight: float = Form(1.0),
):
    """
    上传风格图并触发训练
    返回训练任务 ID
    """
    # 验证文件
    if not file.content_type or not file.content_type.startswith("image/"):
        return JSONResponse({"error": "Please upload an image file"}, status_code=400)

    # 保存上传的风格图
    task_id = uuid.uuid4().hex[:12]
    uploads_dir = Path(__file__).parent / "uploads"
    uploads_dir.mkdir(exist_ok=True)
    style_path = uploads_dir / f"{task_id}_{file.filename}"
    
    content = await file.read()
    with open(style_path, "wb") as f:
        f.write(content)

    # 验证图片可读
    from PIL import Image
    try:
        img = Image.open(style_path)
        img.verify()
    except Exception:
        style_path.unlink(missing_ok=True)
        return JSONResponse({"error": "Invalid image file"}, status_code=400)

    # 启动异步训练
    start_training(
        task_id=task_id,
        style_path=str(style_path),
        model_name=model_name,
        img_size=img_size,
        style_weight=style_weight,
        content_weight=content_weight,
    )

    return {
        "task_id": task_id,
        "status": "training_started",
        "model_name": model_name,
    }


@app.get("/api/training-status/{task_id}")
async def training_status(task_id: str):
    """查询训练进度"""
    status = get_task_status(task_id)
    if status is None:
        return JSONResponse({"error": "Task not found"}, status_code=404)
    return status


@app.get("/api/tasks")
async def list_tasks():
    """列出所有训练任务"""
    return {"tasks": get_all_tasks()}


@app.post("/api/adain-upload-style")
async def adain_upload_style(file: UploadFile = File(...)):
    """
    AdaIN 模式：上传自定义风格图
    返回风格图存储 ID，供 WebSocket 连接使用
    """
    if not file.content_type or not file.content_type.startswith("image/"):
        return JSONResponse({"error": "Please upload an image file"}, status_code=400)

    style_id = uuid.uuid4().hex[:12]
    uploads_dir = Path(__file__).parent / "uploads"
    uploads_dir.mkdir(exist_ok=True)
    style_path = uploads_dir / f"adain_style_{style_id}.jpg"

    content = await file.read()
    with open(style_path, "wb") as f:
        f.write(content)

    # 验证
    from PIL import Image
    try:
        img = Image.open(style_path)
        img.verify()
    except Exception:
        style_path.unlink(missing_ok=True)
        return JSONResponse({"error": "Invalid image file"}, status_code=400)

    return {
        "style_id": style_id,
        "style_path": str(style_path.absolute()),
    }


# ==================== WebSocket 实时风格迁移 ====================

@app.websocket("/ws/style-transfer")
async def websocket_style_transfer(websocket: WebSocket):
    """
    WebSocket 视频帧流风格迁移
    
    连接参数 (query params):
        mode: "adain" 或 "mobilestyle"
        model_id: MobileStyleNet 模式的模型 ID
        style_path: AdaIN 模式自定义风格图路径
        alpha: AdaIN 风格强度 (0~1, 默认1.0)
        resolution: 处理分辨率 (默认256)
    
    协议:
        客户端 -> 服务端: Binary (JPEG bytes) 或 Text (JSON 控制消息)
        服务端 -> 客户端: Binary (JPEG bytes of stylized frame)
    """
    await websocket.accept()

    # 解析参数
    mode = websocket.query_params.get("mode", "adain")
    model_id = websocket.query_params.get("model_id", None)
    style_path = websocket.query_params.get("style_path", None)
    alpha = float(websocket.query_params.get("alpha", 1.0))
    resolution = int(websocket.query_params.get("resolution", 256))

    print(f"WebSocket connected: mode={mode}, model_id={model_id}, resolution={resolution}")

    await handle_style_stream(
        websocket,
        mode=mode,
        model_id=model_id,
        style_path=style_path,
        alpha=alpha,
        resolution=resolution,
    )


# ==================== 单张图片推理（调试用） ====================

@app.post("/api/inference/single")
async def single_image_inference(
    content_image: UploadFile = File(...),
    mode: str = Form("adain"),
    model_id: str = Form(None),
    style_path: str = Form(None),
    alpha: float = Form(1.0),
    resolution: int = Form(256),
):
    """
    单张图片推理（非实时，用于调试和测试）
    返回 JPEG 图片
    """
    import cv2
    import numpy as np
    from stream_handler import handle_style_stream as _  # not used, we do it directly

    device = 'cuda' if cv2.cuda.getCudaEnabledDeviceCount() > 0 else 'cpu'

    # 读取上传的内容图
    content_bytes = await content_image.read()
    nparr = np.frombuffer(content_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        return JSONResponse({"error": "Invalid image"}, status_code=400)

    # 缩放
    h, w = frame.shape[:2]
    if resolution > 0:
        if w < h:
            new_w, new_h = resolution, int(h * resolution / w)
        else:
            new_h, new_w = resolution, int(w * resolution / h)
        frame = cv2.resize(frame, (new_w, new_h))

    # 推理
    if mode == "adain":
        try:
            adain_service.initialize(device)
        except FileNotFoundError as e:
            return JSONResponse({"error": str(e)}, status_code=500)

        if not style_path or not Path(style_path).exists():
            return JSONResponse({"error": "style_path required for AdaIN mode"}, status_code=400)

        style_tensor = adain_service.load_style_image(style_path, target_size=resolution)
        style_features = adain_service.extract_style_features(style_tensor)
        result = adain_service.process_frame_numpy(frame, style_features, alpha)

    elif mode == "mobilestyle":
        if not model_id:
            return JSONResponse({"error": "model_id required for MobileStyle mode"}, status_code=400)
        mp = get_model_path(model_id)
        if not mp:
            return JSONResponse({"error": f"Model not found: {model_id}"}, status_code=404)
        from mobilestyle_service import mobilestyle_service
        result = mobilestyle_service.process_frame_numpy(model_id, str(mp), frame)

    else:
        return JSONResponse({"error": f"Unknown mode: {mode}"}, status_code=400)

    # 编码返回
    _, encoded = cv2.imencode('.jpg', result, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return JSONResponse({
        "image_base64": encoded.tobytes().hex(),
    })


# ==================== 启动入口 ====================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Neural Style Transfer Backend")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind")
    args = parser.parse_args()

    print(f"Starting server on {args.host}:{args.port}")
    print(f"All clients on LAN can connect to this server")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")