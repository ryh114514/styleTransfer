"""
WebSocket 视频帧流处理器
接收移动端发来的帧，调用 AdaIN / MobileStyleNet 执行推理，返回风格化结果
"""
import io
import json
import time
import struct
import asyncio
from collections import deque
import numpy as np
import cv2
from pathlib import Path

from adain_service import adain_service
from mobilestyle_service import mobilestyle_service
from preset_manager import get_model_path, get_all_models

# ==================== 帧缓冲配置 ====================
# 推理帧缓冲大小：保留最新 N 帧，之前积压的帧直接丢弃
# 值越大延迟越高但画面更流畅，值越小实时性越好但可能跳帧
# 推荐范围：1~5
FRAME_BUFFER_SIZE = 3


async def handle_style_stream(websocket, mode: str, model_id: str = None,
                               style_path: str = None, alpha: float = 1.0,
                               resolution: int = 256):
    """
    处理 WebSocket 视频帧流
    
    参数:
        websocket: WebSocket 连接
        mode: "adain" 或 "mobilestyle"
        model_id: MobileStyleNet 模式下的模型 ID
        style_path: AdaIN 模式下的风格图路径（如果是文件系统路径）
        alpha: AdaIN 风格强度 (0~1)
        resolution: 处理分辨率（帧缩放到的短边尺寸）
    """
    device = 'cuda' if cv2.cuda.getCudaEnabledDeviceCount() > 0 else 'cpu'

    # ============ AdaIN 模式初始化 ============
    style_features = None
    if mode == "adain":
        try:
            adain_service.initialize(device)
        except FileNotFoundError as e:
            await websocket.send_json({"type": "error", "message": str(e)})
            return

        if style_path and Path(style_path).exists():
            style_tensor = adain_service.load_style_image(style_path, target_size=resolution)
        else:
            await websocket.send_json({"type": "error", "message": "AdAIN mode requires valid style_path"})
            return

        style_features = adain_service.extract_style_features(style_tensor)
        await websocket.send_json({
            "type": "ready",
            "mode": "adain",
            "resolution": resolution,
            "alpha": alpha,
        })
        print(f"AdaIN stream ready, style_features shape: {style_features.shape}")

    # ============ MobileStyleNet 模式初始化 ============
    elif mode == "mobilestyle":
        if not model_id:
            await websocket.send_json({"type": "error", "message": "MobileStyle mode requires model_id"})
            return

        model_path = get_model_path(model_id)
        if not model_path:
            available = [m["id"] for m in get_all_models()]
            await websocket.send_json({
                "type": "error",
                "message": f"Model '{model_id}' not found. Available: {available}"
            })
            return

        try:
            mobilestyle_service.load_model(model_id, str(model_path), device)
        except Exception as e:
            await websocket.send_json({"type": "error", "message": f"Failed to load model: {e}"})
            return

        await websocket.send_json({
            "type": "ready",
            "mode": "mobilestyle",
            "model_id": model_id,
            "resolution": resolution,
        })
        print(f"MobileStyleNet stream ready, model: {model_id}")

    else:
        await websocket.send_json({"type": "error", "message": f"Unknown mode: {mode}"})
        return

    # ============ 帧处理循环（帧缓冲：保留最新 N 帧，之前积压的丢弃）============
    frame_count = 0
    fps_timer = time.time()
    fps_counter = 0
    dropped_count = 0

    # 帧缓冲队列：接收协程写入，主循环取出
    frame_buffer: deque[bytes] = deque(maxlen=FRAME_BUFFER_SIZE)
    frame_buffer_lock = asyncio.Lock()
    _stop_receiver = False

    async def receiver():
        nonlocal _stop_receiver
        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    _stop_receiver = True
                    return
                if "bytes" in message:
                    async with frame_buffer_lock:
                        # deque 满时自动丢弃最旧的帧
                        frame_buffer.append(message["bytes"])
                elif "text" in message:
                    try:
                        control = json.loads(message["text"])
                        if control.get("type") == "set_alpha" and mode == "adain":
                            nonlocal alpha
                            alpha = float(control.get("alpha", 1.0))
                        elif control.get("type") == "set_resolution":
                            nonlocal resolution
                            resolution = int(control.get("resolution", 256))
                    except (json.JSONDecodeError, ValueError):
                        pass
        except Exception:
            _stop_receiver = True

    recv_task = asyncio.ensure_future(receiver())

    try:
        while not _stop_receiver:
            # 等待收到至少一帧
            async with frame_buffer_lock:
                has_frame = len(frame_buffer) > 0
            while not has_frame and not _stop_receiver:
                await asyncio.sleep(0.01)
                async with frame_buffer_lock:
                    has_frame = len(frame_buffer) > 0

            if _stop_receiver:
                break

            # 取最新帧，丢弃缓冲区中的旧帧
            async with frame_buffer_lock:
                # 统计丢弃数：缓冲区中除了最新帧以外的帧
                if len(frame_buffer) > 1:
                    dropped_count += len(frame_buffer) - 1
                frame_bytes = frame_buffer[-1] if frame_buffer else None
                frame_buffer.clear()

            if frame_bytes is None:
                continue

            # JPEG 解码
            try:
                nparr = np.frombuffer(frame_bytes, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if frame is None:
                    continue
            except Exception:
                continue

            # 缩放到目标分辨率
            h, w = frame.shape[:2]
            if resolution and resolution > 0:
                if w < h:
                    new_w = resolution
                    new_h = int(h * resolution / w)
                else:
                    new_h = resolution
                    new_w = int(w * resolution / h)
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

            # 推理
            try:
                if mode == "adain":
                    result = adain_service.process_frame_numpy(frame, style_features, alpha)
                else:
                    result = mobilestyle_service.process_frame_numpy(model_id, str(model_path), frame)
            except Exception as e:
                await websocket.send_json({"type": "error", "message": f"Inference error: {e}"})
                continue

            # JPEG 编码结果
            _, encoded = cv2.imencode('.jpg', result, [cv2.IMWRITE_JPEG_QUALITY, 85])
            result_bytes = encoded.tobytes()

            # 发送结果帧
            await websocket.send_bytes(result_bytes)

            # FPS 统计
            frame_count += 1
            fps_counter += 1

            if time.time() - fps_timer >= 5.0:
                fps = fps_counter / (time.time() - fps_timer)
                print(f"[{mode}] Processed {frame_count} frames, {fps:.1f} FPS, dropped {dropped_count}")
                fps_timer = time.time()
                fps_counter = 0
                dropped_count = 0

    except Exception as e:
        print(f"Stream error: {e}")
    finally:
        _stop_receiver = True
        recv_task.cancel()
        try:
            await recv_task
        except asyncio.CancelledError:
            pass
        print(f"[{mode}] Stream ended after {frame_count} frames")
        if mode == "mobilestyle" and model_id:
            mobilestyle_service.unload_model(model_id)
