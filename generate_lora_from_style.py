"""
使用 Qwen-Image-i2L 模型从风格图片生成 LoRA (.safetensors)

用法:
    python generate_lora_from_style.py <风格图片路径1> [风格图片路径2 ...]

示例:
    python generate_lora_from_style.py images/monet.jpg
    python generate_lora_from_style.py images/monet.jpg images/stone_style.jpg

分阶段模式（推荐 8GB 显存）:
    # 阶段1: 编码图片，保存中间结果（加载 SigLIP2 + DINOv3）
    python generate_lora_from_style.py images/monet.jpg --stage encode --save_emb cache/
    # 阶段2: 解码生成 LoRA（加载 i2L 解码器）
    python generate_lora_from_style.py images/monet.jpg --stage decode --load_emb cache/
"""

import os
import sys
import argparse
import pickle
import torch
from PIL import Image
from safetensors.torch import save_file
from diffsynth.pipelines.qwen_image import (
    QwenImagePipeline, ModelConfig,
    QwenImageUnit_Image2LoRAEncode, QwenImageUnit_Image2LoRADecode
)


def load_pipeline(device="cuda", torch_dtype=torch.bfloat16, vram_limit=None):
    """加载 Qwen-Image-i2L 管线

    Args:
        vram_limit: 显存上限（GB），超过时自动将部分层 offload 到 CPU。
                    8GB 显存建议设为 7.0
    """
    print("正在加载 Qwen-Image-i2L 管线...")
    print("  模型: SigLIP2-G384, DINOv3-7B, Qwen-Image-i2L-Style")
    print("  首次运行会自动从 Hugging Face 下载权重（约 18-20GB）\n")
    if vram_limit:
        print(f"  显存限制: {vram_limit} GB（超出自动 offload 到 CPU）\n")

    pipe = QwenImagePipeline.from_pretrained(
        torch_dtype=torch_dtype,
        device=device,
        vram_limit=vram_limit,
        model_configs=[
            ModelConfig(
                model_id="DiffSynth-Studio/General-Image-Encoders",
                origin_file_pattern="SigLIP2-G384/model.safetensors",
            ),
            ModelConfig(
                model_id="DiffSynth-Studio/General-Image-Encoders",
                origin_file_pattern="DINOv3-7B/model.safetensors",
            ),
            ModelConfig(
                model_id="DiffSynth-Studio/Qwen-Image-i2L",
                origin_file_pattern="Qwen-Image-i2L-Style.safetensors",
            ),
        ],
        processor_config=ModelConfig(
            model_id="Qwen/Qwen-Image-Edit",
            origin_file_pattern="processor/",
        ),
    )
    return pipe


def load_images(image_paths):
    """加载图片，返回 (images, valid_paths)"""
    images = []
    valid_paths = []
    for path in image_paths:
        if not os.path.isfile(path):
            print(f"⚠ 文件不存在，跳过: {path}")
            continue
        try:
            img = Image.open(path).convert("RGB")
            images.append(img)
            valid_paths.append(path)
            print(f"  已加载: {path} ({img.size})")
        except Exception as e:
            print(f"⚠ 无法加载图片 {path}: {e}")
    return images, valid_paths


def stage_encode(pipe, image_paths, save_emb_dir):
    """阶段1: 编码图片，保存 embedding 到磁盘"""
    images, valid_paths = load_images(image_paths)
    if not images:
        print("❌ 没有有效的图片可处理")
        return False

    print(f"\n[阶段1/2] 正在编码图片（SigLIP2 + DINOv3）...")
    with torch.no_grad():
        encode_unit = QwenImageUnit_Image2LoRAEncode()
        embs = encode_unit.process(pipe, image2lora_images=images)

    # 保存 embedding 到磁盘（仅几 MB）
    os.makedirs(save_emb_dir, exist_ok=True)
    for i, img_path in enumerate(valid_paths):
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        emb_data = {
            "image2lora_x": embs["image2lora_x"][i:i+1].cpu(),
        }
        if embs.get("image2lora_residual") is not None:
            emb_data["image2lora_residual"] = embs["image2lora_residual"][i:i+1].cpu()
        if embs.get("image2lora_residual_highres") is not None:
            emb_data["image2lora_residual_highres"] = embs["image2lora_residual_highres"][i:i+1].cpu()

        emb_path = os.path.join(save_emb_dir, f"{base_name}.emb.pkl")
        with open(emb_path, "wb") as f:
            pickle.dump(emb_data, f)
        print(f"  ✅ Embedding 已保存: {emb_path}")

    print("  [阶段1/2] 编码完成！现在可以运行 --stage decode 生成 LoRA\n")
    return True


def stage_decode(pipe, image_paths, load_emb_dir):
    """阶段2: 从 embedding 解码生成 LoRA"""
    images, valid_paths = load_images(image_paths)
    if not images:
        print("❌ 没有有效的图片可处理")
        return

    print(f"\n[阶段2/2] 正在解码生成 LoRA...")
    with torch.no_grad():
        decode_unit = QwenImageUnit_Image2LoRADecode()
        for i, img_path in enumerate(valid_paths):
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            emb_path = os.path.join(load_emb_dir, f"{base_name}.emb.pkl")

            if not os.path.isfile(emb_path):
                print(f"⚠ 找不到 embedding 文件: {emb_path}，请先运行 --stage encode")
                continue

            with open(emb_path, "rb") as f:
                emb_data = pickle.load(f)

            # 将 embedding 移到 GPU
            for k in emb_data:
                emb_data[k] = emb_data[k].to(device=pipe.device, dtype=pipe.torch_dtype)

            result = decode_unit.process(pipe, **emb_data)
            lora = result["lora"]

            # 保存 LoRA（与图片同名）
            out_path = os.path.splitext(img_path)[0] + ".safetensors"
            save_file(lora, out_path)
            print(f"  ✅ LoRA 已保存: {out_path}")

    print("  [阶段2/2] 完成！\n")


def stage_all(pipe, image_paths):
    """完整流程（不分阶段，所有模型同时加载，依赖 vram_limit 省显存）"""
    images, valid_paths = load_images(image_paths)
    if not images:
        print("❌ 没有有效的图片可处理")
        return

    print(f"\n正在生成 LoRA（共 {len(images)} 张图片）...")
    with torch.no_grad():
        embs = QwenImageUnit_Image2LoRAEncode().process(
            pipe, image2lora_images=images
        )
        result = QwenImageUnit_Image2LoRADecode().process(pipe, **embs)
        lora = result["lora"]

    # 保存 LoRA
    for i, img_path in enumerate(valid_paths):
        out_path = os.path.splitext(img_path)[0] + ".safetensors"
        if len(valid_paths) == 1:
            save_file(lora, out_path)
        else:
            save_file(lora[i], out_path)
        print(f"  ✅ LoRA 已保存: {out_path}")

    print("\n完成！")


def main():
    parser = argparse.ArgumentParser(
        description="使用 Qwen-Image-i2L 从风格图片生成 LoRA"
    )
    parser.add_argument(
        "images",
        nargs="+",
        help="风格图片路径（支持多张）",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="运行设备 (默认: cuda)",
    )
    parser.add_argument(
        "--stage",
        choices=["all", "encode", "decode"],
        default="all",
        help="运行阶段: all=完整流程, encode=仅编码, decode=仅解码（需配合 --load_emb）",
    )
    parser.add_argument(
        "--save_emb",
        default=None,
        help="编码阶段保存 embedding 的目录（用于分阶段运行）",
    )
    parser.add_argument(
        "--load_emb",
        default=None,
        help="解码阶段加载 embedding 的目录",
    )
    parser.add_argument(
        "--vram_limit",
        type=float,
        default=None,
        help="显存上限（GB），超出自动 offload 到 CPU。8GB 显存建议设为 7.0",
    )
    args = parser.parse_args()

    if args.stage == "encode":
        if not args.save_emb:
            print("❌ encode 阶段需要指定 --save_emb 目录")
            sys.exit(1)
        pipe = load_pipeline(device=args.device, vram_limit=args.vram_limit)
        stage_encode(pipe, args.images, args.save_emb)

    elif args.stage == "decode":
        if not args.load_emb:
            print("❌ decode 阶段需要指定 --load_emb 目录")
            sys.exit(1)
        pipe = load_pipeline(device=args.device, vram_limit=args.vram_limit)
        stage_decode(pipe, args.images, args.load_emb)

    else:
        pipe = load_pipeline(device=args.device, vram_limit=args.vram_limit)
        stage_all(pipe, args.images)


if __name__ == "__main__":
    main()
