"""Qwen-Image-2.1-Turbo 浮点与量化模拟推理。共用目录只缓存随机噪声与编辑原图。"""
import os
from functools import wraps
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from diffusers import QwenImage21Pipeline
from diffusers.models.attention_dispatch import attention_backend
from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions
from filelock import FileLock
from PIL import Image
from safetensors.torch import load_file, save_file

from src.inference.quant_activation import use_activation_qdq
from src.inference.quant_weight import apply_weight_qdq, load_quantized_weights
from src.utils import atomic_path, file_digest, fingerprint, write_jsonl


def inference_sigmas(checkpoint_sigmas, num_steps):
    """沿 checkpoint 的步序做线性插值，最后的 0 由调度器追加。"""
    curve = [*(checkpoint_sigmas or [1.0]), 0.0]
    positions = np.linspace(0, len(curve) - 1, num_steps, endpoint=False)
    return np.interp(positions, range(len(curve)), curve).tolist()


def fp32_norm_forward(forward):
    @wraps(forward)
    def normalize(x, *args, **kwargs):
        return forward(x.float(), *args, **kwargs).to(x.dtype)
    return normalize


def load_pipeline(args):
    path = Path(args.model).expanduser().resolve(strict=True)
    pipe = QwenImage21Pipeline.from_pretrained(path, dtype=getattr(torch, args.dtype), local_files_only=True)
    quant = args.quantization
    if quant["weight_paths"]:
        quant["loaded_weights"] = load_quantized_weights(pipe, quant["weight_paths"])
    pipe.text_encoder.set_attn_implementation("sdpa")
    for component in (pipe.transformer, pipe.text_encoder, pipe.vae):
        component.eval()
        for layer in component.modules():
            # 只处理单输入、返回归一化张量的层，保留 AdaLayerNorm 的调制和线性层。
            if isinstance(layer, (torch.nn.LayerNorm, torch.nn.GroupNorm, torch.nn.RMSNorm)) or type(layer).__name__ in {
                "RMSNorm", "QwenImage21ZeroCenterRMSNorm", "Qwen3VLTextRMSNorm", "QwenImage21RMS_norm",
            }:
                layer.float()
                layer.forward = fp32_norm_forward(layer.forward)
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pipe.to(args.device)
    if quant["weights"]:
        quant["weight_keys"] = apply_weight_qdq(pipe, quant["weights"])
    processor_files = sorted(p for p in (path / "processor").rglob("*") if p.is_file())
    sampling = {
        "processor": fingerprint([(str(p.relative_to(path)), file_digest(p)) for p in processor_files]),
        "dtype": args.dtype, "resolution": args.resolution,
        "pipeline": type(pipe).__name__, "scheduler": dict(pipe.scheduler.config),
        "true_cfg_scale": 1.0, "kv_cache": True,
        "precision": "fp32_norm_math_sdpa", "device_type": torch.device(args.device).type,
        "torch": str(torch.__version__), "diffusers": version("diffusers"), "transformers": version("transformers"),
    }
    return pipe, sampling


def shared_noise(pipe, directory, sample_id, seed, height, width):
    channels = pipe.transformer.config.in_channels
    scale = pipe.vae_scale_factor
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{sample_id}-{height}x{width}-c{channels}-s{scale}.safetensors"
    with FileLock(str(directory / ".prepare.lock")):
        if path.is_file():
            latents = load_file(str(path), device="cpu")["latents"]
        else:
            generator = torch.Generator(device="cpu").manual_seed(seed)
            latents, _ = pipe.prepare_latents(None, 1, channels, height, width, torch.float32,
                                              torch.device("cpu"), generator)
            latents = latents.contiguous()
            with atomic_path(path) as temp:
                save_file({"latents": latents}, str(temp))
    expected = (1, (height // scale) * (width // scale), channels)
    if tuple(latents.shape) != expected or latents.dtype != torch.float32:
        raise ValueError(f"公共噪声形状或 dtype 不匹配: {path}，预期 {expected} float32")
    return path, latents


def generate_sample(pipe, sample, args, sampling_id):
    run = args.run_dir
    bench = sample["bench"]
    noise_dir = args.shared_dir / bench / "noise"
    image = None
    width = height = args.resolution
    if "source_image_path" in sample:
        source_path = sample["source_image_path"]
        with Image.open(source_path) as source:
            image = source.convert("RGB")
        width, height, _ = calculate_dimensions(args.resolution ** 2, image.width / image.height)
        sample = dict(sample, source_image_path=os.path.relpath(source_path, run))

    for seed in args.seeds:
        sample_id = fingerprint([bench, sample["subset"], sample["source_id"], seed])[:24]
        noise_seed = int(sample_id[:16], 16) % (2**63)
        noise_path, latents = shared_noise(pipe, noise_dir, sample_id, noise_seed, height, width)
        result = pipe(prompt=sample["prompt"], image=image, width=width, height=height,
                      output_resolution=args.resolution, latents=latents,
                      generator=torch.Generator("cpu").manual_seed(noise_seed),
                      true_cfg_scale=1.0, num_inference_steps=args.num_inference_steps,
                      sigmas=args.sigmas, use_kv_cache=True).images[0]
        image_path = f"images/{bench}/{sample_id}.png"
        with atomic_path(run / image_path) as temp:
            result.save(temp, format="PNG")
        yield dict(sample, id=sample_id, seed=seed, noise_seed=noise_seed, width=width, height=height,
                   noise_path=os.path.relpath(noise_path, run), noise_sha256=file_digest(noise_path),
                   sampling_id=sampling_id, image_path=image_path)


@torch.inference_mode()
def generate(pipe, samples, args, sampling_id):
    rows = []
    activation = args.quantization["activation"] if samples else {}
    with (
        attention_backend("native"),
        torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH),
        use_activation_qdq(pipe, activation) as calls,
    ):
        for component, config in activation.items():
            print(f"{component} 激活 QDQ {config['format']} 分块 {config['block_shape']}", flush=True)
        for i, sample in enumerate(samples, 1):
            print(f"[{i}/{len(samples)}] {sample['bench']}/{sample['subset']} {sample['source_id']}", flush=True)
            rows.extend(generate_sample(pipe, sample, args, sampling_id))
    for component in activation:
        counts = [n for name, n in calls.items() if name.startswith(component + ".")]
        print(f"{component} 激活 QDQ 命中 {sum(n > 0 for n in counts)}/{len(counts)} 层，共 {sum(counts)} 次")
        if not any(counts):
            raise RuntimeError(f"{component} 未执行任何激活 QDQ，请检查前向路径")
    manifest = args.run_dir / "samples.jsonl"
    write_jsonl(manifest, rows)
    print(f"{manifest}  共 {len(rows)} 张")
    return calls
