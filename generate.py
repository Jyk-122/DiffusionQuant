"""按子集配额运行 Qwen-Image-2.1-Turbo 浮点或量化模拟推理。"""
import argparse
import json
import os
from datetime import datetime
from importlib.metadata import version
from itertools import count
from pathlib import Path

import torch
from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions
from filelock import FileLock
from PIL import Image
from safetensors.torch import load_file, save_file

from src.benchmarks import SUBSETS, read_quotas, select_samples
from src.inference.pipeline import inference_context, inference_sigmas, load_pipeline
from src.inference.quant_config import add_quantization_args, quantization_config
from src.utils import atomic_path, file_digest, fingerprint, write_json, write_jsonl


def create_run_dir(prefix):
    prefix = prefix.expanduser()
    parent = prefix.parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    stem = f"{prefix.name}_{datetime.now():%Y%m%d-%H-%M-%S}"
    for n in count(1):
        run = parent / (stem if n == 1 else f"{stem}-{n}")
        try:
            run.mkdir()
            return run
        except FileExistsError:
            continue


def read_model_config(model_dir):
    paths = [model_dir / "model_index.json", *sorted(model_dir.glob("*config.json")),
             *sorted(model_dir.glob("*/*config.json"))]
    files = {str(path.relative_to(model_dir)): json.loads(path.read_text(encoding="utf-8")) for path in paths}
    return {"source": str(model_dir), "files": files}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baseline", "quant"), help="默认按量化参数选择，baseline 强制关闭全部量化")
    parser.add_argument("--num-inference-steps", type=int, default=8, help="去噪步数，默认 8")
    parser.add_argument("--subsets", type=Path, default=Path("configs/subsets.json"), help="各基准的逐子集配额 JSON")
    parser.add_argument("--bench", nargs="+", choices=list(SUBSETS), help="本次要生成的基准")
    parser.add_argument("--data-dir", type=Path, default=Path("datasets"), help="本地评测集根目录，默认 datasets")
    parser.add_argument("--shared-dir", type=Path, default=Path("outputs/shared"))
    parser.add_argument("--run-dir", type=Path,
                        help="输出目录前缀，例如 outputs/runs/baseline，运行时自动追加时间戳")
    parser.add_argument("--sample-seed", type=int, default=42, help="仅控制子集内抽样")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="每条样本的生成种子列表")
    parser.add_argument("--model", default="/models/Qwen-Image-2.1-Turbo", help="本地 Diffusers 模型目录")
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--device", default="cuda", help="推理设备，默认 cuda，可指定 cuda:0 等卡号")
    parser.add_argument("--resolution", type=int, default=1024, help="32 的正整数倍，编辑随原图宽高比")
    add_quantization_args(parser)
    args = parser.parse_args(argv)
    try:
        args.quantization = quantization_config(args)
    except ValueError as error:
        parser.error(str(error))
    args.mode = "quant" if any(args.quantization.values()) else "baseline"
    if args.run_dir is None:
        args.run_dir = Path("outputs/runs") / args.mode
    if args.num_inference_steps < 1:
        parser.error("num_inference_steps 必须是正整数")
    if args.resolution <= 0 or args.resolution % 32 or len(args.seeds) != len(set(args.seeds)):
        parser.error("resolution 必须是 32 的正整数倍，seeds 不可重复")
    if args.run_dir.name in {"", ".."}:
        parser.error("--run-dir 的最后一级需要是方法名，例如 outputs/runs/baseline")
    return args


def sampling_config(pipe, args):
    path = args.model
    processor_files = sorted(p for p in (path / "processor").rglob("*") if p.is_file())
    return {
        "processor": fingerprint([(str(p.relative_to(path)), file_digest(p)) for p in processor_files]),
        "dtype": args.dtype, "resolution": args.resolution,
        "pipeline": type(pipe).__name__, "scheduler": dict(pipe.scheduler.config),
        "true_cfg_scale": 1.0, "kv_cache": True,
        "precision": "fp32_norm_math_sdpa", "device_type": torch.device(args.device).type,
        "torch": str(torch.__version__), "diffusers": version("diffusers"), "transformers": version("transformers"),
    }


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


def generate_samples(pipe, samples, args, sampling_id):
    for component, config in args.quantization["activation"].items():
        if config["module_type"] == "Conv2d":
            print(f"{component} 激活 QDQ，按层配置 {len(config['layers'])} 个 Conv2d", flush=True)
        else:
            print(f"{component} 激活 QDQ {config['format']} 分块 {config['block_shape']}", flush=True)
    rows = []
    with inference_context():
        for i, sample in enumerate(samples, 1):
            print(f"[{i}/{len(samples)}] {sample['bench']}/{sample['subset']} {sample['source_id']}", flush=True)
            rows.extend(generate_sample(pipe, sample, args, sampling_id))
    return rows


def main(argv=None):
    args = parse_args(argv)
    quotas = read_quotas(args.subsets)
    if args.bench:
        missing = set(args.bench) - quotas.keys()
        if missing:
            raise SystemExit(f"配额文件中没有所选基准 {', '.join(sorted(missing))}")
        quotas = {bench: quotas[bench] for bench in args.bench}
    args.data_dir = args.data_dir.resolve()
    args.shared_dir = args.shared_dir.resolve()
    samples = select_samples(quotas, args.data_dir, args.shared_dir, args.sample_seed)
    args.model = Path(args.model).expanduser().resolve()
    model_config = read_model_config(args.model)
    checkpoint_sigmas = model_config["files"]["model_index.json"].get("sample_sigmas")
    args.sigmas = inference_sigmas(checkpoint_sigmas, args.num_inference_steps)

    # 空配额仍写出运行记录，跳过模型加载。
    quant = args.quantization
    pipe = load_pipeline(args.model, quant, device=args.device, dtype=args.dtype) if samples else None
    sampling = sampling_config(pipe, args) if samples else {}
    sampling["sample_sigmas"] = args.sigmas
    args.run_dir = create_run_dir(args.run_dir)
    print(f"本次运行目录 {args.run_dir}", flush=True)
    write_json(args.run_dir / "model_config.json", model_config)
    # 量化是实验变量，不进入配对评测共用的 sampling_id。
    sampling_id = fingerprint(sampling)
    config = {
        **sampling, "device": args.device, "dtype": args.dtype, "resolution": args.resolution,
        "num_inference_steps": args.num_inference_steps, "sample_seed": args.sample_seed, "seeds": args.seeds,
        "quotas": quotas, "data_dir": str(args.data_dir), "shared_dir": str(args.shared_dir),
        "mode": args.mode, "quantization": quant,
    }
    config_path = args.run_dir / "inference_config.json"
    write_json(config_path, config)

    rows = generate_samples(pipe, samples, args, sampling_id) if samples else []
    if quant["activation"]:
        calls = quant.setdefault("activation_calls", {})
        for component in quant["activation"]:
            if component == "text_encoder.model.visual" and not any("source_image_path" in s for s in samples):
                print("纯文生图未调用视觉分支")
                continue
            counts = [n for name, n in calls.items() if name.startswith(component + ".")]
            print(f"{component} 激活 QDQ 命中 {sum(n > 0 for n in counts)}/{len(counts)} 层，共 {sum(counts)} 次")
            if counts and not any(counts):
                raise RuntimeError(f"{component} 未执行任何激活 QDQ，请检查前向路径")
        write_json(config_path, config)

    manifest = args.run_dir / "samples.jsonl"
    write_jsonl(manifest, rows)
    print(f"{manifest}  共 {len(rows)} 张")


if __name__ == "__main__":
    main()
