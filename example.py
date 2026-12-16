"""用一条提示词生成一张图，默认按 YAML 量化。"""
import argparse
from pathlib import Path

import torch

from src.inference.pipeline import inference_context, inference_sigmas, load_pipeline
from src.inference.quant_config import quantization_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default="/data3/jiangyikun/AIGC/models/Qwen-Image-2.1-Turbo")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mode", choices=("quant", "baseline"), default="quant")
    parser.add_argument("--quant-config", type=Path, default="configs/qwen_image_2_1_turbo.example.yaml")
    parser.add_argument("--prompt", default="一只戴着蓝色针织围巾的橘猫坐在木质窗台上，窗外是飘雪的松树林，"
                                           "金色晨光照亮猫的胡须。真实摄影，毛发细节清晰。")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--num-inference-steps", type=int, default=8)
    args = parser.parse_args()
    size = args.resolution
    if size <= 0 or size % 32 or args.num_inference_steps < 1:
        parser.error("分辨率须为 32 的正整数倍，步数须为正整数")

    quantization = quantization_config(args)
    pipe = load_pipeline(args.model, quantization, device=args.device)
    # 同一 seed 下，浮点和量化共用相同的 CPU FP32 初始噪声。
    generator = torch.Generator("cpu").manual_seed(args.seed)
    latents, _ = pipe.prepare_latents(None, 1, pipe.transformer.config.in_channels, size, size,
                                      torch.float32, torch.device("cpu"), generator)
    sigmas = inference_sigmas(pipe.config.sample_sigmas, args.num_inference_steps)
    with inference_context():
        image = pipe(prompt=args.prompt, width=size, height=size, output_resolution=size,
                     latents=latents, generator=generator, true_cfg_scale=1.0, use_kv_cache=True,
                     num_inference_steps=args.num_inference_steps, sigmas=sigmas).images[0]

    out = Path("outputs/example") / f"{args.mode}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)
    print(f"实际去噪 {pipe.num_timesteps} 步，图片 {out}")


if __name__ == "__main__":
    main()
