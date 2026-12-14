"""按子集配额运行 Qwen-Image-2.1-Turbo 浮点或量化模拟推理。"""
import argparse
import json
from datetime import datetime
from itertools import count
from pathlib import Path

from src.benchmarks import SUBSETS, read_quotas, select_samples
from src.inference.quant_config import add_quantization_args, quantization_config
from src.utils import fingerprint, write_json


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
    add_quantization_args(parser, weight_files=True)
    args = parser.parse_args(argv)
    try:
        args.quantization = quantization_config(args)
    except (ValueError, FileNotFoundError) as error:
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
    from src.inference.diffusers_runner import generate, inference_sigmas, load_pipeline
    model_config = read_model_config(Path(args.model).expanduser().resolve())
    checkpoint_sigmas = model_config["files"]["model_index.json"].get("sample_sigmas")
    args.sigmas = inference_sigmas(checkpoint_sigmas, args.num_inference_steps)
    pipe, sampling = load_pipeline(args) if samples else (None, {})
    sampling["sample_sigmas"] = args.sigmas
    args.run_dir = create_run_dir(args.run_dir)
    print(f"本次运行目录 {args.run_dir}", flush=True)
    write_json(args.run_dir / "model_config.json", model_config)
    # 量化是实验变量，不进入配对评测共用的 sampling_id。
    config = {
        **sampling, "device": args.device, "dtype": args.dtype, "resolution": args.resolution,
        "num_inference_steps": args.num_inference_steps, "sample_seed": args.sample_seed, "seeds": args.seeds,
        "quotas": quotas, "data_dir": str(args.data_dir), "shared_dir": str(args.shared_dir),
        "mode": args.mode, "quantization": args.quantization,
    }
    config_path = args.run_dir / "inference_config.json"
    write_json(config_path, config)
    calls = generate(pipe, samples, args, fingerprint(sampling))
    if args.quantization["activation"]:
        args.quantization["activation_calls"] = calls
        write_json(config_path, config)


if __name__ == "__main__":
    main()
