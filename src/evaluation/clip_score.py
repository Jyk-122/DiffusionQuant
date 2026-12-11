"""英文提示词与现成图像的 CLIP 余弦相似度。"""
from statistics import fmean

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from src.artifacts import write_jsonl


@torch.inference_mode()
def score_prompts(rows, model_dir, device, out):
    model = CLIPModel.from_pretrained(model_dir, local_files_only=True).eval().to(device)
    processor = CLIPProcessor.from_pretrained(model_dir, local_files_only=True)
    limit = model.config.text_config.max_position_embeddings
    scores = []
    for row in rows:
        tokens = processor.tokenizer(row["prompt"], verbose=False)["input_ids"]
        with Image.open(row["image_path"]) as image:
            inputs = processor(text=[row["prompt"]], images=image.convert("RGB"), return_tensors="pt",
                               truncation=True, max_length=limit)
        outputs = model(**inputs.to(device))
        cosine = (outputs.image_embeds[0] * outputs.text_embeds[0]).sum().item()
        scores.append({"id": row["id"], "cosine": cosine, "truncated": len(tokens) > limit})
    write_jsonl(out / "clip.jsonl", scores)
    return {"model": str(model_dir.resolve()), "images": len(scores), "mean_cosine": fmean(s["cosine"] for s in scores),
            "max_tokens": limit, "truncated_prompts": sum(s["truncated"] for s in scores)}
