"""PhyCo-inspired VLM physics evaluation for matched generated-video pairs.

This is deliberately separate from Physics-IQ: Physics-IQ is an I2V future-frame
benchmark, whereas the current experiment is T2V.  Qwen2.5-VL is used as the
physics-feedback model, mirroring PhyCo's VLM-feedback stage.  Scores are
structured, reproducible (greedy decoding), and retained per video.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
from PIL import Image, ImageDraw


METHODS = ("ground_truth", "base", "lora")


def contact_sheet(video: Path, frames: int = 8) -> Image.Image:
    cap = cv2.VideoCapture(str(video))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if count < 1:
        raise ValueError(f"Cannot decode {video}")
    indices = [round(i * (count - 1) / (frames - 1)) for i in range(frames)]
    tiles = []
    for index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"Cannot read frame {index} from {video}")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb).resize((224, 128))
        ImageDraw.Draw(image).rectangle((0, 0, 46, 17), fill=(0, 0, 0))
        ImageDraw.Draw(image).text((3, 2), f"t={index}", fill=(255, 255, 255))
        tiles.append(image)
    cap.release()
    sheet = Image.new("RGB", (224 * 4, 128 * 2), "black")
    for i, image in enumerate(tiles):
        sheet.paste(image, ((i % 4) * 224, (i // 4) * 128))
    return sheet


def judge_prompt(action: str) -> str:
    return f"""You are a strict physics evaluator. The image is an 8-frame contact sheet in time order (left-to-right, then top-to-bottom) of a generated video. Expected event: a rigid ball falls under gravity, hits a flat platform, and bounces upward. The evaluation category is {action}.

Score only visible evidence. Return JSON only, with integers 0 or 1 for: ball_identity (one consistent ball), descent (ball moves downward before impact), contact (visible platform contact), rebound (moves upward after contact), and an integer physics_score equal to their sum. Add a rationale of at most 12 words. Do not use markdown."""


def parse_answer(answer: str) -> dict:
    match = re.search(r"\{.*\}", answer, flags=re.S)
    if not match:
        return {"status": "unparseable", "raw_answer": answer}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"status": "unparseable", "raw_answer": answer}
    fields = ("ball_identity", "descent", "contact", "rebound")
    try:
        scores = {key: int(value[key]) for key in fields}
    except (KeyError, TypeError, ValueError):
        return {"status": "unparseable", "raw_answer": answer}
    if any(score not in (0, 1) for score in scores.values()):
        return {"status": "unparseable", "raw_answer": answer}
    return {"status": "ok", **scores, "physics_score": sum(scores.values()), "rationale": str(value.get("rationale", "")), "raw_answer": answer}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate held-out Base/LoRA pairs with Qwen2.5-VL.")
    parser.add_argument("--input-root", type=Path, default=Path("video_physical/results/heldout_base_vs_lora"))
    parser.add_argument("--output", type=Path, default=Path("video_physical/results/phyco_vlm_evaluation.jsonl"))
    parser.add_argument("--model-dir", type=Path, default=Path("/home/vault/v123be/v123be36/sceneweaver_models/Qwen2.5-VL-7B-Instruct"))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    args = parser.parse_args()

    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16, device_map="auto")
    processor = AutoProcessor.from_pretrained(args.model_dir)
    rows = []
    for comparison in sorted(args.input_root.rglob("comparison.json")):
        meta = json.loads(comparison.read_text())
        for method in args.methods:
            path = Path(meta["ground_truth"]) if method == "ground_truth" else comparison.parent / f"{method}.mp4"
            if not path.is_file():
                rows.append({"sample_id": meta["sample_id"], "action": meta["action"], "method": method, "video": str(path), "status": "missing_video"})
                continue
            image = contact_sheet(path)
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": judge_prompt(meta["action"])}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=160, do_sample=False)
            answer = processor.batch_decode(generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
            rows.append({"sample_id": meta["sample_id"], "action": meta["action"], "method": method, "video": str(path), **parse_answer(answer)})
            print(json.dumps(rows[-1]), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    valid = [row for row in rows if row.get("status") == "ok"]
    summary = {"videos": len(rows), "valid": len(valid), "mean_physics_score": round(sum(row["physics_score"] for row in valid) / len(valid), 4) if valid else None, "output": str(args.output)}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
