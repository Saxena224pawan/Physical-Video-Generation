"""Blinded criterion-level Qwen pilot for matched Base-vs-LoRA video pairs.

This is an automated *pilot*, not a replacement for the human protocol in
fine_grained_evaluation.md.  It keeps model identities out of Qwen prompts and
records both individual criterion ratings and an explicit pairwise preference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

CRITERIA = ("semantic_fidelity", "object_permanence", "precontact_trajectory", "contact_causality", "postcontact_response", "temporal_coherence")


def sheet(path: Path, samples: int = 12) -> Image.Image:
    cap = cv2.VideoCapture(str(path))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if count < 1:
        raise ValueError(f"Cannot decode {path}")
    tiles = []
    for index in [round(i * (count - 1) / (samples - 1)) for i in range(samples)]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"Cannot read frame {index} from {path}")
        tile = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((224, 128))
        draw = ImageDraw.Draw(tile)
        draw.rectangle((0, 0, 54, 18), fill="black")
        draw.text((3, 3), f"frame {index}", fill="white")
        tiles.append(tile)
    cap.release()
    result = Image.new("RGB", (224 * 4, 128 * 3), "black")
    for i, tile in enumerate(tiles):
        result.paste(tile, ((i % 4) * 224, (i // 4) * 128))
    return result


def parse_json(answer: str) -> dict:
    match = re.search(r"\{.*\}", answer, re.S)
    if not match:
        return {"status": "unparseable", "raw_answer": answer}
    try:
        return {"status": "ok", **json.loads(match.group(0)), "raw_answer": answer}
    except json.JSONDecodeError:
        return {"status": "unparseable", "raw_answer": answer}


def individual_prompt(caption: str) -> str:
    keys = ", ".join(CRITERIA)
    return f"""Audit the 12 ordered frames of one generated video against this caption: {caption!r}.
Score visible evidence only; do not assume an event happened merely because the caption says so. Use 1=strong failure, 2=major failure, 3=mixed/uncertain, 4=mostly plausible, 5=clear and consistent. Rate: semantic fidelity; object permanence; pre-contact trajectory plausibility; contact causality; post-contact physical response; temporal coherence.
Return JSON only: {{\"semantic_fidelity\":1-5,\"object_permanence\":1-5,\"precontact_trajectory\":1-5,\"contact_causality\":1-5,\"postcontact_response\":1-5,\"temporal_coherence\":1-5,\"cannot_judge\":[criterion names],\"violations\":[short strings]}}. The required score keys are: {keys}."""


def pair_prompt(caption: str) -> str:
    return f"""The image has two 12-frame ordered videos: A is the upper contact sheet and B is the lower contact sheet. Both were generated from: {caption!r}. Do not assume either is physically correct. Choose which has more physically plausible motion, considering object permanence, smooth pre-contact trajectory, contact-before-response, plausible rebound, and temporal coherence. Choose tie if evidence is insufficient or comparable. Return JSON only: {{\"physical_preference\":\"A|B|tie\",\"confidence\":1-5,\"A_violations\":[short strings],\"B_violations\":[short strings],\"reason\":\"at most 20 words\"}}."""


def validate_scores(row: dict) -> dict:
    if row.get("status") != "ok":
        return row
    try:
        values = {key: int(row[key]) for key in CRITERIA}
    except (KeyError, TypeError, ValueError):
        return {"status": "unparseable", "raw_answer": row.get("raw_answer", "")}
    if any(value < 1 or value > 5 for value in values.values()):
        return {"status": "unparseable", "raw_answer": row.get("raw_answer", "")}
    return {**row, **values}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=Path("video_physical/results/heldout_base_vs_lora"))
    parser.add_argument("--output", type=Path, default=Path("video_physical/results/fine_grained_autoeval.jsonl"))
    parser.add_argument("--model-dir", type=Path, default=Path("/home/vault/v123be/v123be36/sceneweaver_models/Qwen2.5-VL-7B-Instruct"))
    args = parser.parse_args()
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16, device_map="auto")
    processor = AutoProcessor.from_pretrained(args.model_dir)

    def ask(image: Image.Image, prompt: str) -> dict:
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        return parse_json(processor.batch_decode(generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0])

    rows = []
    for path in sorted(args.input_root.rglob("comparison.json")):
        meta = json.loads(path.read_text())
        images = {method: sheet(path.parent / f"{method}.mp4") for method in ("base", "lora")}
        scores = {}
        for method in ("base", "lora"):
            score = validate_scores(ask(images[method], individual_prompt(meta["prompt"])))
            scores[method] = score
            rows.append({"record_type": "individual", "sample_id": meta["sample_id"], "action": meta["action"], "method": method, **score})
        # Deterministic but blinded orientation; A/B contain no method labels in prompt.
        order = ("base", "lora") if int(hashlib.sha256(meta["sample_id"].encode()).hexdigest(), 16) % 2 == 0 else ("lora", "base")
        pair_image = Image.new("RGB", (896, 768), "black")
        pair_image.paste(images[order[0]], (0, 0)); pair_image.paste(images[order[1]], (0, 384))
        pair = ask(pair_image, pair_prompt(meta["prompt"]))
        rows.append({"record_type": "pair", "sample_id": meta["sample_id"], "action": meta["action"], "A_method": order[0], "B_method": order[1], **pair})
        print(json.dumps(rows[-1]), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    print(json.dumps({"records": len(rows), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
