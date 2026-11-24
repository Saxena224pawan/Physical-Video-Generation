"""Blinded Qwen pilot evaluation for raw/normalized/parameterized LoRA addition."""
import argparse
import hashlib
import json
from pathlib import Path

from video_physical.phyco_fine_grained_autoeval import (
    CRITERIA, individual_prompt, pair_prompt, parse_json, sheet, validate_scores,
)

METHODS = ("base", "simple_add", "normalized_add", "parameterized_add")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=Path(__import__("os").environ.get("INPUT_ROOT", "video_physical/results/composition_addition_benchmark")))
    parser.add_argument("--output", type=Path, default=Path(__import__("os").environ.get("EVAL_OUTPUT", "video_physical/results/composition_addition_autoeval.jsonl")))
    parser.add_argument("--model-dir", type=Path, default=Path("/home/vault/v123be/v123be36/sceneweaver_models/Qwen2.5-VL-7B-Instruct"))
    args = parser.parse_args()
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16, device_map="auto")
    processor = AutoProcessor.from_pretrained(args.model_dir)

    def ask(image, prompt):
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        return parse_json(processor.batch_decode(generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0])

    rows = []
    for spec_path in sorted(args.input_root.glob("*/spec.json")):
        spec = json.loads(spec_path.read_text())
        images = {method: sheet(spec_path.parent / f"{method}.mp4") for method in METHODS}
        for method in METHODS:
            scored = validate_scores(ask(images[method], individual_prompt(spec["prompt"])))
            rows.append({"record_type": "individual", "label": spec["label"], "method": method, **scored})
        for method in METHODS[1:]:
            flip = int(hashlib.sha256(f"{spec['label']}:{method}".encode()).hexdigest(), 16) % 2
            first, second = ("base", method) if flip == 0 else (method, "base")
            paired = Image.new("RGB", (896, 768), "black")
            paired.paste(images[first], (0, 0)); paired.paste(images[second], (0, 384))
            result = ask(paired, pair_prompt(spec["prompt"]))
            rows.append({"record_type": "pair", "label": spec["label"], "A_method": first, "B_method": second, **result})
            print(json.dumps(rows[-1]), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    valid = [r for r in rows if r.get("status") == "ok"]
    print(json.dumps({"records": len(rows), "valid": len(valid), "criteria": list(CRITERIA), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
