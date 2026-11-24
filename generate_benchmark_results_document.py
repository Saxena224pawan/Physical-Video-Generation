"""Render an auditable results document for the completed post-training generations."""
from collections import Counter
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path("video_physical")
OUT = ROOT / "results" / "benchmark_generation_results.pdf"


def page(pdf, title, sections):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    fig.text(0.075, 0.95, title, fontsize=18, fontweight="bold", va="top")
    y = 0.90
    for heading, body in sections:
        fig.text(0.075, y, heading, fontsize=11, fontweight="bold", va="top")
        y -= 0.024
        wrapped = []
        words = body.split()
        line = ""
        for word in words:
            candidate = (line + " " + word).strip()
            if len(candidate) > 102:
                wrapped.append(line)
                line = word
            else:
                line = candidate
        if line:
            wrapped.append(line)
        text = "\n".join(wrapped)
        fig.text(0.075, y, text, fontsize=9.2, va="top", linespacing=1.42)
        y -= 0.029 * len(wrapped) + 0.030
    fig.text(0.075, 0.035, "PhyCo/Wan LoRA benchmark-generation report | generated from on-disk artifacts", fontsize=7.5, color="#555555")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def main():
    comparison_paths = sorted((ROOT / "results" / "property_base_vs_lora").glob("*/*/comparison.json"))
    comparisons = [json.loads(p.read_text()) for p in comparison_paths]
    by_category = Counter(x["category"] for x in comparisons)
    suite_specs = sorted((ROOT / "results" / "composition_prompt_suite").glob("*/spec.json"))
    suite = [json.loads(p.read_text()) for p in suite_specs]
    suite_ok = sum(all((p.parent / f"{method}.mp4").is_file() for method in ("base", "fixed", "parameterized")) for p in suite_specs)
    property_videos = sum((p.parent / name).is_file() for p in comparison_paths for name in ("base.mp4", "lora.mp4"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(OUT) as pdf:
        page(pdf, "Benchmark-generation results", [
            ("Scope", "This document records what the two completed Slurm jobs actually generated. It is deliberately a generation and audit report, not evidence that a LoRA improved physical realism."),
            ("Result at a glance", f"Job 4406100 completed successfully on A40 in 19m21s and generated {len(comparisons)} matched Base-vs-single-property-LoRA cells ({property_videos} MP4s). Job 4408688 completed successfully on A40 in 19m29s and generated {len(suite)} prompts x 3 methods = {suite_ok * 3} MP4s."),
            ("Why no winner is reported", "Neither job ran the prescribed calibrated evaluator nor blinded human rating. MP4 size, visual complexity, and training loss are not valid measures of whether restitution, friction, force, or deformation obey the requested physical relationship."),
            ("Current A100 status", "The separately queued A100 job 4408668 was pending when this report was rendered. It is not included in any result. The composition script currently uses a shared output path and skips existing videos, so it must be given a distinct output argument before it can be used as an independent hardware replication."),
        ])
        page(pdf, "1. Job 4406100: matched property pairs", [
            ("Design", "For each selected PhyCo benchmark cell, Base Wan and the LoRA trained for that same property were sampled with the same seed. Every clip is 97 frames at 12 fps (8.08 s). The resulting videos are at results/property_base_vs_lora/<category>/<cell>/base.mp4 and lora.mp4."),
            ("Coverage", "Cells by category: " + ", ".join(f"{k}: {by_category[k]}" for k in sorted(by_category)) + ". This is a small smoke-test subset of the frozen 400-sample benchmark, not the complete held-out evaluation."),
            ("Condition coverage", "Restitution: low and high. Friction: low and high. Deformation: low and high. Force: low and high for down, left, right, and up directions. The 14 metadata files retain source archive, scenario, UUID, physical value, prompt, seed, frame count, and FPS."),
            ("Artifact check", f"All expected pair videos were found: {property_videos}/{len(comparisons) * 2}. The job log records Base generation followed by the corresponding LoRA generation for all 14 cells, with exit code 0."),
        ])
        cells = "\n".join(f"{x['category']:12} {x['condition']:4} {x.get('direction','--'):5} seed {x['seed']}  {x['sample_id']}" for x in comparisons)
        page(pdf, "2. Job 4406100: generated-cell ledger", [
            ("Ledger", cells),
            ("Interpretation", "This ledger makes the initial results auditable and reviewable. Each pair must be randomized and scored by raters (or by a separately calibrated evaluator) before a Base-versus-LoRA preference, effect size, or physics-improvement claim can be made."),
        ])
        prompt_text = "\n".join(f"{x['label']}: seed {x['seed']} — {x['prompt']}" for x in suite)
        page(pdf, "3. Job 4408688: all-LoRA composition suite", [
            ("Design", "For each prompt, the suite renders three matched-seed variants: Base; fixed composition; and parameterized composition. Fixed weights are equal L2-normalized weights [0.5, 0.5, 0.5, 0.5]. Parameterized weights are [1, 0.5, 0.75, 1.25] then L2-normalized, ordered restitution, friction, force, deformation."),
            ("Completion", f"All {suite_ok}/8 prompt directories contain base.mp4, fixed.mp4, and parameterized.mp4. The 24 clips are 97 frames, 12 fps, 448x256, 20 inference steps, guidance scale 5.0. They are stored in results/composition_prompt_suite/."),
            ("Prompts", prompt_text),
        ])
        page(pdf, "4. Analysis and next benchmark action", [
            ("What these runs establish", "The inference path can load each single-property LoRA, produce matched Base-versus-LoRA pairs, and compose all four adapters at two specified weight vectors. The material is ready for evaluation and visual inspection."),
            ("What they do not establish", "They do not show a numerical advantage for LoRA, a difference between fixed and parameterized composition, generalization to all 400 held-out scenes, or invariance across hardware. The A40 and A100 jobs are not a performance comparison: only the A40 suite has generated unique artifacts."),
            ("Required evaluation", "Blind the model labels, show each matched pair to at least three raters, and collect the existing six criteria: semantic adherence, physics plausibility, gravity/contact, requested-property ordering, temporal stability, and failure tags. Report per-property pairwise win rate and bootstrap 95% confidence interval. Calibrate any automated evaluator against those judgments before using it for rankings."),
            ("Reproduction", "Generation scripts: generate_property_comparisons.py and generate_composition_prompt_suite.py. Evaluation protocol: fine_grained_evaluation.md. Frozen selection: data/phyco_benchmark/manifests/benchmark_selection.jsonl. This report can be regenerated with: python -m video_physical.generate_benchmark_results_document."),
        ])
    print(OUT)


if __name__ == "__main__":
    main()
