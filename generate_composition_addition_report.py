"""Render the auditable A100 raw/normalized/parameterized LoRA-addition pilot report."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path("video_physical")
INPUT = ROOT / "results" / "composition_addition_autoeval.jsonl"
OUT = ROOT / "results" / "composition_addition_autoeval_report.pdf"
CRITERIA = ("semantic_fidelity", "object_permanence", "precontact_trajectory", "contact_causality", "postcontact_response", "temporal_coherence")
DISPLAY = ("Semantic", "Permanence", "Trajectory", "Contact", "Response", "Temporal")
METHODS = ("base", "simple_add", "normalized_add", "parameterized_add")


def page(pdf, title, sections):
    fig = plt.figure(figsize=(8.27, 11.69)); fig.patch.set_facecolor("white")
    fig.text(.075, .95, title, fontsize=18, fontweight="bold", va="top")
    y = .90
    for heading, body in sections:
        fig.text(.075, y, heading, fontsize=11, fontweight="bold", va="top"); y -= .025
        words, lines, line = body.split(), [], ""
        for word in words:
            candidate = (line + " " + word).strip()
            if len(candidate) > 102: lines.append(line); line = word
            else: line = candidate
        if line: lines.append(line)
        fig.text(.075, y, "\n".join(lines), fontsize=9.2, va="top", linespacing=1.42)
        y -= .029 * len(lines) + .032
    fig.text(.075, .035, "A100 composition-addition automated-evaluation pilot | not human-calibrated", fontsize=7.5, color="#555")
    pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)


def main():
    rows = [json.loads(line) for line in INPUT.read_text().splitlines() if line]
    individual = [r for r in rows if r["record_type"] == "individual" and r.get("status") == "ok"]
    pairs = [r for r in rows if r["record_type"] == "pair" and r.get("status") == "ok"]
    scores = defaultdict(list)
    for row in individual: scores[row["method"]].append(row)
    means = {method: {criterion: sum(r[criterion] for r in scores[method]) / len(scores[method]) for criterion in CRITERIA} for method in METHODS}
    winners = Counter()
    by_variant = Counter()
    for row in pairs:
        winner = "tie" if row["physical_preference"] == "tie" else row[f"{row['physical_preference']}_method"]
        winners[winner] += 1
        variant = row["B_method"] if row["A_method"] == "base" else row["A_method"]
        by_variant[(variant, winner)] += 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(OUT) as pdf:
        page(pdf, "Raw vs normalized vs parameterized LoRA addition", [
            ("Question", "Does adding four property LoRAs as raw coefficients, equal L2-normalized coefficients, or a parameterized L2-normalized vector improve the physics-focused prompt suite relative to Base Wan?"),
            ("Completed material", "A100 job 4412058 generated 32 clips: 8 prompts x 4 methods. Dependent A100 job 4412059 completed the deterministic Qwen2.5-VL contact-sheet pilot: 32 individual criterion records plus 24 blinded Base-versus-composition pair records; all 56 parsed successfully."),
            ("Headline", f"The automated pilot chose Base in {winners['base']}/{len(pairs)} pairwise comparisons; no composition won or tied. This is a warning signal, not a validated final result."),
            ("Methods", "Base has no adapter. Simple addition uses [1,1,1,1]. Normalized addition uses [0.5,0.5,0.5,0.5]. Parameterized addition starts [1,0.5,0.75,1.25] and is L2-normalized (norm sqrt(3.375)); adapter order is restitution, friction, force, deformation."),
        ])
        lines = []
        for method in METHODS:
            values = " | ".join(f"{means[method][c]:.2f}" for c in CRITERIA)
            lines.append(f"{method:17} {values}")
        page(pdf, "1. Automated individual ratings", [
            ("Scale", "Qwen rated 12 ordered frames per video from 1 (strong failure) to 5 (clear, consistent evidence), against semantic fidelity, object permanence, pre-contact trajectory, contact causality, post-contact response, and temporal coherence. Higher is better."),
            ("Column order", "Method | " + " | ".join(DISPLAY)),
            ("Means over eight prompts", "\n".join(lines)),
            ("Reading the pattern", "Raw addition is uniformly 1.00. Equal normalization raises every mean to 1.50, and parameterization to 1.75. Base remains 2.75–3.38 across criteria. The exact repeated component scores in composition methods show the evaluator is coarse/saturated on these clips; do not interpret differences such as 1.50 versus 1.75 as precise effect sizes."),
        ])
        pair_lines = []
        for variant in METHODS[1:]:
            pair_lines.append(f"Base vs {variant}: Base {by_variant[(variant, 'base')]}/8, {variant} {by_variant[(variant, variant)]}/8, ties {by_variant[(variant, 'tie')]}/8")
        page(pdf, "2. Blinded pairwise automated preference", [
            ("Procedure", "For each prompt and each composition method, a deterministic hash selected whether Base was shown as contact-sheet A or B. Qwen saw only the two images and the caption, then selected A, B, or tie for overall physical plausibility."),
            ("Result", "\n".join(pair_lines)),
            ("Interpretation", "Under this uncalibrated automated judge, Base is preferred on every pair. Together with the low individual scores, this makes raw four-adapter addition unsuitable as a default. Normalization and parameterization are less poor than raw addition in individual scores, but neither is competitive with Base in this pilot."),
        ])
        page(pdf, "3. Scope, limitations, and next decision", [
            ("Prompt suite", "The eight seed-matched prompts target low/high restitution, low/high friction, left/right force, and soft/stiff deformation. Each uses seed 190000–190007, 97 frames at 12 fps, 448x256, 20 inference steps, and guidance scale 5.0."),
            ("Validity limit", "This is not a human study. Qwen receives 12-frame contact sheets rather than native playback, has not been calibrated to blinded raters, and displays score saturation. It cannot establish a publishable physics-improvement claim or be used as an optimization reward."),
            ("Actionable conclusion", "Do not use raw simple addition. Retain normalized and parameterized variants only as candidates for a blinded native-video human comparison against Base. Collect three raters, six criterion scores, failure tags, and pairwise preference; then report per-property win rates with bootstrap confidence intervals."),
            ("Artifacts", "Videos: results/composition_addition_benchmark/. Raw records: results/composition_addition_autoeval.jsonl. Generation: generate_composition_addition_benchmark.py. Evaluation: phyco_composition_autoeval.py. The independent A40 replication chain is jobs 4421237 then 4421238 and is not included here."),
        ])
    print(OUT)


if __name__ == "__main__":
    main()
