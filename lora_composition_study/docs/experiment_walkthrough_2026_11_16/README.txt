SIMPLE EXPERIMENT WALKTHROUGH
Evidence snapshot: 16 November 2026

main.tex is a plain-language guide, with vector flowcharts and checked local
filesystem references rather than a research-paper bibliography.

Build the evidence/reference list from project home:
  .conda/envs/sceneweaver_runtime/bin/python \
    video_physical/lora_composition_study/docs/experiment_walkthrough_2026_11_16/build_evidence.py

Compile main.tex using Tectonic, or run pdflatex twice. The LaTeX source uses
standard packages and TikZ and can be uploaded to Overleaf with the generated
references_paths.tex and inventory_table.tex files.

The build script verifies manifests, final training metadata, existing MP4
counts, recorded OSRM penalties and the V-JEPA calibration gate. It writes
evidence/verified_facts.json and a copy of the unified report.

It does not train models, change experiments, or submit/cancel any jobs.
