PHYCO PHYSICS LORA COMPOSITION — PAPER SOURCE
Evidence snapshot: 16 November 2026

OPEN IN OVERLEAF
1. Upload the provided ZIP using New Project > Upload Project.
2. Set main.tex as the main document. Select pdfLaTeX.
3. Recompile. References use BibTeX (plainnat); no shell-escape required.

LOCAL COMPILATION
  latexmk -pdf main.tex
or
  pdflatex main.tex
  bibtex main
  pdflatex main.tex
  pdflatex main.tex
or
  tectonic main.tex

FILES
main.tex             Paper with full methods, results, limitations and appendices.
references.bib       Primary scientific references.
figures/             Vector PDF figures plus PNG previews.
tables/              Data-generated LaTeX tables.
data/                Metrics, record-level features, configuration and provenance.
build_report.py      Rebuild tables/figures from the local project artifacts.

Rebuilding the paper needs only the bundled source, figures and tables.
Rebuilding figures/data requires the original project filesystem and Python
environment. The builder does not train models or submit jobs. Original model
weights, videos and simulation archives are not included in the Overleaf ZIP.

SCIENTIFIC STATUS
The main study has 15 methods x 32 control cells x 8 seeds = 3,840 videos.
Historical pilots and small-model diagnostics are documented separately.
There is no completed human evaluation or successful V-JEPA reranking result.
The OSRM-labelled branch's overlap penalty was zero throughout training;
the report explains the confirmed lookup defect and qualifies its results.
The small-model alias wan22_1_3b actually resolves to Wan 2.1 T2V 1.3B.

All measurements are read from saved artifacts. Some scientific method names
are adaptations, not exact reproductions. Detailed limitations are part of
the paper and should be retained if this draft is edited for submission.
