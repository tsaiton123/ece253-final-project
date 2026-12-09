# LaTeX sources

| File | Contents |
|---|---|
| `final_report.tex` | **Final report** (English, ICASSP style) |
| `final_report.pdf` | Compiled final report (10 pages) |
| `final_references.bib` | Bibliography for the final report |
| `figures/final/` | Report figures and tables, plus `provenance.json` with hashes and the qualitative-figure selection rule |
| `build_report_assets.py` | Regenerates the score tables, the single-method bar chart and the qualitative overlay in `figures/final/`. It runs no model inference |
| `build_report_extras.py` | Regenerates the artifact examples, processed-input comparison, combined-pipeline chart and reflection-sweep chart. It runs no model inference |
| `main.tex`, `references.bib`, `proposal.pdf` | Revised project proposal (four pages) |
| `figures/source_040s.png`, `source_090s.png` | Proposal preview frames, not enhancement results |
| `spconf.sty`, `IEEEbib.bst` | Unmodified [ICASSP 2027 paper kit](https://cmsworkshops.com/ICASSP2027/papers/paper_kit.php) |

## Final report

The final report follows the ECE 253 Handout #7 structure: introduction, literature review, artifacts and data collection, approach, results for individual and combined artifacts, discussion, summary and future work, team contributions and the GitHub link.

It covers:

- the seven single conditions on ACDC train400 (selection), ACDC val106 (final evaluation) and the 41 self-collected road frames;
- the combined exposure + reflection pipelines in both orders;
- the 240-setting reflection parameter sweep with leave-one-clip-out estimates.

The 16 helicopter frames in the self-collected release are not used in the report.

**Team contribution:** Yun-Tong Tsai 50%, Gary Weng 50%.

Compile from the repository root:

```bash
mkdir -p build/final_report
tectonic --keep-logs --outdir build/final_report latex/final_report.tex
```

To regenerate the figures, run `python latex/build_report_assets.py` and `python latex/build_report_extras.py`.

- **Numeric tables** are generated from `mutual/results/{acdc_train400,acdc_val106,self_collected57}/metrics.json`. The script checks each pooled score against its confusion matrix.
- **Image figures** (qualitative overlay, artifact examples, processed inputs) need the local raw runs under `outputs/mutual/`.

For Overleaf, upload the whole `latex/` folder, choose `final_report.tex` as the main document, and compile with pdfLaTeX and BibTeX.

## Proposal

`main.tex` is the revised proposal. It covers Yun-Tong's exposure methods and Gary's classical and RDNet reflection methods.

- **Changes made after the proposal:**
  - The class set was changed to car, building, traffic light and sign, to match the recorded footage.
  - Annotation protocol v0.4 later widened `sign` to include commercial signs.
- **Comparing with external datasets:** the broad `sign` class is not the same as a road traffic-sign class (for example BDD100K's), so such a comparison needs an explicit class mapping.

```bash
mkdir -p build/latex
tectonic --outdir build/latex latex/main.tex
```
