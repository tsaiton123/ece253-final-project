# LaTeX sources

| File | Contents |
|---|---|
| `final_report.tex` | **Final report** (English, ICASSP style) |
| `final_report_draft.pdf` | Compiled draft of the final report, dated 2026-12-03 |
| `final_references.bib` | Bibliography for the final report |
| `figures/final/` | Report figures and tables, plus `provenance.json` with hashes and the qualitative-figure selection rule |
| `build_report_assets.py` | Regenerates `figures/final/` from the exported metrics. It runs no model inference |
| `main.tex`, `references.bib`, `proposal.pdf` | Revised project proposal (four pages) |
| `figures/source_040s.png`, `source_090s.png` | Proposal preview frames, not enhancement results |
| `spconf.sty`, `IEEEbib.bst` | Unmodified [ICASSP 2027 paper kit](https://cmsworkshops.com/ICASSP2027/papers/paper_kit.php) |

## Final report

The final report covers the completed seven-condition benchmarks on ACDC train400, ACDC val106 and the self-collected 57 images.

The 2026-12-03 draft does **not yet** include:

- the reflection parameter sweep;
- the combined exposure + reflection results.

Both are in [`mutual/README.md`](../mutual/README.md).

**Team contribution:** Yun-Tong Tsai 50%, Gary Weng 50%.

Compile from the repository root:

```bash
mkdir -p build/final_report
tectonic --keep-logs --outdir build/final_report latex/final_report.tex
```

To regenerate the figures, run `python latex/build_report_assets.py`.

- **Numeric tables** are generated from `mutual/results/{acdc_train400,acdc_val106,self_collected57}/metrics.json`. The script checks each pooled score against its confusion matrix.
- **Qualitative panels** need the local self-collected raw run under `outputs/mutual/`.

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
