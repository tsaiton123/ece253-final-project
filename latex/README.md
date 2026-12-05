# SAM 3 修訂版 project proposal

本資料夾採用 SAM 3 修訂版，已包含 Yun-Tong 的曝光方法與 Gary 的傳統／RDNet 去反光方法。2026-11-11 依目前素材將研究類別改為 `car`、`building`、`traffic light`、`sign`，補上逐棟建築與逐塊路標牌面的規則。BDD100K 外部偵測檢查使用 car／traffic light／traffic sign，其中 traffic sign 對應專案的 sign。內容為研究計畫，沒有把尚未完成的實驗寫成結果。

2026-11-13 development pilot 的 [annotation protocol v0.4](../evaluation/ANNOTATION_PROTOCOL.md) 另將 sign 擴為包含商業招牌，並記錄外殼不可辨號誌的局部參考；這是後續標註設計修訂，既有 proposal PDF 仍保留原計畫。未來報告需說明此差異：廣義 sign 不能直接等同上述道路 traffic sign 範圍，外部道路標誌比較須先明確定義子類映射及審核子集。

類別差異依據：[BDD100K detection 配置](https://github.com/bdd100k/bdd100k/blob/master/bdd100k/configs/det.toml)、[官方 segmentation 標籤定義](https://github.com/bdd100k/bdd100k/blob/master/bdd100k/label/label.py)。後者的 building 不區分單棟 instances，不能直接替代本專案逐棟 GT。

- `main.tex`：編譯入口。
- `references.bib`：引用文獻。
- `spconf.sty`、`IEEEbib.bst`：沿用官方 ICASSP 2027 paper kit，未修改版面。
- `figures/source_040s.png`、`source_090s.png`：現有影片在約 40／90 秒的示意預覽；不是 enhancement 結果，也不是目前 notebook 使用的正式 Hable 工作影格。
- `proposal.pdf`：已編譯的四頁 proposal。

從 repo 根目錄編譯：

```bash
mkdir -p build/latex
tectonic --outdir build/latex latex/main.tex
```

或上傳整個資料夾到 Overleaf，使用 `main.tex` / pdfLaTeX；不要只上傳 `.tex` 而漏掉 `.bib`、`.sty`、`.bst` 或圖片。

模板來源：[ICASSP 2027 paper kit](https://cmsworkshops.com/ICASSP2027/papers/paper_kit.php)。保留原始檔案及其版權說明。此處未收錄舊版草稿、課程 handout 或編譯暫存檔。

## English final-report draft (December 3, 2026)

`final_report.tex` is a separate report based on completed train400, val106,
and self57 runs. It preserves the proposal in `main.tex`. The draft follows
Handout #2's report sections and reuses the existing ICASSP style; a final-report
page limit has not been confirmed. The user confirmed equal team contributions:
Yun-Tong Tsai 50% and Gary Weng 50%. Self57 is development/demo data with provisional polygon
targets, and the independent raw val106 archive audit remains outstanding.

The reviewed six-page PDF is [final_report_draft.pdf](final_report_draft.pdf).
This December 3 draft covers the original seven-condition benchmarks. It does
not yet include Gary's December 4 reflection-parameter sweep (`b7f8ed7`) or the
pending two-order combined-pipeline results; it is not the final submission.

Compile from the repository root:

```bash
mkdir -p build/final_report
tectonic --keep-logs --outdir build/final_report latex/final_report.tex
```

The included `figures/final/` assets are sufficient for compilation. To regenerate
them, use the project's Python environment to run `latex/build_report_assets.py`.
This requires the audited local self57 raw run under `outputs/mutual/` for the
qualitative panels, but performs no model inference. Numeric tables are generated
from `mutual/results/{acdc_train400,acdc_val106,self_collected57}/metrics.json`;
the script checks the saved pooled scores against their confusion matrices.
`figures/final/provenance.json` records hashes and the qualitative selection rule.

For Overleaf, upload this entire LaTeX directory and select `final_report.tex`
as the main document. Both bibliography files, the style files, and
`figures/final/` must be included. Compile with pdfLaTeX and BibTeX.
