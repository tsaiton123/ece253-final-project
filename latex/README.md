# SAM 3 修訂版 project proposal

本資料夾採用 2026-11-06 的 SAM 3 修訂版，已包含 Yun-Tong 的曝光方法與 Gary 的傳統／RDNet 去反光方法。內容為研究計畫，沒有把尚未完成的實驗寫成結果。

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
