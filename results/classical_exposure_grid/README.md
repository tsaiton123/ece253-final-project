# Notebook 06 · Proposal 全部參數的 CPU 預覽

已實際完成五張 development 圖 × global/local × 九組參數，共 **90 張完整解析度曝光輸出**、10 張 RGB 九宮格與 10 張亮度差九宮格。來源 run：`20261116T201634_045222Z`。

入口：[Notebook 06 第 8–11 節](../../yun_tong/notebooks/06_classical_exposure.ipynb)。執行器：[classical_grid.py](../../yun_tong/classical_grid.py)。可從第 8 節直接執行，不需要模型；亦可將前面 `RUN_SAM3=False` 後 Run All。

## 條件與範圍

- gamma = 0.85 / 1 / 1.15；a = 0 / 1 / 2；knee = 0.75。
- local radius 16、regularization 0.001、epsilon 1e-6，沒有另外調濾波參數。
- 同一五張 720×1280 HDR-derived development 影格，同樣的原始 A／B 演算法與 RGB 量化，無裁切或縮放模型輸入。
- **本網格新增 SAM 推論為 0；沒有 AP、最佳參數或測試集成績。** Notebook 前段原有 80 組 SAM 結果僅屬原先固定設定，不能當作這 18 組設定的分割結果。
- 人工標註、notes、review、05b 與 06 原有推論紀錄的 hashes 均保持不變。

## 如何閱讀

九宮格的列為 gamma 0.85、1、1.15，欄為 a 0、1、2。第二列第一欄是 identity（原圖像素），a=0 欄是 gamma-only。

差圖是完整 PNG 的「處理後 luma − 原圖 luma」，單位為 0–255 的 display-encoded luma，非 EV。全部 90 張共用 **−27 至 +27** 色階：紅色提亮、藍色壓暗、白色不變，沒有個別拉伸色階。此色階可能與初輪第 7 節不同，跨節比較請讀 colorbar。

這裡收錄的是縮小 JPEG 展示圖；差值與統計在完整 uint8 PNG 計算，JPEG 不參與演算法或評分。完整 PNG 九宮格與 90 張原尺寸 PNG 留在本機 run。Notebook 的 `show_grid(圖片索引, "global" 或 "local", "rgb" 或 "delta", full_resolution=True)` 可顯示完整圖。

| 圖片 | Global RGB | Local RGB | Global ΔY | Local ΔY |
|---|---|---|---|---|
| img6078_08s__000000.png | [預覽](previews/01_global_rgb.jpg) | [預覽](previews/01_local_rgb.jpg) | [差圖](previews/01_global_delta.jpg) | [差圖](previews/01_local_delta.jpg) |
| img6078_27s__000000.png | [預覽](previews/02_global_rgb.jpg) | [預覽](previews/02_local_rgb.jpg) | [差圖](previews/02_global_delta.jpg) | [差圖](previews/02_local_delta.jpg) |
| img6079_41s__000000.png | [預覽](previews/03_global_rgb.jpg) | [預覽](previews/03_local_rgb.jpg) | [差圖](previews/03_global_delta.jpg) | [差圖](previews/03_local_delta.jpg) |
| img6080_16s__000000.png | [預覽](previews/04_global_rgb.jpg) | [預覽](previews/04_local_rgb.jpg) | [差圖](previews/04_global_delta.jpg) | [差圖](previews/04_local_delta.jpg) |
| img6088_04s__000000.png | [預覽](previews/05_global_rgb.jpg) | [預覽](previews/05_local_rgb.jpg) | [差圖](previews/05_global_delta.jpg) | [差圖](previews/05_local_delta.jpg) |

## 實測觀察

- gamma=0.85：五張圖平均 ΔY 約 +9，呈現大範圍提亮；增加 a 會壓低部分高光。
- gamma=1、a=0：兩方法的 identity 皆完全重現原圖。a>0 時，差圖主要在高光呈現藍色。
- gamma=1.15：五張圖平均 ΔY 約 −7.4 至 −7.7，呈現大範圍壓暗，並非只改變燈光。
- 各組 global/local 的平均 RGB 絕對差異（五張平均）為 0 至約 0.234／255；固定半徑與平滑強度下，兩者仍然非常接近。
- 這些是影像改變量，不能判定哪個設定的物件分割較準。未用目視結果選出或排除候選。

## 數值摘要

以下將五張同尺寸影格的指標等權平均。brighter/darker 分別是 ΔY>1／ΔY<−1 的像素百分比，其餘為變化不超過一個 luma 級距的像素。

| method | gamma | a | mean ΔY | brighter % | darker % |
|---|---:|---:|---:|---:|---:|
| global | 0.85 | 0 | +9.454 | 99.77 | 0.00 |
| global | 0.85 | 1 | +9.209 | 97.87 | 1.39 |
| global | 0.85 | 2 | +8.963 | 96.78 | 2.56 |
| global | 1 | 0 | +0.000 | 0.00 | 0.00 |
| global | 1 | 1 | -0.156 | 0.00 | 3.09 |
| global | 1 | 2 | -0.315 | 0.00 | 3.69 |
| global | 1.15 | 0 | -7.430 | 0.00 | 98.97 |
| global | 1.15 | 1 | -7.539 | 0.00 | 99.08 |
| global | 1.15 | 2 | -7.651 | 0.00 | 99.09 |
| local | 0.85 | 0 | +9.462 | 99.79 | 0.00 |
| local | 0.85 | 1 | +9.224 | 97.97 | 1.32 |
| local | 0.85 | 2 | +8.984 | 96.94 | 2.43 |
| local | 1 | 0 | +0.000 | 0.00 | 0.00 |
| local | 1 | 1 | -0.150 | 0.00 | 2.92 |
| local | 1 | 2 | -0.303 | 0.00 | 3.49 |
| local | 1.15 | 0 | -7.434 | 0.00 | 98.32 |
| local | 1.15 | 1 | -7.539 | 0.00 | 98.40 |
| local | 1.15 | 2 | -7.645 | 0.00 | 98.40 |

| gamma | a | mean RGB difference, global vs local |
|---:|---:|---:|
| 0.85 | 0 | 0.1895 |
| 0.85 | 1 | 0.2102 |
| 0.85 | 2 | 0.2340 |
| 1 | 0 | 0.0000 |
| 1 | 1 | 0.0194 |
| 1 | 2 | 0.0391 |
| 1.15 | 0 | 0.1196 |
| 1.15 | 1 | 0.1225 |
| 1.15 | 2 | 0.1373 |

完整資料：[90 列影像診斷](image_diagnostics.csv)、[45 列 global/local 比較](global_local_comparison.csv)、[設定與驗證紀錄](summary.json)。RGB clipping 欄位指處理後、clip 前通道超出範圍的比例，不是影像品質或原片過曝評分。

## 驗證與保存

- 90 張皆為相同大小、有限值、float32 [0,1] 後統一 round 成 RGB uint8 PNG。
- 10 組 identity 像素完全相同；15 個既有初輪設定 PNG hashes 完全一致。
- NumPy 既有 matmul 警告保存在 summary，沒有修改曝光演算法來隱藏警告。輸出有限性、identity 與已知 PNG hashes 檢查均通過。
- 新增 grid 程式獨立於已記錄 hashes 的 exposure package；初輪推論與其來源驗證保持有效。
- `summary.json` 保存所有 90 張 PNG、完整 PNG 圖與 JPEG 預覽 hashes；完整輸入／圖留本機，Git 只保存 20 張輕量預覽、CSV 與紀錄。

正式選參數仍需人工標註複核與 development SAM／AP 評估，完成後才固定設定供獨立測試使用。
