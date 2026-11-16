# Notebook 07 · 固定 gamma／a 的 local 濾波敏感度分析

已完成五張圖 × radius 16／32／64 × regularization 0.001／0.01／0.1，共 **45 張 local 輸出、45 張 float64 基底、30 張控制／診斷圖**。另保存五張 Original 與五張同曲線 Global 控制。來源 run：`20261116T230412_794262Z`。

[已執行 Notebook 07](../../yun_tong/notebooks/07_local_filter_sensitivity.ipynb) · [設定](../../yun_tong/configs/local_sensitivity.json) · [執行器](../../yun_tong/local_sensitivity.py)

## 固定與變動條件

- 固定 gamma=0.85、a=2、knee=0.75、數值保護 epsilon=1e-6。
- 只改 guided filter radius 與 regularization。左上角 r=16、reg=0.001 是 06 原 local 設定；不是 identity。
- 0.1 是較強的平滑對照，不是已選出的預設。Regularization 定義於 [0,1] 亮度的平方尺度，與數值 epsilon 不同。
- 同一五張 720×1280 HDR-derived development 影格，沒有改動原圖、GT、review、Notebook 06 或既有推論。
- **新增 SAM 推論 0 次、沒有 AP、沒有最佳參數。** 這是額外 local 敏感度實驗，不是原 proposal A／B 各九組的下游公平比較成績。

## 預覽

九宮格列為 radius 16、32、64；欄為 regularization 0.001、0.01、0.1。原圖與 Global 控制另列。基底圖是中間表示，不是最後送入模型的影像。

各類差圖在該類全部 45 組內使用相同對稱色階：B−Y 為 ±198、Local−Original 為 ±70、Local−Global 為 ±60。紅色正值、藍色負值、白色零；不同類的尺度不同，跨類請讀 colorbar。灰階 B 固定 0–255，未逐格正規化。

| 圖片 | 控制 | Local RGB | 基底 B | B − Y | Local − Original | Local − Global |
|---|---|---|---|---|---|---|
| img6078_08s__000000.png | [圖](previews/01_controls.jpg) | [圖](previews/01_rgb.jpg) | [圖](previews/01_base.jpg) | [圖](previews/01_base_delta.jpg) | [圖](previews/01_output_delta.jpg) | [圖](previews/01_global_delta.jpg) |
| img6078_27s__000000.png | [圖](previews/02_controls.jpg) | [圖](previews/02_rgb.jpg) | [圖](previews/02_base.jpg) | [圖](previews/02_base_delta.jpg) | [圖](previews/02_output_delta.jpg) | [圖](previews/02_global_delta.jpg) |
| img6079_41s__000000.png | [圖](previews/03_controls.jpg) | [圖](previews/03_rgb.jpg) | [圖](previews/03_base.jpg) | [圖](previews/03_base_delta.jpg) | [圖](previews/03_output_delta.jpg) | [圖](previews/03_global_delta.jpg) |
| img6080_16s__000000.png | [圖](previews/04_controls.jpg) | [圖](previews/04_rgb.jpg) | [圖](previews/04_base.jpg) | [圖](previews/04_base_delta.jpg) | [圖](previews/04_output_delta.jpg) | [圖](previews/04_global_delta.jpg) |
| img6088_04s__000000.png | [圖](previews/05_controls.jpg) | [圖](previews/05_rgb.jpg) | [圖](previews/05_base.jpg) | [圖](previews/05_base_delta.jpg) | [圖](previews/05_output_delta.jpg) | [圖](previews/05_global_delta.jpg) |

Git 與 notebook 使用縮小 JPEG 展示圖。完整 PNG 圖、RGB 無損 PNG 與 float64 基底 NPZ 留本機，不用 JPEG 計算差值或統計。可在 notebook 呼叫 `show_local(1, "rgb", full_resolution=True)` 查看路口完整圖；可選 `base`、`base_delta`、`output_delta`、`global_delta`、`controls`。

## 本輪數值

下列為五張同尺寸影格的等權平均，MAE 與 ROI 亮度使用 0–255 尺度。暗區、亮區固定由 Original 的 Y<25.5／Y>191.25 定義。

| radius | regularization | Base MAE | RGB vs global | RGB clip % | Dark Y | Bright Y |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0.001 | 0.985 | 0.234 | 0.149 | 14.53 | 205.31 |
| 16 | 0.01 | 2.446 | 0.567 | 0.202 | 14.25 | 207.65 |
| 16 | 0.1 | 4.622 | 0.994 | 0.489 | 13.94 | 211.95 |
| 32 | 0.001 | 1.058 | 0.250 | 0.152 | 14.49 | 205.42 |
| 32 | 0.01 | 3.106 | 0.720 | 0.230 | 14.16 | 209.09 |
| 32 | 0.1 | 6.631 | 1.400 | 0.661 | 13.77 | 215.04 |
| 64 | 0.001 | 1.128 | 0.266 | 0.153 | 14.44 | 205.37 |
| 64 | 0.01 | 3.913 | 0.916 | 0.253 | 14.00 | 210.28 |
| 64 | 0.1 | 9.580 | 1.983 | 0.780 | 13.57 | 218.49 |

RGB clip % 表示調整後、clip 前任一通道超過 1 的像素比例，不是原影片過曝比例或分割分數。完整資料：[45 列診斷](local_diagnostics.csv)、[原圖與 Global 控制](controls.csv)、[完整來源與驗證](summary.json)。

## 觀察與解釋

- 只把 radius 16 增到 64、保持 reg=0.001，RGB vs global 僅從約 0.234 增到 0.266，變化有限。
- 提高 regularization 影響更明顯。r=64、reg=0.1 的 Base MAE 約 9.580，RGB vs global 約 1.983；原設定分別約 0.985、0.234。
- **差異增大不等於高光改善。** 原 local 設定亮區平均約 205.31，r=64、reg=0.1 增至約 218.49；其 RGB clip 比例由約 0.149% 增至 0.780%。同曲線 Global 的 clip 約 0.142%。
- 基底圖顯示較強的平滑會改變亮源與周圍的亮度關係。這與以下機制一致：部分亮源的基底被拉低，基底的 Gamma 增益提高，且可能落到高光曲線 knee 以下；帶回相對細節後，最終亮源反而更亮。因此不能將較高 reg 直接當作去光暈方法。
- 尚未測分割。這輪不選 winner，也不把以上像素變化換算成準確率；未改 06 的固定曲線或原網格。

## 重跑與驗證

已在全新 kernel 完整驗證 `RUN_CPU=False` 的八個 code cells，未載入 Torch；正式 notebook 保留真實 CPU 執行輸出。

`RUN_CPU=True` 在新 run 重建全部輸出；`False` 讀保存結果並驗證程式、設定與圖檔 hashes。讀保存結果不需要原始基底 NPZ；若要完整圖而本機沒有 raw run，重新執行 CPU 即可。

45 組 identity、10 張對 06 的 Global／Local PNG hashes、五張 luma 與獨立逐通道算術的核對均通過。全部輸出同尺寸、有限且有界；數值範圍與影像 hashes 的檢查獨立於 NumPy 既有 matmul 警告。警告內容保留在 summary，原因尚未定位，沒有藉由改演算法或靜默丟棄來掩蓋。

原圖、人工標註與局部號誌 notes、review、06 notebook、既有 SAM／CPU 網格 summary 的 hashes 均保持不變。Exposure-slot 尚未實作；07 現在用於 local 濾波參數分析。
