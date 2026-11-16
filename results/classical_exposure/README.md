# 06 · Classical exposure 第一輪結果

已完成五張圖 × 四個分支 × 四個 prompts 的 80 組比較：**重用並驗證 05b 的 20 組 Original；另外實際執行 60 組 SAM 3 推論**。原始 run 為 `20261113T205534_987376Z`，MPS、FP32、eager attention。

入口：[已執行 Notebook 06](../../yun_tong/notebooks/06_classical_exposure.ipynb)。演算法見 [曝光方法說明](../../yun_tong/exposure/README.md)，使用 proposal 的全域曲線與 self-guided base/detail，而不是替代模型或模擬預測。

## 實驗條件

- Original、gamma-only、A 全域 gamma＋高光曲線、B 局部 base/detail。
- gamma 固定 0.85；A／B 高光強度 1、knee 0.75；gamma-only 強度 0。B 的 radius 16、regularization 0.001、epsilon 1e-6。
- 單組預先指定開發設定，沒有看過結果後調參；不是 A／B 各九組搜尋或最佳設定。
- 相同五張 720×1280 工作影格、相同色彩轉換與四個 prompts；候選門檻 0.01、mask 0.5、展示 0.5，沒有額外 NMS 或 tracking。
- 浮點曝光輸出統一 round 至 RGB uint8 無損 PNG 後輸入 SAM 3；Original PNG 逐位元組保留。沒有新增縮放／裁切、JPEG 壓縮或反光移除。

## 真實檢查結果

10 組真實影格 identity（五張 × A／B）均通過：float32 最大誤差為 0，轉回 PNG 像素完全相同。所有方法輸出有限、同尺寸、float32、位於 [0,1]。另有 36 項程式測試通過，其中 6 項驗證曝光算法；合成測試只檢查程式，不是研究資料或成績。

已在全新 kernel 完整測試 `RUN_SAM3=False`：CPU 曝光重跑、80 組保存推論驗證及比較圖均正常，沒有載入 Torch／模型；正式 notebook 仍保存真正推論的輸出。

NumPy 2.2.6 的矩陣乘法曾發出 divide／overflow／invalid 警告。以逐通道乘加獨立核對五張原圖 luma，差異全部為 0，且影像輸出有限、離線重建的輸入 hashes 完全一致；警告原因尚未定位。Notebook 保留警告，僅移除機器專屬路徑。

下列計數皆為 **score ≥ 0.5 的預測數**，不是 GT 數量、recall 或 AP。

| 影格 | prompt | Original | gamma-only | A | B |
|---|---|---:|---:|---:|---:|
| img6078_08s__000000.png | car | 6 | 6 | 6 | 6 |
| img6078_08s__000000.png | building | 3 | 3 | 3 | 3 |
| img6078_08s__000000.png | traffic light | 0 | 0 | 0 | 0 |
| img6078_08s__000000.png | sign | 3 | 3 | 3 | 3 |
| img6078_27s__000000.png | car | 0 | 0 | 0 | 0 |
| img6078_27s__000000.png | building | 2 | 2 | 3 | 3 |
| img6078_27s__000000.png | traffic light | 5 | 5 | 5 | 5 |
| img6078_27s__000000.png | sign | 5 | 5 | 5 | 5 |
| img6079_41s__000000.png | car | 7 | 7 | 7 | 7 |
| img6079_41s__000000.png | building | 0 | 0 | 0 | 0 |
| img6079_41s__000000.png | traffic light | 0 | 0 | 0 | 0 |
| img6079_41s__000000.png | sign | 9 | 7 | 7 | 7 |
| img6080_16s__000000.png | car | 5 | 5 | 5 | 5 |
| img6080_16s__000000.png | building | 3 | 4 | 4 | 4 |
| img6080_16s__000000.png | traffic light | 2 | 2 | 2 | 2 |
| img6080_16s__000000.png | sign | 14 | 14 | 14 | 14 |
| img6088_04s__000000.png | car | 7 | 7 | 7 | 7 |
| img6088_04s__000000.png | building | 1 | 1 | 1 | 1 |
| img6088_04s__000000.png | traffic light | 0 | 0 | 0 | 0 |
| img6088_04s__000000.png | sign | 2 | 2 | 2 | 2 |

20 個「影格 × 類別」中，17 個在四分支的展示數量相同；數量相同不代表 masks、分數或物件身分相同。

## 初步目視觀察

- [路口 building](comparisons/02_building.png)：Original／gamma-only 為 2 個，A／B 為 3 個。多出的候選位於左側建築的另一塊立面，可能是同棟被分塊；不能直接當成找到更多正確建築。
- [高速公路 sign](comparisons/03_sign.png)：Original 9 個，其餘分支 7 個。需要逐物件核對，不能只因總數變少就判斷改善或退步。
- [儀表板 car](comparisons/04_car.png)：四分支都保留大片車內 mask，顯示分數約 0.537–0.540。這組曝光設定沒有消除既有車內區域問題。
- [路口 traffic light](comparisons/02_traffic_light.png)：四分支各 5 個展示 masks，部分仍包含藍綠色光暈。沒有因影像變亮就得到可靠完整燈體輪廓。
- [停車場 sign](comparisons/05_sign.png)：四分支都找到 2 個商業招牌。依 v0.4 這些屬於廣義 sign；本輪沒有改成 traffic sign 或套用舊版排除規則。

本輪只證明 A／B 與固定 SAM 3 的資料流已能重現比較，尚不能宣稱 A 或 B 更準。人工 GT 完整性尚未複核，兩個局部亮點號誌也沒有正式 ignore／分組評分；**沒有計算 IoU、AP 或 mAP**。

## 比較圖與診斷

Notebook 06 第 7 節新增五張**有正負號的亮度差圖**：[第 1 張](luma_differences/01_luma_difference.png)、[路口](luma_differences/02_luma_difference.png)、[高速公路 1](luma_differences/03_luma_difference.png)、[高速公路 2](luma_differences/04_luma_difference.png)、[停車場](luma_differences/05_luma_difference.png)。各圖左側為原圖灰階，其餘三欄為 gamma-only／A／B 減去原圖的 display-encoded luma（0–255 尺度）。全部共用以 0 為中心的色階：紅色提亮、藍色變暗、白色不變；沒有逐圖正規化。數值見 [差值統計](luma_differences/luma_difference_stats.csv)，輸入與圖檔 hashes 見 [manifest](luma_differences/manifest.json)。

這裡的 local 指依鄰近區域估計亮度基底，不是只調整某個 ROI。現有方法沒有暗區權重遮罩，所以可使大部分畫面提亮。新增差圖使用 CPU 重建並核對原推論輸入 hashes；沒有新增 SAM 推論，原有實驗與輸出保留。

- [第一張曝光比較](comparisons/01_images.png)、[路口](comparisons/02_images.png)、[高速公路 1](comparisons/03_images.png)、[高速公路 2](comparisons/04_images.png)、[停車場](comparisons/05_images.png)。
- [曲線圖](comparisons/00_tone_curves.png)；其餘每個 frame／prompt 的四分支 masks 均在 `comparisons/`。
- [counts.csv](counts.csv)：80 組候選／展示數量與推論計時；cached=True 的 Original 計時來自 05b，不能與新 run 當成速度比較。
- [image_diagnostics.csv](image_diagnostics.csv)：同一 Original 暗區／亮區集合的 encoded luma、RGB 變化與 CPU 時間。CPU 每張每分支預熱一次、量三次；包括演算法與 clipping 診斷，不含 PNG I/O。
- clipping 比例是調整後、clip 前任一 RGB 通道超出 1 的像素比例，不是原片過曝比例。各圖最大值約為 gamma-only 0.471%、A 0.301%、B 0.309%；它不是影像品質分數。
- [summary.json](summary.json) 保存完整候選分數／框／面積、模型與程式 hashes、設定、來源、GT／review hashes；[sanity.json](sanity.json) 保存 identity 結果。

原始新推論 NPZ masks、完整處理影格與逐 prompt 大圖在本機 `outputs/yun_tong/classical_exposure/20261113T205534_987376Z/`。Original 原始 masks 仍在其 05b run，source hashes 已記錄；Git 只收錄比較圖與紀錄，不含所有原始陣列。比較圖為縮小展示，不用於 mask 評分。

## 重跑

Notebook 設 `RUN_SAM3=True` 執行新推論；`False` 會重跑 CPU 曝光並讀保存推論，驗證影像 hashes，不需載入模型。換硬體 backend、圖片或推論套件版本時應停用 `REUSE_ORIGINAL`。每次 run 都用新目錄；curation 另使用：

```bash
python scripts/export_classical_pilot.py outputs/yun_tong/classical_exposure/<run-id> --output <new-folder>
```

人工標註、局部參考 notes、review、05b 推論、四個 prompts 與 baseline 設定均未修改。接下來完成評分器與人工複核，再做相同九組候選的 development 搜尋；最終短片資料可沿用程式，重新建立來源 manifest，test session 獨立保留。
