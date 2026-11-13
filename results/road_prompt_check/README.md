# 四個 prompts × 五張道路圖片

已完成 20 組真實 SAM 3 推論，使用固定的 `car`、`building`、`traffic light`、`sign`。這是沿用 Notebook 01 **方法**的 development 概念檢查；01 原先的直升機示範詞與輸出保持不變。

入口：[已執行的 05b notebook](../../yun_tong/notebooks/05b_prompt_sanity_check.ipynb)。每張原圖旁排列四個 prompt 的結果，並列出每個可見 mask 的 ID、分數與面積。

**2026-11-13 定義更新：** 使用者確認希望以廣義 sign 比較，因此 [標註規則 v0.4](../../evaluation/ANNOTATION_PROTOCOL.md) 納入商業招牌；外殼不可辨的號誌保留亮點並標為局部參考。以下「商業招牌不屬目標」是當時 v0.3 的歷史判讀，已被新規則取代；不再要求移除商業招牌或改成 traffic sign。20 組預測的 prompts、分數與 masks 均不變，可與 [更新版人工標註](../../data/annotations/road_pilot_001/README.md) 作定性比較。

## 本次數量

以下是 **score ≥ 0.5 的預測 mask 數**，不是實際物件數或準確率。每張圖獨立推論，沒有跨幀追蹤。

| 影格 | car | building | traffic light | sign |
|---|---:|---:|---:|---:|
| [IMG_6078，8 秒](comparison_01.png) | 6 | 3 | 0 | 3 |
| [IMG_6078，27 秒](comparison_02.png) | 0 | 2 | 5 | 5 |
| [IMG_6079，41 秒](comparison_03.png) | 7 | 0 | 0 | 9 |
| [IMG_6080，16 秒](comparison_04.png) | 5 | 3 | 2 | 14 |
| [IMG_6088，4 秒](comparison_05.png) | 7 | 1 | 0 | 2 |

完整門檻計數見 [counts.csv](counts.csv)。0 表示沒有超過展示門檻的預測，不能據此判定圖片沒有目標；例如第一張 traffic light 仍有最高約 0.338 的候選。

## 當時 v0.3 的逐圖目視檢查紀錄

這些是比對原圖與疊圖的初步觀察，尚未有人工 GT，也未計算 precision、recall、IoU 或 AP。下列 IDs 僅在指定圖片及 prompt 內有效。

| 項目 | 可直接查看的證據 | 對標註的意義 |
|---|---|---|
| `sign` 包含店家招牌 | [IMG_6088 的 sign](panels/img6088_04s__000000__sign.png)：#42，0.8471；#87，0.7762，分別覆蓋右、左兩個店家招牌。 | 廣義英文 sign 與本專案的「道路交通標誌」有範圍差異。依現有規則，這兩個商業招牌不標為道路 sign。 |
| `car` 包含車內區域 | [IMG_6080 的 car](panels/img6080_16s__000000__car.png)：#173，0.5399，覆蓋影像下方大片儀表板／內裝。 | 若任務目標是車外道路車輛，這個區域不應直接變成 car 的 GT；標註規則需明確排除拍攝車內裝。 |
| `traffic light` 輪廓擴及光暈 | [IMG_6078，27 秒的 traffic light](panels/img6078_27s__000000__traffic_light.png)：#45，0.7298；#134，0.7604，覆蓋大塊藍綠色光暈。 | 模型找到號誌附近不代表輪廓正確。人工應畫可辨識的實體燈體，不能沿光暈外緣畫。 |
| `building` 的逐棟範圍需要複查 | [IMG_6078，27 秒的 building](panels/img6078_27s__000000__building.png)：左側 #55，0.8647，主要覆蓋建築上部亮立面，沒有涵蓋所有可辨識部分。 | 高分不保證完整建築 mask；逐棟及遮擋邊界須依原圖確認，不能把模型分塊直接當作不同棟。 |

這次不因看過結果而修改 prompts、門檻或人工標註。若要縮小 sign 的語意，可以在 development data **另外比較** `sign` 與 `traffic sign`，保留本次結果作對照；不能先假定新詞必然更準。CVAT 類別名稱可維持 `sign`，但若採用不同文字 prompt，程式需要明確保存 prompt 到 category 的對應，並在各曝光方法間固定一致。

## 當時規劃的人工工作（目前進度見更新版匯入報告）

1. 與 Gary 對照 [標註規則](../../evaluation/ANNOTATION_PROTOCOL.md)，確認車外車輛、逐棟建築、實體號誌燈體與道路牌面的範圍。
2. 回到原圖標註所有可辨識目標，包含 SAM 3 漏掉的目標；不直接複製這些 masks 為 GT。
3. 無法辨識的區域記 `needs_review`，由另一人交叉檢查。模型數量、分數或看起來合理的輪廓不能代替人工審核。
4. 五張圖已用於 development 概念檢查；正式測試需使用獨立拍攝 session。這次沒有改動 `review.json`，五張仍待人工標註。

## 重現與檔案

- 模型：`facebook/sam3`，revision `3c879f39826c281e95690f02c7821c4de09afae7`；MPS、FP32、eager attention。
- 五張輸入為既有 720×1280 HDR-derived 工作影格，沒有新增曝光處理、反光移除或人工點框。
- 保留候選門檻 0.01、mask 門檻 0.5、展示門檻 0.5；另列 ≥ 0.25 數量供診斷。沒有預熱，計時不是速度 benchmark。
- [summary.json](summary.json)：20 組候選的分數、框、面積，以及圖片、模型與輸出 hashes。`measured_accuracy` 為 null，`ground_truth_created` 為 false。
- `panels/`：20 張 720×1280 疊圖；`comparison_01.png` 至 `comparison_05.png`：原圖與四詞並排。
- 原始候選 masks 保存在本機 `outputs/yun_tong/prompt_check/20261112T044603_496227Z/masks/`，未上傳 Git；對應 hashes 保存在 summary。
- notebook 設 `RUN_INFERENCE=False` 可不載入模型、直接讀取保存結果；設為 True 則執行新的 20 組推論。
- `python scripts/export_prompt_check.py outputs/yun_tong/prompt_check/<run-id> --output <new-folder>` 可整理另一個完成的 run；輸出資料夾必須尚未存在。

notebook 保存真實執行結果；發布前只將套件警告中的本機 Python 環境絕對路徑替換為 `<python-env>`，保留警告文字與全部推論數值。Repository 中的 CSV 換行統一為 LF；原始 CSV 的 hash 另存於 `source_counts_sha256`，欄位與數值未改動。
