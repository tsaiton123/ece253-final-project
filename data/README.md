# 示範與道路 pilot 資料

## 六部影片的新資料入口

[road_v1/](road_v1/README.md) 目前定稿為 **57 張已標註圖片**：41 張道路、16 張直升機，共 524 個 polygon，五類為 car／building／traffic light／sign／tree。實驗入口為 [active_dataset.json](road_v1/active_dataset.json)，本機批次為 `road_v1/text/batch_001_57/`。依使用者決定排除未出現在 CVAT 匯出中的 `video02_candidates__000000.png`，無須補標；原 58 張標註包保留作來源紀錄。六部影片的 413 張候選 PNG 與五張舊 pilot 保持原狀，詳見 [分工流程](road_v1/COLLABORATIVE_SELECTION.md)。

## 道路標註候選（2026-11-11）

`pilots/road_pilot_001/` 包含五張 720×1280 PNG、來源與色彩轉換紀錄 `task.json`、待人工審核的 `review.json` 與類別設定。影格取自 IMG_6078 的第 8／27 秒、IMG_6079 的第 41 秒、IMG_6080 的第 16 秒、IMG_6088 的第 4 秒。時間是抽樣網格時間，不是原片精確 PTS。

這批由 HLG／BT.2020、Dolby Vision 8.4 的 HLG 相容 base layer 經固定 Hable 轉換而來，歸為 `hdr_derived`。五張暫時屬於同一 development session，尚無 GT 與 test session。IMG_6076 的受檢視畫面較模糊，未選入這批；使用者確認目前素材無可用行人，因此在正式標註前將研究類別改為 car／building／traffic light／sign。

新 clone 可以直接執行 [05 notebook](../yun_tong/notebooks/05_dataset_review.ipynb) 檢視與建立標註 ZIP；完整原片與 `prepared/` 暫存不隨 Git 傳送。後續標註放在 `annotations/`，session 分組放在 `splits/`。詳見 [工作區流程](../yun_tong/README.md)。

## 直升機功能示範

`sample_clip/` 收錄使用者提供的 `IMG_0535.MOV` 第 40–50 秒，1 fps 的 10 張工作影格與原始抽樣預覽。來源是直升機內隔玻璃拍攝的夜景，完整 MOV 未上傳。

- `frames/000000.png` … `000009.png`：720×1280 RGB、無損 PNG。
- `manifest.json`：來源 hash、逐張影格 SHA256、名義時間、色彩轉換與處理紀錄。
- `original_preview.mp4`：上述 10 張影格的 10 秒、無音訊預覽。

固定轉換為 HLG／BT.2020 → linear light → BT.709 primaries → Hable → BT.709 transfer，peak 假設 1000 nits；使用 Dolby Vision 8.4 的 HLG 相容 base layer，不套用動態 RPU。這是 HDR-derived 輔助展示，不是 native SDR 的主要實驗資料。

manifest 的個人絕對路徑已正規化，PNG 像素與 hashes 均未改動。時間是 FFmpeg 的固定抽樣網格時間，不是原始逐幀 PTS。沒有人工 ground-truth masks。

若自己持有原始 MOV，可在 repo 根目錄重建到新目錄：

```bash
python -m sam3_baseline prepare \
  --input /path/to/IMG_0535.MOV \
  --output outputs/prepared_example \
  --start 40 --duration 10 --sample-fps 1 \
  --color-policy hdr-to-sdr --hdr-peak-nits 1000 \
  --source-id IMG_0535 --split demo
```

原始影片、資料夾 `data/raw/` 與大型新實驗資料由 `.gitignore` 排除；新增其他資料應另行整理來源與使用條件。
