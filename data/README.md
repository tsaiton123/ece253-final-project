# 示範資料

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
