# 四種 SAM 3 功能示範

請按 `01` → `04` 閱讀。四份 notebook 可獨立執行，使用根目錄的 `data/sample_clip/`，模型存放於 `models/sam3/`（另行下載）。

| Notebook | 可調整參數 | 輸入與限制 |
|---|---|---|
| [01 PCS](01_text_concept_segmentation.ipynb) | `FRAME_INDEX`、`PROMPTS`、`DISPLAY_THRESHOLD` | 一張圖片＋文字；保留 `person` 的錯誤偵測 |
| [02 PVS](02_visual_prompt_segmentation.ipynb) | `CASES` 的點／框／正負標記 | 人工位置提示；改影格時也要改座標 |
| [03 AMG](03_automatic_mask_generation.ipynb) | `POINTS_PER_SIDE`、品質／穩定度門檻 | 無文字概念，不會自動產生文字 descriptor |
| [04 Video](04_video_segmentation_tracking.ipynb) | `OBJECTS` 首幀點／ID | PVS 影片追蹤，不是文字驅動影片 PCS |

座標是 720×1280 工作影格的 `(x,y)` 像素；影格索引 0–9 對應原片名義時間 40–49 秒。1 fps 抽樣較跳躍，影片播放長度 10 秒。

保留的 PNG、數值與模型輸出來自 2026-11-08 的實際 MPS 執行。為減少重複檔案，原片預覽與追蹤影片在此版本改以相對連結呈現；本機重新執行仍可嵌入影片。個人絕對路徑已正規化。沒有修改模型預測或把失敗案例刪掉。

安裝、模型存取、Jupyter kernel 與批次執行方法見 [主 README](../README.md)。新輸出在 `outputs/`；參考圖片與影片在 [results/](../results/)。
