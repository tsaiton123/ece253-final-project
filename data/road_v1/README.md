# 六部影片的新資料入口

[Download the annotated v1 ZIP](https://drive.google.com/file/d/1kWxLyeO0ofshBCZj-BhNFgM9hCiT9Etl/view?usp=drivesdk)
and follow the [handoff pipeline](../../mutual/DATA_SHARING_PIPELINE.md).
[Release details and checksums](releases/README.md) are tracked in Git; images and
annotation files are delivered through the ZIP.

**Current dataset: 57 annotated images, finalized by the user.** There are 41 road
images, 16 helicopter images and 524 polygons across car, building, traffic light,
sign and tree. Use [active_dataset.json](active_dataset.json) and the local batch
`text/batch_001_57/`. The user excluded `video02_candidates__000000.png`, which was
absent from the CVAT export; no supplementary annotation is required. The original
58-image `text/batch_001/` package remains an archive. Tree completeness was
confirmed for all 57 images. The preparation workflow below records the earlier
collection plan; the active manifest defines current experiment membership.

目標：**先用六部影片合計約 50 張人工標註影格測試 text concept segmentation，再以連續影片測試 segmentation tracking，驗證曝光調整／去反光的下游效果。** 五張 `road_pilot_001` 保留作開發與格式測試；新資料不沿用其 GT 或推論快取。

已完成六部全長影片的 1 fps 抽幀，共 **413 張 720×1280 PNG**。使用者明確納入 01.MOV 直升機影片；候選池同時保留直升機 demo 與道路 development 的逐圖標記。候選數量／來源見 [extraction.json](extraction.json)，本機入口為 `data/road_v1/linked/frames/candidates_v1/`。約 50 張的人工選片與標註尚待完成。

**Gary 只負責選圖與回報完整檔名；Yun-Tong 負責整理、CVAT 打包與標註、檢查和後續實驗。** [Drive 六部影片圖片](https://drive.google.com/drive/folders/1WnokSB6qapfk8oeW_ugG7E3lpvgjnGUJ) 可直接在線上預覽；ZIP 保留於 archives 作備份。請優先使用 [共同選片與 CVAT 打包流程](COLLABORATIVE_SELECTION.md)：統一候選池 → 個人選片資料夾 → `evaluation.shared_selection inventory` → `freeze`。此入口會保留人工選取的完整集合與選片者，不使用下方舊 pilot 的均勻取樣打包。

來源：[Drive 總資料夾](https://drive.google.com/drive/folders/1TkayGgkXDohfEmaDl0-Q2uFh1lqH5q8t)、[frames](https://drive.google.com/drive/folders/1ogZSgtJkm61D8fV24vvNuFlnDmyKA5_N)、[tracking](https://drive.google.com/drive/folders/130ggpG9NyjcmPELQ2Mj6NhhiNsPGl1Ta)。2026-11-16 已在 frames 建立共同候選／個人選片／CVAT 包資料夾，並核對本機六部來源；01、03–06 以 SHA256 對應舊資料，02 保留本機原檔名。來源與 Drive 狀態保存在 [source.json](source.json)。

## 現有架構與接入位置

| 階段 | 現有實作 | 新資料的接法／限制 |
|---|---|---|
| 檢查原片、固定色彩與抽幀 | `sam3_baseline/media.py`；CLI `inspect`、`prepare` | 可直接重用；輸出 RGB PNG、hash、時間／色彩 manifest |
| 標註包與人工審核 | `evaluation/pilot.py`；`data/splits/sessions.json` | 可處理新 development clips；需先登記實際來源與 session |
| 曝光 A／B | `yun_tong/exposure/classical.py` | 像素方法可重用；`exposure/pilot.py` 的設定及 annotation 路徑仍綁 pilot |
| 去反光 | `gary/reflection/li_brown.py` | 像素方法可重用；`reflection/pilot.py` 仍綁 pilot |
| 逐幀文字概念分割 | `sam3_baseline/pipeline.py`、`configs/baseline.json` | `run --prepared` 可接新 prepared clip；固定四類、模型與門檻 |
| Mask AP | `evaluation/mask_ap.py` | 已實作；`evaluate_run` 讀 pilot `summary.json` 的 `pairs`，不能直接讀 baseline `predictions.jsonl` |
| 影片追蹤 | `notebooks/04_video_segmentation_tracking.ipynb` | 現有為直升機 10 幀、人工首幀提示的 PVS tracking；尚非道路／文字初始化評估流程 |

`01–04` 是直升機功能示範；道路前處理比較才是五張 CVAT pilot。新資料夾是接入位置，不會自動把既有 notebooks 切換為 50 張實驗。

```text
原片 → 一次固定色彩／方向／解析度處理 → Original 工作影格
                                       ├─ 約 50 張 → CVAT polygons → 固定 GT
                                       │              ↓
                                       │  Original / 曝光 / 去反光 → 固定 SAM 3 → mask AP
                                       └─ 連續片段 → 同一組前處理 → 固定初始化 → tracking
```

## 資料夾與連結

以下實體資料夾已建立；大型資料、未審核標註與本機連結由本目錄 `.gitignore` 排除。

```text
data/road_v1/
  source.json                       # Drive 來源、50 張目標與尚待確認的狀態
  linked/frames                     # 可選：指向下載／同步後的 Drive frames
  linked/tracking                   # 可選：指向下載／同步後的 Drive tracking
  linked/raw                        # 可選：指向實際原片資料夾
  linked/processed                  # 統一入口，預設連到本機 processed/
  raw/                              # 不使用外部連結時，把原片放這裡
  prepared/<clip_id>/                # sparse candidates：frames/ + manifest.json
  text/batch_001/                    # Original 58-image package (archive)
  text/batch_001_57/                 # Active 57-image, five-class batch
  active_dataset.json               # Current membership, hashes and exclusion decision
  tracking/<clip_id>/                # 連續 Original：frames/ + manifest.json
  processed/text/<run_id>/<branch>/  # 對應 50 張的前處理輸出
  processed/tracking/<run_id>/<clip_id>/<branch>/
  annotations/text/batch_001/        # CVAT 原始匯出、annotations.coco.json、notes
  annotations/tracking/<clip_id>/    # 跨幀 IDs、mask 與初始化紀錄
```

`linked/frames` 已連到本機共同選片工作區，`linked/raw` 已連到六部原片；`linked/tracking` 尚未設定。它們不是 Google Drive 掛載，也不會自動下載。`processed/` 為之後研究用曝光／去反光的影像保留位置。直接在該目錄下存放輸出，便能從 `linked/processed/` 存取。

所有指令都在 repository 根目錄、已安裝本專案的 Python 環境執行。先從 Drive 下載並解壓，或使用 Drive 桌面同步，確認檔案可離線讀取，再連結**本機目錄**：

```bash
python scripts/link_road_data.py link frames '/path/to/downloaded/ece253/frames'
python scripts/link_road_data.py link tracking '/path/to/downloaded/ece253/tracking'
python scripts/link_road_data.py status
```

若未來處理結果放在外接碟／Drive 同步目錄，可改接 `processed`。以下 `unlink` 僅移除連結，不刪除原目錄或影像；link 工具本身會拒絕覆寫任何已存在的路徑：

```bash
unlink data/road_v1/linked/processed
python scripts/link_road_data.py link processed '/path/to/processed_images'
```

連結本身不代表資料已符合模型格式。外來圖片仍須有來源、色彩與座標紀錄；已完成 tone mapping 的 PNG 不要再次套用 HDR → SDR。

## 第一階段：準備約 50 張與 text concept segmentation

1. **先對應六部來源。** 本次已完成對應並經使用者確認全數納入，包括 01 直升機；保留原檔名、hash、session 與色彩資訊。新增影片仍須核對來源。拍攝 session 未確認前不要宣稱有獨立 test；同一趟拍攝／相鄰片段不能分散到 development 與 test。
2. **建立 Original。** 使用 `inspect` 先判斷 HDR／SDR，再用現有 `prepare`。所有分支共享相同方向、像素網格與抽樣影格。現有 CLI 最長邊上限 1280，不會放大；直式來源常得到 720×1280，但不要強迫所有影片採用此尺寸。`Original` 指此固定轉換後、尚未加研究用曝光／去反光的影格。

以下 `video_01.MOV`、0–60 秒只是指令範例，須替換成實際來源與時間；其餘五部同樣處理。已確認 HLG／BT.2020 的例子：

```bash
python -m sam3_baseline inspect --input data/road_v1/raw/video_01.MOV
python -m sam3_baseline prepare \
  --input data/road_v1/raw/video_01.MOV \
  --output data/road_v1/prepared/video01_candidates \
  --source-id video01 --start 0 --duration 60 --sample-fps 1 \
  --max-edge 1280 --color-policy hdr-to-sdr --hdr-peak-nits 1000 \
  --split development
```

已確認 BT.709 SDR 改用 `--color-policy strict`。1000 nits 是既有流程的固定假設，不是量測；HLG-compatible Dolby Vision 僅解碼 base layer，不套用動態 RPU。manifest 必須一起保留。時間是 FFmpeg 重採樣網格時間，可能丟幀／重複，不是原片精確 PTS。

3. **選約 50 張。** 依場景代表性選取，六部合計約 50 張；02 只有 5 張候選，不設每部相同配額；涵蓋暗區、高光、反光、遠／近物體及不同類別，避免大量相鄰近似畫面。這是人工選片建議，不以 SAM 預測是否成功篩選。先凍結 development／test 的 session 分組，再於各組選片。

舊 `evaluation.pilot prepare` 是「合併候選池後均勻抽樣」，不保證每部配額；共同人工選片改用 [shared_selection](COLLABORATIVE_SELECTION.md)。兩種入口均須先將六個 prepared clips 的真實資訊加入 `data/splits/sessions.json` 的 `clips`；以下是一筆**範例**，`session_id` 與 `input_group` 必須核實：

```json
{
  "clip_id": "video01_candidates",
  "session_id": "confirmed_recording_session",
  "scene_type": "road_windshield",
  "split": "development",
  "prepared_dir": "data/road_v1/prepared/video01_candidates",
  "input_group": "hdr_derived"
}
```

在六個 clips 都已建立並登記、候選池至少 50 張且同屬 development／同色彩組別的前提下：

```bash
python -m evaluation.pilot prepare \
  --clip-id video01_candidates --clip-id video02_candidates \
  --clip-id video03_candidates --clip-id video04_candidates \
  --clip-id video05_candidates --clip-id video06_candidates \
  --count 50 --output data/road_v1/text/batch_001
```

共同挑好的圖用 `evaluation.shared_selection freeze` 直接凍結，不需把 50 張逐一登記成 50 個單幀 clips。**不要直接替換已產生的 `images/`**，否則 task 的來源／hash 會失效；重新選片應建立 `batch_002` 等新批次。HDR-derived 與 native SDR 應分批；shared_selection 可透過 `--include-demo` 匯出包含直升機的候選池並保留來源分組，舊 pilot 工具仍不可混合兩類場景。正式 held-out 批次入口尚需擴充。

4. **在 Original 上標註。** 匯入 `images.zip`，使用 `cvat_labels.json` 的四類 `car / building / traffic light / sign`，每個 instance 畫 polygon。沿用 [v0.4 語意規則](../../evaluation/ANNOTATION_PROTOCOL.md)；其中 720×1280 是舊 pilot 的尺寸，新批次以 `task.json` 的實際尺寸為準。保留原始檔名與座標，所有前處理分支共用這份 GT。模糊／僅可見亮點的號誌要另存 notes；不能把局部亮點當完整燈體輪廓。

匯出 **COCO instance segmentation**，保留原始 export 並將工作副本放在 `annotations/text/batch_001/annotations.coco.json`。CVAT 的 COCO 匯出可含 polygon 或 RLE；目前專案檢查器只接受 polygon，須檢查實際匯出。參見 [CVAT 官方 COCO 格式](https://docs.cvat.ai/docs/manual/advanced/formats/format-coco/)。

```bash
python -m evaluation.pilot inspect \
  --batch data/road_v1/text/batch_001_57 \
  --annotations data/road_v1/annotations/text/batch_001/annotations.coco.json
# Yun-Tong 完成逐圖人工複查後，填 review.json 的 status 與 reviewed_by，再執行：
python -m evaluation.pilot check \
  --batch data/road_v1/text/batch_001_57 \
  --annotations data/road_v1/annotations/text/batch_001/annotations.coco.json
```

5. **前處理與比較。** 先比較 Original、曝光 A、曝光 B、去反光；組合方法另記處理順序。將同名無損 RGB PNG 存入 `processed/text/<run_id>/<branch>/`，維持尺寸／座標。每個分支另存 manifest：來源影格 hash、輸出 hash、方法參數／程式版本、檔名映射及處理順序；Original manifest 不可拿來冒充處理後輸出的 hash。固定 SAM 3 revision、四個 prompts、候選門檻與環境；回報 per-class AP、mAP、相對 Original 的差異。少量調參資料上的分數仍屬 development；預測數增加不等於分割改善。

目前可以直接對新 prepared clip 跑原圖文字分割，輸出放新目錄：

```bash
python -m sam3_baseline run \
  --prepared data/road_v1/prepared/video01_candidates \
  --output outputs/road_v1/text_original_video01 \
  --model-dir models/sam3 --device mps
```

這會跑該 clip 的候選影格，**不是自動跑選定的 50 張標註包**。50 張的統一分支 runner 尚需將 batch／annotation 路徑參數化，並輸出評分器需要的 `pairs` 或新增 baseline 格式轉接器。`scripts/evaluate_mask_ap.py` 雖可指定 annotations，仍預設讀 pilot notes，且 scope 寫死 5 frames／1 session；不能直接拿它出正式 50 張報告。不要只改舊 config 的 batch 欄位就重跑 06。

## 第二階段：video segmentation tracking

使用連續短片段；50 張離散圖無法驗證 temporal tracking。先從每部選一段約 5–10 秒的連續片段，起始可用 10 fps 降低試跑成本，之後視需求固定到較高幀率；所有前處理分支必須用同一抽樣網格。這是實驗建議，不是已驗證的最佳幀率。

```bash
python -m sam3_baseline prepare \
  --input data/road_v1/raw/video_01.MOV \
  --output data/road_v1/tracking/video01_clip01 \
  --source-id video01 --start 10 --duration 10 --sample-fps 10 \
  --max-edge 1280 --color-policy hdr-to-sdr --hdr-peak-nits 1000 \
  --split development
```

這裡仍需依原片選正確 color policy。輸出 `frames/000000.png`… 與 manifest；前處理後保留完整順序、幀數、fps 與物件座標。僅將重編碼 MP4 用作預覽，模型與標註使用共同的 PNG 網格。

- **先固定初始化方式。** 要單獨測前處理對傳播的影響，可在所有分支使用同一人工首幀點／框／mask 及 IDs。若改由文字概念分割結果初始化，屬端到端另一個設定，須記錄初始物件差異，不能與人工初始化混成同一成績。
- 在 CVAT 建立連續序列，標記同一物件跨幀的 ID、可見／遮擋／離開畫面；可用 polygon track 並逐幀檢查插值。[CVAT polygon track 說明](https://docs.cvat.ai/docs/manual/advanced/annotation-with-polygons/track-mode-with-polygons/)、[CVAT video 格式](https://docs.cvat.ai/docs/dataset_management/formats/format-cvat/)。保留 video XML 原始匯出；即使 COCO 有 `track_id`，目前本專案 AP loader 也不會拿它計算 tracking。
- 評估固定物件的逐幀 mask IoU／邊界與可見區域品質、失追／恢復情形、閃爍及耗時；需要跨物件身份評分時，另外建立匹配與 ID metric。稀疏 GT 只能報所標影格的結果。只有疊圖影片時應稱為定性展示，不能當成 tracking accuracy。
- 凍結第一階段選出的前處理參數再測 tracking；記錄每部／每個 session 的結果。若用同一批素材同時調參與驗證，仍是 development。正式 test 需獨立 session；沒有獨立 session 就如實報告限制。

尚待後續實作：tracking runner 的資料路徑／初始化參數化、跨幀 GT loader 與評分。已完成新資料的固定色彩轉換與候選抽幀；尚未執行人工選片／標註、研究用曝光／去反光或 SAM 推論。
