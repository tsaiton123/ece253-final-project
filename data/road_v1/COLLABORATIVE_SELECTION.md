# 選圖分工與 CVAT 資料流程

**Current status:** the user finalized 57 annotated images (41 road, 16 helicopter)
with five labels including tree. Use [active_dataset.json](active_dataset.json)
and `text/batch_001_57/` for experiments. The original `batch_001` contained 58
images; `video02_candidates__000000.png` is explicitly excluded because it was
absent from the CVAT export. No follow-up annotation is required. The remaining
selection/packaging instructions describe the earlier collection workflow.

第一階段目標是**六部影片合計約 50 張**。**Gary 只負責看圖、挑圖並回報選中的檔名；Yun-Tong 負責其餘流程**，包含整理選片、去重與定稿、CVAT 打包、標註、檢查、匯出、前處理與實驗。候選圖保持 Original，研究用曝光／去反光在標註資料凍結後才分支處理。

## Gary：只看這三步

1. 開啟 [六部影片的候選圖片](https://drive.google.com/drive/folders/1WnokSB6qapfk8oeW_ugG7E3lpvgjnGUJ)，進入 `video01_candidates` 至 `video06_candidates`，直接預覽 PNG。可先看 [六張總覽](https://drive.google.com/drive/folders/1UHkCqVU-Ovxuc9e_73z3wVGRUmJhJYoG) 掌握場景，再回到完整候選圖片挑選。
2. 把想選圖片的**完整檔名**（例如 `video03_candidates__000018.png`）或該圖片的 Drive 連結記下來，交給 Yun-Tong。每行一張即可；檔名要包含影片編號。
3. 告知 Yun-Tong 已選完。Gary 的工作到這裡結束，下載、解壓縮、整理副本、執行程式與 CVAT 標註均由 Yun-Tong 處理。

挑選時涵蓋不同光照、反光、物體大小與類別，避免大量相鄰近似畫面；不要依 SAM 預測是否成功選片。約 50 張是最後合計目標，並非 Gary 個人的配額。

2026-11-16 已依使用者指示納入直升機並完成六部抽幀：**413 張、1 fps、720×1280**。01–06 依序為 217／5／54／82／31／24 張；01 保留 `helicopter_demo`，02–06 保留 `road_windshield`，可一起選約 50 張，成績須分場景呈現。02 僅約 5 秒，不需硬湊每部 8 張。詳見 [抽幀紀錄](extraction.json)。

Drive 的 `images_by_video/` 提供完整候選 PNG，按六部影片分開，可直接在線上挑圖。原本 7 個獨立 ZIP 移到 `archives/` 作離線備份，選圖不必下載或解壓。`previews/` 僅供快速總覽，不能拿縮圖作標註。

## 已建立的 Drive 工作區

[frames](https://drive.google.com/drive/folders/1ogZSgtJkm61D8fV24vvNuFlnDmyKA5_N) 內已建立：

| 位置 | 用途 |
|---|---|
| [images_by_video](https://drive.google.com/drive/folders/1WnokSB6qapfk8oeW_ugG7E3lpvgjnGUJ) | 完整 413 張 PNG，按六部影片分開；Gary 選圖入口 |
| [candidates_v1](https://drive.google.com/drive/folders/114I751oa_pAsgBPUis6-gdtjnb5iN2Af) | 候選圖、六張總覽與唯讀來源清單 |
| [archives](https://drive.google.com/drive/folders/1QPtQwBavbAx59mtUSxjcCritPsEQLQmn) | 原本 7 個獨立 ZIP，供離線備份／重建 |
| [selected/yun_tong](https://drive.google.com/drive/folders/1j_2S4cXE5rT_LENaAOuIcF6UiWwZV9le) | Yun-Tong 選中的圖 |
| [selected/gary](https://drive.google.com/drive/folders/1KGoXtYWcRh1jkms71DPfjsr9fhdgTH4w) | Yun-Tong 依 Gary 回報建立的原始 PNG 副本 |
| [cvat_packages](https://drive.google.com/drive/folders/1M_FlAc_erjainhWoXPgD_eKvoKadDaYp) | 原 58 張標註包；目前實驗使用本機定稿的 57 張清單 |

```text
frames/
  candidates_v1/
    images_by_video/
      video01_candidates/     # 217 張，直升機
      video02_candidates/     # 5 張，道路
      video03_candidates/     # 54 張，道路
      video04_candidates/     # 82 張，道路
      video05_candidates/     # 31 張，道路
      video06_candidates/     # 24 張，道路
    archives/*.zip            # 原始 7 個 ZIP 備份
    previews/                 # 六張總覽；不作標註輸入
    task.json                 # 候選圖片 → 來源影片、秒數、色彩、hash；不手動編輯
    README.txt
  selected/
    yun_tong/*.png             # 只放所選候選圖的副本
    gary/*.png                 # 由 Yun-Tong 依 Gary 的選圖清單整理
  cvat_packages/
    batch_001/                # 選片完成後才上傳
```

## Yun-Tong 1：維護候選池（本次已完成）

本次六部來源已完成檢查與登記，候選池位於 `outputs/road_v1/drive_frames/candidates_v1`，並由 `data/road_v1/linked/frames` 連結到該本機工作區。01、03–06 與既有 manifest 的來源 SHA256 相符；02 保留本機檔名與 SHA256，未猜測原始相機檔名。首次可直接進入選片步驟。

日後重建時依 [資料處理說明](README.md) 執行 `sam3_baseline prepare` 並登記 clips。重要片段若需要更細時間再補抽，建立新版本；原片資料與先前 pilot 均保留。

本次六個已登記的 clips 為 `video01_candidates` 至 `video06_candidates`（01 是 demo，02–06 是 development）。重建新版本的指令：

```bash
python -m evaluation.shared_selection candidates \
  --clip-id video01_candidates --clip-id video02_candidates \
  --clip-id video03_candidates --clip-id video04_candidates \
  --clip-id video05_candidates --clip-id video06_candidates \
  --include-demo --output outputs/road_v1/drive_frames/candidates_v2
```

這會匯出全部候選圖並統一命名，附 `task.json` 記錄實際來源與抽樣網格時間；不是自動選 50 張。`--include-demo` 明確允許直升機，且保留逐圖 scene／split，不把它改名為道路。本機保留工具原生的平面 `images/` 與 `task.json`。Drive 瀏覽版則把同一批 PNG 依 clip 分到 `images_by_video/<clip_id>/`，檔名、像素及 hash 均不變；這個分類版不直接用作 CLI 的 `--catalog`。保留本機原始候選池，後續整理選圖時即可直接核對。

若日後資料混有 HDR-derived 與 native SDR，分開建立候選池／CVAT batches，各自設定數量；合計約 50 張。本次六部均為 HDR-derived。工具不接受 held-out test 資料，沒有把相同拍攝 session 切成 test 的捷徑。

## Yun-Tong 2：整理 Gary 與自己的選片

Gary 可以先選，Yun-Tong 也可以同時挑選；不必等另一人完成。Gary 交回完整檔名或圖片連結後，由 Yun-Tong 對照候選池，把原始 PNG 副本放到 Drive `selected/gary/`；自己的選圖放到 `selected/yun_tong/`，並整理同一份本機選片區。若 Gary 直接放好了所選 PNG 副本，也沿用該選片區即可。

- 保留候選原圖；選片區放副本，不移走候選圖，不用 shortcut，不截圖、不重存 JPEG、不改亮度／尺寸。
- 原始檔名盡量保留。若 Drive 加了「副本」前綴，工具可用唯一 hash 找回原圖；若對應不唯一會要求恢復原檔名。
- 兩人選到同一張只算一張，打包器保留兩人的名字。Yun-Tong 統一取捨近似畫面與場景比例，確認六部合計約 50 張；02 只有 5 張候選，不設每部相同配額。
- 最終採用的 Gary 選圖放在 `selected/gary/`，即使由 Yun-Tong 代為整理，選片者仍是 Gary。`selected/` 根目錄不直接放 PNG，選圖文字清單另存，不放入圖片目錄。

候選清單只讀，每人的最終選片以 `selected/<名字>/` 的 PNG 為準。Gary 不需維護 JSON、試算表或執行任何程式。

## Yun-Tong 3：檢查、定稿與凍結

Gary 回報選片完成後，由 Yun-Tong 確認最終清單，暫停變更並等待 Drive 同步完成。本機目前已有 `linked/frames` 與候選池；可依完整檔名從本機候選池複製原圖，或下載兩個選片區的 PNG，放到 `outputs/road_v1/drive_frames/selected/<名字>/` 再執行 inventory。這個本機連結不會自動同步 Drive。

只有換電腦負責打包時，才需要把 Drive 六個影片資料夾的 PNG（或 `archives/` 7 包內的 `images/`）合併到本機平面目錄 `frames/candidates_v1/images/`，再下載 Drive 的完整 `task.json` 到 `frames/candidates_v1/task.json`；兩人的選圖放在 `frames/selected/<名字>/`。不要拿單一下載包的 `frame_inventory.json` 代替完整 `task.json`。建立本機連結後執行 inventory（原本電腦的既有連結不用重建）：

```bash
python scripts/link_road_data.py link frames '/path/to/downloaded/frames'
python -m evaluation.shared_selection inventory \
  --catalog data/road_v1/linked/frames/candidates_v1 \
  --selected data/road_v1/linked/frames/selected
```

`inventory` 是唯讀檢查，顯示上傳份數、唯一 frame 數、合併的重複選片、各影片／各選片者數量，以及不同 frame IDs 卻有完全相同 PNG 的情況。來源影片數以原片 SHA256 判定，不以名稱猜測。`--catalog` 也可指向上一步保留的本機候選池，無須重新下載全部候選圖片。

數量／場景都確認後：

```bash
python -m evaluation.shared_selection freeze \
  --catalog data/road_v1/linked/frames/candidates_v1 \
  --selected data/road_v1/linked/frames/selected \
  --expected-count 50 --expected-videos 6 \
  --output data/road_v1/text/batch_001
```

若 Yun-Tong 定稿為 48 張，就明確改成 `--expected-count 48`。不會為了湊 50 張自動新增、丟棄或重抽圖片。不同 frame IDs 的完全相同 PNG 必須先人工去掉重複時間點再 freeze；近似畫面不會被自動偵測。

工具會檢查 PNG／hash／尺寸、保留來源與選片者、核對打包前後的本機選片清單。它**不會驗證尚未下載的 Drive 變更**，所以仍需 Yun-Tong 確認選圖完成並同步後才凍結。未知圖片、漏下載、選片目錄內的 ZIP／JPEG、同名不同內容會報錯，不會靜默忽略。

輸出內容：

| 檔案 | 用途 |
|---|---|
| `images.zip`、`images/` | 同一批固定 PNG；ZIP 只包含圖片 |
| `cvat_labels.json` | `car / building / traffic light / sign` 四類設定 |
| `task.json` | 每圖來源／時間／hash、選片者、凍結版本 |
| `selection_report.json` | 選片去重與數量報告 |
| `review.json` | 每圖初始 `pending`，標註後人工填寫 |
| `CVAT_IMPORT.md` | CVAT 匯入步驟 |
| `package_manifest.json` | ZIP 與配套檔案 hashes；狀態為等待標註 |

由 Yun-Tong 把整個 `batch_001/` 上傳 Drive `cvat_packages/`，後續標註及實驗使用此固定版本。新增選片另建 `batch_002`；已開始標註的 batch 不再更換影像。這是待標註素材包，不是已完成的 COCO 標註，也不是 CVAT task backup。

## Yun-Tong 4：CVAT 標註、檢查與匯出

由 Yun-Tong 在 CVAT 建立一個 image task，Data 上傳 `images.zip`，Labels 的 Raw 貼入 `cvat_labels.json`。若 task 屬於 project，先在 project 設相同四類。建議排序固定 lexicographical、frame step 1；segment size 可設為本批張數、overlap 0，集中為一個 job。Yun-Tong 完成所有 instance polygons 並逐圖複查，在 `review.json` 記錄實際檢查者；不宣稱已完成獨立雙人審核。這些是 CVAT 的 task／job 設定，詳見 [官方 Tasks 說明](https://docs.cvat.ai/docs/workspace/tasks-page/)。

每個 instance 畫 polygon，所有前處理版本共用原圖座標；遵守 [annotation protocol](../../evaluation/ANNOTATION_PROTOCOL.md)。完成後由**整個 Task** 匯出 COCO 1.0 instances，確保涵蓋整批影像。保留原始 ZIP，把其中的 instances JSON 作工作副本存到 `data/road_v1/annotations/text/batch_001/annotations.coco.json`。[CVAT 匯出說明](https://docs.cvat.ai/docs/dataset_management/export-datasets/)

```bash
python -m evaluation.pilot inspect \
  --batch data/road_v1/text/batch_001_57 \
  --annotations data/road_v1/annotations/text/batch_001/annotations.coco.json
# 人工確認後更新目前批次連結的 review.json，再執行：
python -m evaluation.pilot check \
  --batch data/road_v1/text/batch_001_57 \
  --annotations data/road_v1/annotations/text/batch_001/annotations.coco.json
```

未標註前不建立空 `annotations.coco.json`。目前檢查器接受 polygon，不接受 RLE／boxes-only；可見亮點等局部參考另以與 COCO hash 綁定的 notes 記錄。此流程不載入 SAM、不改 GT，也尚未執行 50 張前處理成效評估。

## Yun-Tong 5：前處理與後續實驗

完成標註檢查後，依 [資料處理說明](README.md) 產生曝光／去反光分支，先測 text concept segmentation，再準備連續片段測 video segmentation tracking。Gary 本次資料流程的責任僅限選圖；其餘操作均由 Yun-Tong 負責。約 50 張資料集仍須等人工選圖與標註完成，不能把候選池當成已標註資料。
