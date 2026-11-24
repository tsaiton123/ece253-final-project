# Yun-Tong 的曝光工作區

個人曝光程式與實驗 notebook 放在這裡。共用的 `sam3_baseline/`、`evaluation/`、資料與 LaTeX 保持在 repo 根目錄；現有 SAM 3 notebook 01–04 保留在根目錄的 `notebooks/`。

## Current: Exposure-slot demo

[08_exposure_slot_demo.ipynb](notebooks/08_exposure_slot_demo.ipynb) runs the official frozen **MSEC 2-level** checkpoint on one member of the released 57-image self-collected dataset (`video03_candidates__000025.png`) and the existing ACDC example (`GOPR0351_frame_000233_rgb_anon.png`). It compares **Original / A / B / Exposure-slot** at native resolution, without resizing or tiling. The notebook includes executed RGB comparisons, frozen SAM 3 inference on all four branches, GT overlays, per-prompt masks, runtime observations and provenance.

Use the existing **Python (SAM 3 demos)** kernel. `RUN_INFERENCE=True` reruns enhancement; `RUN_SAM3=True` performs all 32 SAM prompt calls. Both default to `False`. `RUN_METRICS=True` (default) converts GT and scores the saved native masks on CPU; set all three switches to `False` to display saved results without model weights, raw masks or GT files. Setup and artifact details are in the [demo results README](results/exposure_slot_demo/README.md). The official checkpoint passed strict loading and CPU/MPS agreement checks on this Mac; no training or fine-tuning was performed.

This two-image demonstration now includes **per-class semantic IoU and mIoU**, along with GT / Original + SAM / A + SAM / B + SAM / Exposure-slot + SAM figures and eight per-prompt inspection grids. All 57 self-collected semantic GT maps were derived using explicit foreground/ignore rules, while scores cover only the two demo inputs and four prompts. Self-collected results are provisional against the supplied polygons; independent annotation review remains pending. No instance AP or clean-target quality score is computed. Following [the evaluation plan](../evaluation/semantic_evaluation_plan.json), the next step is shared-manifest inference and pooled dataset scoring. Five-class self-collected evaluation still requires shared prompt/evaluator support for `tree`.

## Shared ACDC training pilot

The five-branch ACDC experiment compares both team members' methods and now lives in [mutual/02_acdc_train_benchmark.ipynb](../mutual/02_acdc_train_benchmark.ipynb). Its shared runner, fixed selection, results and resume instructions are documented in [mutual/README.md](../mutual/README.md). The completed 20-image train pilot and its 400 predictions were preserved during relocation.

The full **400-image night/train** notebook is [mutual/03_acdc_train400_benchmark.ipynb](../mutual/03_acdc_train400_benchmark.ipynb). It adds Exposure-slot as a sixth branch, reuses verified pilot predictions when compatible, and supports interruption/resume through preprocessing, SAM inference and pooled semantic scoring. The run is paused at the user's request pending Gary's AI-based branch: 2,400 prepared inputs and 1,655 prompt predictions are saved. `RUN_PIPELINE=False` now prevents further model execution. Full-dataset scoring remains incomplete.

Exposure-specific implementations and individual experiments remain in this workspace; combined exposure/reflection comparisons belong in `mutual/`.

## Earlier five-image pilot

開啟 [05_dataset_review.ipynb](notebooks/05_dataset_review.ipynb)，查看第一批五張道路候選影格及人工審核狀態。這份 notebook **只需 CPU，不載入 SAM 3 或 Exposure-slot**。

05 已更新並用目前 46 個 polygons 完整執行，可直接 Run All。它會顯示匯出數量、v0.4 的局部號誌註記與人工 review；pending review 會顯示未核准，不再中斷 notebook，也不自動核准 GT。格式錯誤或註記與標註檔不相符仍會停止。保存的本機 HTML 位於 `outputs/yun_tong/m1_review/05_dataset_review.html`。

接著看 [05b_prompt_sanity_check.ipynb](notebooks/05b_prompt_sanity_check.ipynb) 的四詞 × 五圖結果，再進行人工試標。已發現 sign 會抓到店家招牌、car 可能包含車內區域、traffic light masks 會帶入光暈；[目視檢查紀錄](../results/road_prompt_check/README.md) 列出具體圖片、mask IDs 與分數。

2026-11-13 已匯入更新版 v2 的 46 個 polygons，建築已補標、旋轉框已改成 polygon，結構檢查通過。依使用者澄清，sign 納入商業招牌；外殼看不清的號誌保留可見亮點並註記為局部參考。現在依 [匯入檢查報告](../data/annotations/road_pilot_001/README.md) 做完整性複核及分支疊圖比較；不需刪除商業招牌或猜畫號誌外殼。正式 AP 的局部參考處理仍待完成。

2026-11-11：已檢視使用者新增的五段 MOV。從 IMG_6078、IMG_6079、IMG_6080、IMG_6088 選出五張工作影格；IMG_6076 的受檢視畫面動態模糊較重，留待之後複查。使用者確認目前素材無可用行人，研究類別改為 car／building／traffic light／sign；五張仍待人工標註。

原片均為 HLG／BT.2020、Dolby Vision 8.4 base layer，經既有固定 Hable 流程轉為 720×1280 SDR 工作影格，列為 **hdr_derived development pilot**。這批不能冒稱 proposal 預定的新拍 native-SDR 測試資料。

拍攝時間接近，暫時保守歸入同一個 `night_drive_dev_01`，沒有從這批影格隨機切出 test set。後續須用獨立拍攝 session 建立 held-out test。

## 第一批人工標註

1. 閱讀 [標註規則](../evaluation/ANNOTATION_PROTOCOL.md)。
2. 圖片在 [`data/pilots/road_pilot_001/images/`](../data/pilots/road_pilot_001/images/)。本機另已產生同一資料夾上層的 `images.zip`，可直接匯入標註工具；ZIP 不進 Git。
3. 設定四個類別 `car`、`building`、`traffic light`、`sign`；本次先用 polygon 標註每個可見物件。
4. 將 COCO instances JSON 保存為 `data/annotations/road_pilot_001/annotations.coco.json`。
5. 在 [`review.json`](../data/pilots/road_pilot_001/review.json) 對每張圖填寫 `annotated`／`empty`／`needs_review` 與 `reviewed_by`。不能把未查看的圖標成 empty。
6. 執行下方檢查；你與 Gary 再交叉確認輪廓與類別。

在 repo 根目錄、啟用專案環境後：

```bash
python -m evaluation.pilot check \
  --batch data/pilots/road_pilot_001 \
  --annotations data/annotations/road_pilot_001/annotations.coco.json
```

目前檢查是 **polygon 格式與人工審核完整性**，不計算 AP，也不能自動判斷畫的輪廓是否正確。上述 M1 格式檢查器仍拒絕未支援的 RLE masks、crowd 與 ignore 標註；新增的 mask AP 評分器另提供局部號誌 reference 的 ignore／strict／drop 比較。需要這些格式時先補支援，再擴大標註，避免默默把不支援的資料當背景。

## 工作區結構與狀態

| 位置 | 用途／狀態 |
|---|---|
| `notebooks/05_dataset_review.ipynb` | 已建立並執行：資料來源、五張候選圖、標註狀態、下一步 |
| `notebooks/05b_prompt_sanity_check.ipynb` | 四個詞 × 五張圖片的真實 SAM 3 概念檢查；分數與疊圖不是 GT |
| `notebooks/06_classical_exposure.ipynb` | Original／gamma-only／A／B 固定設定比較、CPU 正確性診斷與 SAM 3 推論；未計算 AP |
| `notebooks/07_local_filter_sensitivity.ipynb` | 固定 gamma=0.85、a=2，九組濾波參數的基底與曝光診斷；CPU，無 AP |
| `notebooks/08_exposure_slot_demo.ipynb` | Executed frozen MSEC 2-level + SAM 3 on two images; RGB, GT and predicted-mask comparisons |
| `slot_demo.py`／`configs/exposure_slot_demo.json` | Fixed inputs, asset hashes, enhancement provenance and RGB comparisons for notebook 08 |
| `slot_sam_demo.py`／`configs/exposure_slot_sam_demo.json` | Frozen four-class SAM 3, verified GT, raw native masks and combined/per-prompt comparisons |
| `slot_semantic_demo.py`／`configs/exposure_slot_semantic_demo.json` | CPU scoring of saved predictions, 57-image semantic GT conversion, overlap audits and per-class IoU/mIoU |
| `local_sensitivity.py`／`configs/local_sensitivity.json` | 07 的可重現執行器與固定探索網格 |
| `exposure/` | A 全域曲線、B self-guided base/detail，以及 frozen Exposure-slot adapter (`slot.py`) |
| `configs/classical_pilot.json` | 06 的單組四分支設定；未依準確率調參 |
| `configs/pilot.json` | 五張試標 → 20–30 張 development pilot 的規則 |
| `configs/initial_batch.json` | 本批影格選擇與排除原因 |
| `configs/exposure_plan.json` | Proposal 的參數規劃，不是已選出的最佳參數 |
| `../evaluation/` | 兩人共用的資料／標註檢查與新增的 mask AP 評分器；正式評估仍待完成 |
| `../outputs/yun_tong/` | 本機檢查圖、HTML、實驗輸出，Git 忽略 |

06 與 07 已建立；07 用於 local 濾波敏感度分析。ACDC train 的五分支 semantic mIoU 實驗已移至共用的 mutual/02。08 已完成 Exposure-slot 小型示範、57 張 semantic GT 衍生轉換，以及兩張示範圖的 IoU／mIoU。人工標註獨立複核、Exposure-slot 完整資料集評估與正式參數搜尋仍待完成。

## 共用環境與模型

從 repo 根目錄啟動 Jupyter：

```bash
jupyter lab yun_tong/notebooks
```

先沿用主 README 的共用 Python 環境與模型下載方式；05 不需要權重。曝光方法優先共用環境，只有實際發生 Exposure-slot 套件衝突時才另建環境。模型權重不複製到個人資料夾。

05b 重跑時預設讀 `models/sam3`，亦可用 `SAM3_MODEL_DIR` 指定共用模型位置。設 `RUN_INFERENCE=False` 會讀 repo 保存結果，不載入模型；原始 NPZ 候選 masks 留在本機 `outputs/yun_tong/prompt_check/`。人工標註要以原圖及約定為準，並交叉審核漏標，避免只沿著模型輪廓畫。

06 使用相同環境；`RUN_SAM3=False` 只重跑 CPU 曝光並讀保存推論。預設模型位置依序為 `SAM3_MODEL_DIR`、repo 的 `models/sam3` 或既有相鄰 `sam3-baseline/models/sam3`。更換 device backend／推論套件時關閉 `REUSE_ORIGINAL`。完整輸出留在 `outputs/yun_tong/classical_exposure/`，精選 [06 結果](../results/classical_exposure/README.md) 隨 Git 保存。

M1 已有資料準備、審核工具與新增的 `evaluation/mask_ap.py` 評分器；人工 GT 完整性複核與正式 baseline 評分仍待完成。06／07 新參數網格沒有執行 AP 評估。

06 第 8–11 節已完成 global／local 各九組的 [完整 CPU 網格](../results/classical_exposure_grid/README.md)。執行器為 `classical_grid.py`；可單獨從第 8 節開始，不需前面的模型初始化。這是參數預覽，正式 development SAM／AP 搜尋尚待完成。
