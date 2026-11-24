# ECE 253 Final Project

**Nighttime Road Object Segmentation through Windshields: Exposure Adjustment and Reflection Removal for SAM 3**

Yun-Tong Tsai · Gary Weng

**2026-11-23 shared handoff:** [ACDC train400 notebook](mutual/03_acdc_train400_benchmark.ipynb)
is paused pending Gary's AI reflection method. See the [integration/run guide](mutual/DATA_SHARING_PIPELINE.md#6-garys-ai-method-and-shared-benchmark-handoff)
and [53-frame matched partial analysis](mutual/README.md#paused-run-analysis-53-matched-frames).
Current primary metrics are semantic IoU and pooled mIoU; older pilot descriptions
below retain their historical scope.

本 repository 收錄 project proposal、SAM 3 基礎流程與四種功能示範，以及 Yun-Tong 的資料與曝光工作區。研究目標是比較曝光調整／去反光是否改善固定 SAM 3 的下游分割；**目前完成 baseline、功能示範、五張道路影格的 prompt 檢查、A／B 固定設定小樣本測試，並收到人工標註草稿；尚未完成正式調參、完整 GT 或 held-out mAP 評估**。

01–04 使用直升機內隔玻璃拍攝的夜景；新增 05 使用汽車前擋風玻璃道路影片。兩者都由 HDR 轉成 SDR 工作影格，不是 proposal 預定的新拍 native-SDR 主測試集。

## 先看成果

| 文件 | 內容 |
|---|---|
| [01 文字概念分割](notebooks/01_text_concept_segmentation.ipynb) | `building`、`sky`、`person`、`car` 的 masks 與失敗案例 |
| [02 視覺提示分割](notebooks/02_visual_prompt_segmentation.ipynb) | 正點、框、正負點，三種選取球形建築的方式 |
| [03 自動 mask 生成](notebooks/03_automatic_mask_generation.ipynb) | 32×32 全圖自動點網格，沒有文字類別或自動 descriptor |
| [04 影片分割與追蹤](notebooks/04_video_segmentation_tracking.ipynb) | 首幀選兩個物件，以 temporal memory 維持跨幀 ID |
| [05 道路資料與標註檢查](yun_tong/notebooks/05_dataset_review.ipynb) | CPU 可跑：五張原圖、46 個 polygons 的格式／數量、局部號誌參考與人工審核狀態 |
| [05b 四詞 × 五圖概念檢查](yun_tong/notebooks/05b_prompt_sanity_check.ipynb) | 20 組真實 SAM 3 文字推論，保留數量、分數、逐物件疊圖；不是 GT 或 AP 評估 |
| [06 Classical exposure](yun_tong/notebooks/06_classical_exposure.ipynb) | 初輪固定 SAM 3；新增 A／B 各九組 CPU 曝光預覽與亮度差圖，未計算 AP |
| [07 Local filter sensitivity](yun_tong/notebooks/07_local_filter_sensitivity.ipynb) | 固定 gamma=0.85、a=2；radius／regularization 九組 CPU 比較，含亮度基底與差圖 |
| [LaTeX 原始碼](latex/main.tex) / [proposal PDF](latex/proposal.pdf) | 已加入 SAM 3 下游任務的最新版 proposal，含 Gary 的去反光方法 |
| [追蹤影片](results/tracking.mp4) / [原始抽樣預覽](data/sample_clip/original_preview.mp4) | 同一段第 40–50 秒、1 fps 的 10 秒預覽 |

notebook 保留實際執行的 PNG 與數值輸出，GitHub 可直接閱讀。重複嵌入的 MP4 改成共用檔案連結；若 GitHub 不直接播放，下載 MP4 查看。

![SAM 3 tracking at four sampled times](results/tracking_contact_sheet.png)

## Yun-Tong 的工作入口

目前自製資料集定稿為 **57 張、五類（含 tree）、524 個標註**。從 [Drive 下載 v1](https://drive.google.com/file/d/1kWxLyeO0ofshBCZj-BhNFgM9hCiT9Etl/view?usp=drivesdk)，依 [資料交接與共同實驗流程](mutual/DATA_SHARING_PIPELINE.md) 解壓、驗證並放入 `data/external/self_collected57_v1/`。41 張道路與 16 張直升機保留各自的場景分組；所有方法使用相同圖片與 GT。來源、選片與版本紀錄見 [data/road_v1](data/road_v1/README.md)，後續共用五類 benchmark 尚待執行。

[個人工作區](yun_tong/README.md) 將曝光程式與實驗 notebook 放在 `yun_tong/`，共用的資料、`sam3_baseline/`、`evaluation/` 與 LaTeX 留在根目錄。

目前請先用 [標註規則](evaluation/ANNOTATION_PROTOCOL.md) 試標 [五張道路圖片](data/pilots/road_pilot_001/images/)，類別是 `car`、`building`、`traffic light`、`sign`。05 會建立可匯入標註工具的本機 ZIP。五張均為待審核的 development candidates，暫時歸為同一 session；沒有 held-out test，也不保證四類皆有可用實例。

05 只需 `.[notebooks]` 依賴，不需要模型、GPU 或 Hugging Face 登入。它會驗證圖片與標註狀態；repo 已新增 [mask AP 評分器](evaluation/mask_ap.py)，05 本身仍只做資料檢查；06／07 的新曝光參數網格尚未執行 AP 評分。原有 01–04 的用途與執行結果保持不變。

05b 沿用 01 的文字分割方式，對五張道路圖片跑固定四個 prompts。重跑推論需要本機 SAM 3 權重；若設 `RUN_INFERENCE=False`，可直接讀取 repo 中的 [保存結果](results/road_prompt_check/README.md)，不載入模型。五張已用於 development 概念檢查，不能當成未看過的 test；人工標註仍依目標規則，不能配合模型漏檢改答案。

2026-11-13 更新版已匯入 [46 個人工 polygons 與逐圖檢查報告](data/annotations/road_pilot_001/README.md)：car 15、building 8、traffic light 3、sign 20。建築已補標，缺少 mask 的旋轉框已修正，格式檢查通過；人工完整性複核與正式評分仍待完成。

06 的 A／B 實作位於 [yun_tong/exposure](yun_tong/exposure/README.md)，設定見 [classical_pilot.json](yun_tong/configs/classical_pilot.json)。`RUN_SAM3=True` 重跑實際推論，`False` 則重跑 CPU 曝光並讀取保存的 SAM 結果。Original 重用 05b 前會核對來源、模型與環境；更換 backend 或推論套件版本請設 `REUSE_ORIGINAL=False`。這輪不是九組參數搜尋或最終 test 成績，結果見 [06 比較紀錄](results/classical_exposure/README.md)。

06 第 8–11 節另完成 [proposal 全網格 CPU 比較](results/classical_exposure_grid/README.md)：兩方法 × 九組參數 × 五張圖，共 90 張處理影像與 20 張九宮格。可直接從第 8 節執行，不需載入 SAM。此網格尚未執行下游推論或選出最佳參數。

07 進一步測試 radius 16／32／64 × regularization 0.001／0.01／0.1，固定 gamma=0.85、a=2，共 45 張 local 輸出。可用 `RUN_CPU=False` 讀保存結果；[07 診斷紀錄](results/local_filter_sensitivity/README.md) 包含基底、RGB 與相對 original／global 的差圖。這是額外的 local 敏感度分析，沒有選出最佳參數或新增 SAM 推論。

目前四類固定使用 `car / building / traffic light / sign`。2026-11-13 [標註規則 v0.4](evaluation/ANNOTATION_PROTOCOL.md) 依使用者澄清將 sign 定為包含道路標誌與商業招牌的廣義標牌。外殼不可辨的兩個號誌保留可見亮點並另註記為局部參考，不猜畫外殼，也不直接當完整燈體 GT 評分。類別 IDs、prompts、圖片與舊推論不變；protocol 版本獨立保存。舊示範中的 person 預測保留為歷史結果。

## 安裝與重跑 notebook

需要 Python 3.12，以及 PATH 中的 FFmpeg／ffprobe（需支援 zscale、tonemap、libx264）。實測環境為 Apple M4 Pro、24 GiB、MPS、FP32；其他硬體的速度／相容性尚未在此專案量測。

```bash
git clone https://github.com/tsaiton123/ece253-final-project.git
cd ece253-final-project
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[inference,notebooks]'
source .venv/bin/activate
export HF_HOME="$PWD/.cache/huggingface"
```

先到 [Meta SAM 3 模型頁](https://huggingface.co/facebook/sam3)取得存取權，再在自己的環境登入並下載固定 revision。權重與登入資料不在 repository 中。

```bash
hf auth login
python -m sam3_baseline download-model --model-dir models/sam3
python -m sam3_baseline doctor --model-dir models/sam3
IPYTHONDIR="$PWD/.cache/ipython" python -m ipykernel install \
  --prefix .venv --name sam3-demos --display-name 'Python (SAM 3 demos)'
jupyter lab notebooks
```

選擇 **Python (SAM 3 demos)** kernel，依序 Run All。每份 notebook 可獨立執行，建議一次執行一份。示範影格已包含於 `data/sample_clip/`，不需要下載原始 MOV。

模型固定為 `facebook/sam3`，revision `3c879f39826c281e95690f02c7821c4de09afae7`；不是 SAM 3.1。notebook 僅讀本機權重，每次執行的新結果存入被 Git 忽略的 `outputs/notebook_demos/`。

命令列批次執行並產生本機 HTML：

```bash
python scripts/execute_demo_notebooks.py
```

完整 Mac 套件版本保存在 [notebook 環境鎖定檔](requirements-lock-notebooks-macos.txt)；此檔不是跨平台 CUDA 安裝清單。

## 固定的研究 baseline

與功能探索 notebook 分開，baseline 固定提示詞 `car`、`building`、`traffic light`、`sign`，逐幀獨立分割、不使用人工點框或 tracking：

```bash
python -m sam3_baseline run \
  --prepared data/sample_clip \
  --output outputs/baseline_001 \
  --model-dir models/sam3 --device mps
```

CUDA／CPU 環境請明確指定對應裝置。輸出包含獨立 masks、候選分數、預測紀錄、計時及 MP4。設定見 [configs/baseline.json](configs/baseline.json)。輸出目錄必須尚未存在。

## 本次示範結果

- 文字模式、第 40 秒、展示門檻 0.5：20 個 `building`、1 個 `sky`、1 個 `person`、0 個 `car` 預測。`person` 覆蓋使用者確認的直升機內遮擋物，屬於誤判。
- 視覺提示模式：三種提示各產生 3 個候選，展示預測品質最高者。框提示的輪廓較大，並非證明框一定更準。
- 自動模式：32×32 網格、品質門檻 0.88、穩定度門檻 0.95，保留 5 個 masks、約 4.27% 像素覆蓋率。這不是物件總數或準確率。
- 影片模式：兩個人工首幀提示、10 張影格、持續 IDs 1／2。球形建築持續可見；綠色建築在邊界及遮擋下的 mask 面積減少。

詳細參數、模型檔案 hashes、硬體與計時在 [results/summary.json](results/summary.json)。目前沒有人工 ground truth，因此沒有 precision、recall、mAP 或 tracking accuracy 成績。

## LaTeX

入口為 [latex/main.tex](latex/main.tex)，連同 `references.bib`、`spconf.sty`、`IEEEbib.bst` 與兩張必要圖片一起收錄。文件明確是 **revised project proposal**，不是已完成的 final report。

```bash
mkdir -p build/latex
tectonic --outdir build/latex latex/main.tex
```

或將 `latex/` 的全部內容上傳 Overleaf，以 `main.tex` 為入口、pdfLaTeX 編譯。已編譯 PDF 為 4 頁，包含 references。

## 測試與檔案選擇

```bash
python -m unittest discover -s tests -v
python scripts/check_repository.py
```

測試涵蓋 baseline、M1 標註格式／審核及 A／B 曲線、guided filter 獨立參考、identity、範圍與輸入檢查。Repository 檢查驗證八份 notebook、範例影格 hashes、20 組道路 prompt 結果、80 組曝光分支比較紀錄、LaTeX 依賴與可攜檔案。保存的計數是模型預測，尚無 AP 成績。

[UPLOAD_MANIFEST.md](UPLOAD_MANIFEST.md) 列出上傳與排除的項目。3.2 GiB 權重、完整原始 MOV、虛擬環境、快取、憑證、重複草稿與暫存推論檔均不收錄。

## 來源

- [Meta SAM 3](https://github.com/facebookresearch/sam3) / [模型卡](https://huggingface.co/facebook/sam3)
- [Transformers SAM3 Tracker](https://huggingface.co/docs/transformers/model_doc/sam3_tracker)
- [Transformers SAM3 Tracker Video](https://huggingface.co/docs/transformers/model_doc/sam3_tracker_video)
- LaTeX 模板來源與素材說明見 [latex/README.md](latex/README.md)、[data/README.md](data/README.md)。
