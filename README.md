# ECE 253 Final Project

**Nighttime Road Object Segmentation through Windshields: Exposure Adjustment and Reflection Removal for SAM 3**

Yun-Tong Tsai · Gary Weng

本 repository 收錄目前的 project proposal、SAM 3 基礎流程與四種功能示範。研究目標是比較曝光調整／去反光是否改善固定 SAM 3 的下游分割；**目前完成的是 baseline 與功能示範，尚未完成 enhancement 比較、人工標註或 mAP 評估**。

現有示範素材是直升機內隔玻璃拍攝的夜景，不是 proposal 規劃中的汽車前擋風玻璃 benchmark。

## 先看成果

| 文件 | 內容 |
|---|---|
| [01 文字概念分割](notebooks/01_text_concept_segmentation.ipynb) | `building`、`sky`、`person`、`car` 的 masks 與失敗案例 |
| [02 視覺提示分割](notebooks/02_visual_prompt_segmentation.ipynb) | 正點、框、正負點，三種選取球形建築的方式 |
| [03 自動 mask 生成](notebooks/03_automatic_mask_generation.ipynb) | 32×32 全圖自動點網格，沒有文字類別或自動 descriptor |
| [04 影片分割與追蹤](notebooks/04_video_segmentation_tracking.ipynb) | 首幀選兩個物件，以 temporal memory 維持跨幀 ID |
| [LaTeX 原始碼](latex/main.tex) / [proposal PDF](latex/proposal.pdf) | 已加入 SAM 3 下游任務的最新版 proposal，含 Gary 的去反光方法 |
| [追蹤影片](results/tracking.mp4) / [原始抽樣預覽](data/sample_clip/original_preview.mp4) | 同一段第 40–50 秒、1 fps 的 10 秒預覽 |

notebook 保留實際執行的 PNG 與數值輸出，GitHub 可直接閱讀。重複嵌入的 MP4 改成共用檔案連結；若 GitHub 不直接播放，下載 MP4 查看。

![SAM 3 tracking at four sampled times](results/tracking_contact_sheet.png)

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

與功能探索 notebook 分開，baseline 固定提示詞 `car`、`person`、`traffic light`，逐幀獨立分割、不使用人工點框或 tracking：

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

13 項 baseline 測試涵蓋色彩／抽樣處理、mask 後處理、空預測、候選保存與失敗狀態；repository 檢查驗證 notebook、範例影格 hashes、LaTeX 依賴、攜帶式路徑與檔案大小。原始 notebook 的四種真實 MPS 推論已執行並保存，整理 repo 時未修改預測。

[UPLOAD_MANIFEST.md](UPLOAD_MANIFEST.md) 列出上傳與排除的項目。3.2 GiB 權重、222 MiB 原始 MOV、虛擬環境、快取、憑證、重複草稿與暫存推論檔均不收錄。

## 來源

- [Meta SAM 3](https://github.com/facebookresearch/sam3) / [模型卡](https://huggingface.co/facebook/sam3)
- [Transformers SAM3 Tracker](https://huggingface.co/docs/transformers/model_doc/sam3_tracker)
- [Transformers SAM3 Tracker Video](https://huggingface.co/docs/transformers/model_doc/sam3_tracker_video)
- LaTeX 模板來源與素材說明見 [latex/README.md](latex/README.md)、[data/README.md](data/README.md)。
