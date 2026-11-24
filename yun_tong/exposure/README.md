# Exposure methods

[classical.py](classical.py) 實作 proposal 的 A 全域 gamma／高光曲線與 B self-guided base/detail 方法。實驗入口是 [06 notebook](../notebooks/06_classical_exposure.ipynb)；[pilot.py](pilot.py) 處理可重現輸出、固定 SAM 3 推論與 Original cache 驗證。[slot.py](slot.py) now wraps the frozen official Exposure-slot model; see [notebook 08](../notebooks/08_exposure_slot_demo.ipynb).

## Frozen Exposure-slot

The adapter verifies pinned source/checkpoint SHA-256 hashes, imports the unmodified official two-level architecture, and strictly loads `MSEC_level2.pth`. It uses evaluation mode, disables parameter gradients and executes under `torch.inference_mode()`. Missing or changed assets fail explicitly; no random-weight fallback is allowed.

Inputs are RGB float32 in `[0,1]`, without ImageNet normalization. Reflect-padding to multiples of four and cropping the output preserve the original grid; no resizing or tiling is used. The second argument to the official inference call is an auxiliary placeholder, not a clean-image GT target. Output is clamped to `[0,1]`. Checkpoint/source revisions, clipping diagnostics, device, package versions and synchronized timings are saved by [slot_demo.py](../slot_demo.py).

```python
from yun_tong.exposure.slot import ExposureSlot

model = ExposureSlot(repo_root, device="auto")
enhanced, diagnostics = model.enhance(image_rgb_float32)
```

Run `python scripts/setup_exposure_slot.py` from the repository root to obtain the verified official assets. Add only `requirements-exposure-slot.txt` to the existing inference environment. Notebook 08 passed a real-checkpoint CPU/MPS numerical comparison on an odd-sized input and ran both fixed real images on MPS. This establishes local inference compatibility, not downstream accuracy.

## Classical A/B API

```python
from yun_tong.exposure import ExposureConfig, enhance

# image: H×W×3、RGB float32、[0,1]，display-encoded BT.709 工作影格
config = ExposureConfig(method="local", gamma=0.85, highlight_strength=1.0)
enhanced = enhance(image, config)
```

輸入不會被修改；輸出保持同高寬、RGB float32 與 `[0,1]`，沒有裁切、縮放、反光移除或新增銳化。不能輸入 uint8 或帶 NaN 的陣列，避免隱式改變輸入尺度。SAM 3 推論前另統一 round 成 RGB uint8 PNG；這個量化步驟有明確記錄。

## 與 proposal 的對應

- `Y=0.2126R+0.7152G+0.0722B` 在 display-encoded RGB 上運算，是近似 luma，不是線性光亮度。
- A：`z=Y**gamma`，`u=max((z-k)/(1-k), 0)`，`S(z)=z-a*(1-k)*u*u*(1-u)`。
- B：self-guided filter 產生 base B，`B'=S(B**gamma)`，再重建 `Y'=(Y+eps)*(B'+eps)/(B+eps)-eps`。
- RGB 乘上 `Y'/Y`。`Y<=1e-6` 時保留原 RGB，避免除法噪聲；之後逐通道 clip，輸出 float32。`enhance_with_diagnostics` 同時回傳 clipping 與近黑 guard 的像素比例。
- B 預設半徑 16、regularization 0.001，處理 proposal 的同一解析度影格。以 float64 積分圖計算截斷視窗的正規化均值，不依賴 OpenCV／SciPy。

Self-guided filter 公式來自 [He、Sun、Tang，Guided Image Filtering 官方頁](https://people.csail.mit.edu/kaiming/eccv10/index.html)；此處是自行實作 NumPy 版本，使用獨立逐視窗參考驗證。原 proposal 公式見 [main.tex](../../latex/main.tex)。

高光曲線保留 0／1 端點，不能恢復已飽和消失的細節；提高暗區也可能增加可見噪聲。RGB clipping 可能改變色彩，不能把降低亮度或增加模型預測數直接當成品質提升。

## 實驗設定與檢查

[classical_pilot.json](../configs/classical_pilot.json) 固定 Original、gamma-only、A、B 四個分支；第一輪 gamma=0.85、a=1（gamma-only a=0），不是最佳化結果。完整公平搜尋仍規劃 A／B 各九組，見 [exposure_plan.json](../configs/exposure_plan.json)。

測試涵蓋積分均值與直接視窗一致、guided filter 對獨立參考、identity／端點／單調性、近黑與飽和色塊、全參數網格、輸入不變及非法輸入。Notebook 另對五張真實影格測 10 組 identity，確認浮點誤差及輸出 PNG 像素。

Original cache 只有在圖片、完整 baseline config、模型 hashes、backend 及主要套件版本一致時才使用。換硬體或模型環境請關閉 `REUSE_ORIGINAL`；換資料也應建立新的 run。CPU 方法時間與 SAM 計時分開；歷史 Original 計時不作新分支速度比較。

人工 polygons、局部號誌 notes 與 review 檔案均不修改。Notebook 06 不實作 AP、ignore 或 Exposure-slot，也不使用 test data。
