# Li–Brown 相對平滑度去反光（古典方法）

`li_brown.py` 是 NumPy 重新實作，**依作者釋出的 MATLAB demo（`septRelSmo.m`／`demo.m`）**，而不是只依論文文字。兩者有幾處關鍵差異：

| 項目 | 論文 | 作者程式碼（本實作採用） |
|---|---|---|
| 門檻（Eq. 7） | $g^2>1/\beta$ 才保留 | 三通道 $\sum\lvert g\rvert\ge1/\beta$ 才保留 |
| 參數 | $\beta_0=10$ 或 20，每輪 ×2 | `thr=0.05`，$\beta=20,40,80$；`lam=50`；3 次迭代 |
| 偏移（Eq. 9） | 平方 hinge | 迴圈加總像素值；上界為 $I$ 時可能不收斂 |

這個專案先前的版本依論文文字移植（`lam=100, beta0=10`），結果過度平滑；已更正。偏移步驟預設用論文的 Eq. 9（`offset="eq9"`，牛頓法）；作者的迴圈保留為 `offset="released"`。在五張 development 影格上，後者有三張在部分通道跑滿 500 次仍不收斂，所以不當預設；兩者在作者範例圖上平均差約 0.03（0–1 尺度）。

```python
from gary.reflection import enhance, separate
out = enhance(image_rgb_float32, {"strength": 1.0})        # float32、[0,1]
background, reflection, info = separate(image_rgb_float32)  # info["iteration_trace"] 含每輪門檻、保留比例、收斂旗標
```

## 注意
- 模型是 $I=L_B+L_R*h$，$L_R\ge0$，所以估計的背景**一定不比輸入亮**；作者 demo 顯示時乘 2。本實作不重新調整亮度。
- `strength` 是 proposal 式 (3)：`out = (1-s)*I + s*L_B`；0 時直接回傳輸入，不執行求解。
- 方法只能去掉平滑、散焦的成分。清晰的反射影像不會被去除；被車燈照亮的路面、號誌光暈這類真實的平滑亮區也可能被當成反射拿掉。

## 驗證狀態
- 與作者 `septRelSmo.m` 的**逐行 NumPy 轉錄**（`tests/authors_reference.py`）逐像素比對，差異 < 2e-6。**沒有實際執行 MATLAB／Octave。**
- 其餘單元測試使用合成 fixtures，只檢查程式，不是研究成績。
- 作者要求使用或改寫其程式碼時引用其 CVPR 2014 論文；本模組與 README 已標明。

## 尚未完成
- 在 development 資料上搜尋 `lam`、`thr`、迭代數、`strength`（計畫範圍見 `../configs/li_brown.json`）；選定後凍結。
- 沒有 GPU 版本；Li–Brown 以 CPU（NumPy FFT）執行，720×1280 約 1.5–1.8 秒（sandbox CPU，不是正式計時）。
