# Li–Brown 相對平滑度去反光（古典方法）

`li_brown.py` 依論文 Eq. 11 與 Algorithm 1 實作（半二次分裂 + FFT 求解 + 全域偏移正規化）。介面與曝光模組一致：

```python
from gary.reflection import enhance, separate
out = enhance(image_rgb_float32, {"lam": 100.0, "strength": 1.0})   # 輸出 float32、[0,1]
background, reflection, info = separate(image_rgb_float32)           # info 含每次迭代的能量
```

## 實作選擇（論文未規定，需對照作者 MATLAB 確認）
- RGB 三個通道各自獨立分離。
- Eq. 9 的偏移用阻尼 Newton 迭代求解，而不是單純的梯度下降。
- `pad` 可選用反射填補以減少 FFT 的循環邊界假邊緣；預設 0，與論文一致。
- `strength` 是 proposal 式 (3) 的殘差強度：`out = (1-s)*I + s*L_B`。

## 狀態
- 單元測試通過，但只是軟體檢查，**不是**研究成績。
- **尚未**與作者的 MATLAB 範例比對輸出。預設 λ、β0 取自論文，但論文沒有明說影像的數值尺度；在 [0,1] 影像上要自行驗證。
- 參數只能用 development 資料選擇，凍結後才碰 held-out。

## 已知限制（沙盒中的初步觀察，不是正式結果）
- 在「銳利、高對比背景 + 模糊反射」的理想合成圖上（128 px、8 個隨機種子），PSNR 提升約 2.5–9.5 dB；
- 在以本專案夜景影格自行合成的混合圖上（背景很暗、梯度很小），估計結果沒有比輸入好。暗場景的細節梯度低於 Eq. 7 的門檻而被當成平滑層，這可能是夜間影片的實際風險，也和「先曝光、後去反光」的順序有關，值得在 E→R／R→E 的比較中檢查。
- 1280×720 三通道、5 次迭代，在沙盒 CPU 上約 4.5 秒；不是正式的計時量測。
