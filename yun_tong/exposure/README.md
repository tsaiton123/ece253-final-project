# 曝光方法實作位置（M2／M3）

此目錄目前只建立工作區，尚未實作全域曲線、guided-filter 方法或 Exposure-slot。

預定共用介面：

```python
enhance(image_rgb_float32, config) -> enhanced_rgb_float32
```

輸入／輸出皆為同一工作影格座標、相同高寬與 RGB 順序；輸出範圍 `[0,1]`。不在曝光模組內偷偷改變 SAM 3 提示、分數門檻或 ground truth。

參數規劃見 `../configs/exposure_plan.json`，尚未以 development data 選出設定。Notebook 負責實驗與視覺化，演算法將放在這個 Python package 中，便於 Gary 的整合流程共用。
