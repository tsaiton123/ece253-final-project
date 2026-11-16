# Gary 的去反光工作區

共用的資料、`sam3_baseline/`、`evaluation/` 與 LaTeX 留在 repo 根目錄；模型權重不放進個人資料夾。

## 現在先做什麼

開啟 [01_li_brown_reflection.ipynb](notebooks/01_li_brown_reflection.ipynb)。它對五張 development 影格跑 Li–Brown（Original／強度 0.5／強度 1.0），再用和 Notebook 06 相同的固定 SAM 3 推論。**交付狀態是 `RUN_SAM3=False`：只有 CPU 部分執行過。** 要得到 SAM 3 結果，請在有權重的機器上改成 `True` 後 Run All，再用 `python scripts/export_li_brown_pilot.py <本機 run 目錄>` 發布精選結果到 `results/li_brown_reflection/`。

## 結構與狀態

| 位置 | 用途／狀態 |
|---|---|
| `reflection/li_brown.py` | Li–Brown 古典方法，已實作；尚未與作者 MATLAB 比對 |
| `reflection/pilot.py` | 01 的執行器：CPU 去反光、紀錄、診斷；SAM 3 推論重用 `yun_tong/exposure/pilot.py` 的 `run_predictions` |
| `configs/li_brown_pilot.json` | 01 的固定三分支設定（論文預設，未調參） |
| `configs/li_brown.json` | 預設參數與計畫中的 development 搜尋範圍（尚未選定） |
| `notebooks/01_li_brown_reflection.ipynb` | 已執行 CPU 部分；SAM 3 區段待在有權重的機器上執行 |
| RDNet（XReflection） | 尚未建立（預計 02） |
| `../tests/test_li_brown*.py` | 軟體測試，使用合成 fixtures，不是研究資料或成績 |

## 目前已知

在預設參數下，Li–Brown 對這五張夜景影格的全強度輸出明顯變暗，且被移除的「反射層」包含車輛、路標與建築，也就是把真實場景也當成平滑層。這需要先對照作者範例、再在 development 資料上搜尋參數，不能直接當最終設定。細節見 notebook 的第 2–4 節與觀察。
