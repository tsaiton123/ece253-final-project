# Gary 的去反光工作區

共用的資料、`sam3_baseline/`、`evaluation/` 與 LaTeX 留在 repo 根目錄；模型權重不放進個人資料夾。

## Shared AI-method handoff — 2026-11-23

Start with the [AI integration and run guide](../mutual/DATA_SHARING_PIPELINE.md#6-garys-ai-method-and-shared-benchmark-handoff).
The shared ACDC train400 seven-branch run is complete (2026-11-30); results are in
`mutual/results/acdc_train400/`.
The guide covers environment/data setup, the proposed RGB adapter interface,
exact seven-branch runner changes, smoke tests, semantic IoU rules and cache
transfer limits. The AI method is **XReflection RDNet** (`reflection/ai.py`, pinned
in `configs/reflection_ai.json`) and is the seventh branch (`reflection_ai`, mIoU 61.64%, −4.56 pp vs Original). The global ACDC baseline remains
four prompts; tree belongs to the separate self-collected five-class evaluation.

## 現在先做什麼

開啟 [01_li_brown_reflection.ipynb](notebooks/01_li_brown_reflection.ipynb)。它對五張 development 影格跑 Li–Brown（Original／強度 0.5／強度 1.0），再用和 Notebook 06 相同的固定 SAM 3 推論。交付狀態是 `RUN_SAM3=False`：只有 CPU 部分執行過。要得到 SAM 3 結果，請在有權重的機器上改成 `True` 後 Run All（預設 `DEVICE=cuda`、`REUSE_ORIGINAL=False`；Mac 請設 `SAM3_DEVICE=mps`），再用 `python scripts/export_li_brown_pilot.py <本機 run 目錄>` 發布精選結果。

**更正：** 先前版本依論文文字移植 Li–Brown，與作者程式碼不同，結果過度平滑；那一版的 SAM 3 結果作廢，請用新版重跑。

## 結構與狀態

| 位置 | 用途／狀態 |
|---|---|
| `reflection/li_brown.py` | Li–Brown，依作者 `septRelSmo.m`；與其逐行轉錄比對，未在 MATLAB 執行 |
| `reflection/pilot.py` | 01 的執行器；SAM 3 推論重用 `yun_tong/exposure/pilot.py` 的 `run_predictions` |
| `configs/li_brown_pilot.json` | 01 的固定三分支設定（作者 demo 參數，未調參） |
| `configs/li_brown.json` | 預設參數與計畫中的 development 搜尋範圍（尚未選定） |
| `notebooks/01_li_brown_reflection.ipynb` | CPU 部分已執行；SAM 3 區段待在有權重的機器上執行 |
| `reflection/ai.py` | `ReflectionAI`：XReflection RDNet（commit `38512e1e`，`rdnet-26.4849.ckpt`），凍結推論；reflect-pad 到 32 的倍數後裁回原尺寸，不縮放 |
| `configs/reflection_ai.json` | 原始碼檔案與 checkpoint 的 SHA-256；先跑 `python scripts/setup_reflection_ai.py`（另需 `requirements-reflection-ai.txt`） |
| 七分支整合 | 已接入 `mutual/acdc_train400.py`，train400 已完成 |
| `../tests/test_li_brown*.py`、`../tests/authors_reference.py` | 軟體測試；合成 fixtures 不是研究資料或成績 |

## Next execution: self-collected57

Run [`mutual/04_self_collected57_benchmark.ipynb`](../mutual/04_self_collected57_benchmark.ipynb)
following [section 7 of the shared guide](../mutual/DATA_SHARING_PIPELINE.md#7-run-the-self-collected57-five-class-benchmark).
The five prompts include tree. First verify the 70-prediction smoke run and
zero-new-call replay, then run all 1,995 predictions. Keep road41 and helicopter16
scores separate and upload raw run artifacts through Drive. Real execution is pending.
