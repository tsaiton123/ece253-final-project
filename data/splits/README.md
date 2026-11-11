# Session registry

`sessions.json` 保存 prepared clips 的來源分組與 split。每筆記錄使用 repo 相對路徑。

- `helicopter_demo_01`：舊直升機素材，固定為 demo。
- `night_drive_dev_01`：目前五張道路候選，來自四段新影片。因拍攝時間接近，保守視為同一 development session；尚未確認可分成獨立 recording sessions。
- 目前沒有 held-out test session。

`prepared_dir` 指向本機、Git 忽略的完整前處理輸出。新 clone 仍可使用 `data/pilots/road_pilot_001/images/` 的五張精選影格閱讀 notebook 與進行標註；重新打包其他影格需要先重建 prepared data。

增加影片時先執行既有 prepare CLI，再新增 clip_id/session_id/scene_type/split/prepared_dir。不要將同一次拍攝分散到 development 和 test。Registry 的 scene_type 描述須由影像內容確認，不能只憑檔名推定。
