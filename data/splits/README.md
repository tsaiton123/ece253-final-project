# Session registry

`sessions.json` 保存 prepared clips 的來源分組與 split。每筆記錄使用 repo 相對路徑。

- `helicopter_demo_01`：舊直升機素材，固定為 demo。
- `night_drive_dev_01`：目前五張道路候選，來自四段新影片。因拍攝時間接近，保守視為同一 development session；尚未確認可分成獨立 recording sessions。
- 目前沒有 held-out test session。

2026-11-16 新增 `video01_candidates`–`video06_candidates`，為六部全長影片的 1 fps 候選抽幀。01 與舊 `IMG_0535` hash 相符，保留 `helicopter_demo_01/demo`；03–06 與舊道路素材 hash 相符，沿用 `night_drive_dev_01/development`；02 經畫面確認為道路素材，暫保守歸入相同 development session，未聲稱獨立拍攝。使用者明確要求包含直升機，`shared_selection --include-demo` 可一起匯出且保留逐圖分組；舊 pilot 的禁止混合規則不變。

`prepared_dir` 指向本機、Git 忽略的完整前處理輸出。新 clone 仍可使用 `data/pilots/road_pilot_001/images/` 的五張精選影格閱讀 notebook 與進行標註；重新打包其他影格需要先重建 prepared data。

增加影片時先執行既有 prepare CLI，再新增 clip_id/session_id/scene_type/split/prepared_dir。不要將同一次拍攝分散到 development 和 test。Registry 的 scene_type 描述須由影像內容確認，不能只憑檔名推定。
