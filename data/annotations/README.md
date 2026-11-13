# 人工 ground truth

2026-11-13 已匯入第一批人工標註草稿，包含 38 筆物件（37 個 polygons、1 個缺少 mask 的旋轉框）。building 尚待補標，尚無已核准的完整 GT。詳見 [匯入與待修正報告](road_pilot_001/README.md)。目前使用中的檔案在：

```text
data/annotations/road_pilot_001/annotations.coco.json
```

對應圖片與 pending review 清單在 `data/pilots/road_pilot_001/`。標註規則在 `evaluation/ANNOTATION_PROTOCOL.md`。

不要用 `annotations: []` 的空檔案代表尚未完成的標註；也不要將模型 predictions 改名當作 GT。確認無物件的影格仍需在 review 清單明確標成 `empty` 並記錄審核者。
