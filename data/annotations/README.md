# 人工 ground truth

2026-11-13 已匯入更新版 v2，包含 46 個 polygons：car 15、building 8、traffic light 3、sign 20。格式檢查通過；人工完整性複核與局部號誌參考的評分處理仍待完成。sign 依 v0.4 納入商業招牌，兩個看不清外殼的號誌保留可見亮點並附不確定性註記。詳見 [匯入報告](road_pilot_001/README.md)。目前使用中的檔案在：

```text
data/annotations/road_pilot_001/annotations.coco.json
```

對應圖片與 pending review 清單在 `data/pilots/road_pilot_001/`。標註規則在 `evaluation/ANNOTATION_PROTOCOL.md`。

不要用 `annotations: []` 的空檔案代表尚未完成的標註；也不要將模型 predictions 改名當作 GT。確認無物件的影格仍需在 review 清單明確標成 `empty` 並記錄審核者。
