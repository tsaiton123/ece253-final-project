# 人工 ground truth

目前沒有任何已完成的人工標註。請將第一批 polygon COCO JSON 放在：

```text
data/annotations/road_pilot_001/annotations.coco.json
```

對應圖片與 pending review 清單在 `data/pilots/road_pilot_001/`。標註規則在 `evaluation/ANNOTATION_PROTOCOL.md`。

不要用 `annotations: []` 的空檔案代表尚未完成的標註；也不要將模型 predictions 改名當作 GT。確認無物件的影格仍需在 review 清單明確標成 `empty` 並記錄審核者。
