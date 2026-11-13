# M1 共用資料與標註準備

已實作 session registry、候選標註包、人工審核狀態與 COCO polygon 初步檢查。2026-11-13 的 [更新版人工標註](../data/annotations/road_pilot_001/README.md) 有 46 個 polygons，已補建築並通過格式檢查；**尚未實作 mask AP evaluator，也沒有核准完整 ground truth。**

目前 annotation protocol 為 v0.4：廣義 sign 納入商業招牌；兩個外殼不可辨的號誌保留 visible-emitter-only 局部參考。詳細規則與版本理由見 [ANNOTATION_PROTOCOL.md](ANNOTATION_PROTOCOL.md)。`annotation_notes.json` 以 COCO hash 綁定語意／可見性註記；尚未實作評分或 ignore，正式比較須明確處理這些局部參考。類別 IDs 與文字 prompts 未改變。

目前類別為 `car`、`building`、`traffic light`、`sign`，與 SAM 3 baseline 共用 `sam3_baseline/categories.py`。2026-11-11 的 v3 在 building 替換 person 後新增 sign；原三類 IDs 保留，sign 為 4。舊版 task／COCO export 明確拒絕，必須補查所有目標後重新審核，不能把缺少 sign 的舊三類標註視為四類完整 GT。

```bash
python -m evaluation.pilot inventory
python -m evaluation.pilot prepare \
  --clip-id img6078_08s --clip-id img6078_27s --clip-id img6079_41s \
  --clip-id img6080_16s --clip-id img6088_04s \
  --count 5 --output outputs/yun_tong/annotation_batches/new_batch
python -m evaluation.pilot check \
  --batch data/pilots/road_pilot_001 \
  --annotations data/annotations/road_pilot_001/annotations.coco.json
```

`prepare` 需要本機已有 registry 指向的 prepared frames；不覆寫既有 output。挑選多個 prepared clips 時按候選池均勻取樣；是否代表各種場景仍需人工確認。本批每個 prepared clip 只有一張經視覺檢視選出的候選，因此恰好打包五張。

規則：同一次 session 不能跨 split；同一影片的不同名稱不能形成不同 session／split；pilot 拒絕 test split；helicopter 必須是 demo 並加 `--allow-demo`；HDR-derived 與 native SDR 不混在同一批。

`check` 接受初始 polygon workflow，拒絕 boxes-only、RLE、crowd/ignore、未審核空標註與帶模型 score 的 prediction JSON。這些限制是目前檢查器支援範圍，未宣稱整個 COCO 格式只允許 polygons。未來擴充 mask decoder 與評分器時再接入其他表示法。

`inspect --batch ... --annotations ...` 使用同一套結構檢查，但不要求也不宣稱已有人工作業審核；可以在尚未填 review 時找出缺少 polygon 等匯出問題。`check` 仍必須同時通過結構與人工審核。兩者都不會修改標註或代填 review，也不計算 AP。

第一批的規則見 [ANNOTATION_PROTOCOL.md](ANNOTATION_PROTOCOL.md)。單元測試中的人工合成 polygons 僅為軟體測試 fixtures，與研究資料／研究成績分開。
