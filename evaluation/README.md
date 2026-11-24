# M1 共用資料與標註準備

## Current evaluation decision — 2026-11-23

Future comparisons use **per-class semantic IoU and pooled mIoU** as the primary metrics, for both self-collected and ACDC data. The goal is class-region accuracy without requiring the same instance partition. Instance counts are diagnostic only; existing mask AP results remain historical or optional secondary analyses.

The adopted rules and implementation status are recorded in [semantic_evaluation_plan.json](semantic_evaluation_plan.json). Accepted same-class masks are unioned; cross-class overlap uses the highest instance confidence at each pixel, matching the existing ACDC runner. Score and mask thresholds stay at 0.50 for all branches. Dataset-level scores pool pixel confusion counts before computing IoU, rather than averaging image-level mIoUs. Report target classes, class support and ignored pixels explicitly.

All 57 self-collected polygon annotations now have derived five-class semantic targets. Same-class polygons are unioned; a unique foreground class (car, traffic light or sign) overrides building/tree. Conflicts between foreground classes, and building/tree overlaps without foreground, are ignored (255). The conversion is independent of prediction results and JSON annotation order; original COCO and pending review records remain unchanged. These are provisional targets pending independent annotation review. The [two-image notebook 08 results](../yun_tong/results/exposure_slot_demo/README.md#semantic-iou-from-saved-predictions) include per-class IoU, mIoU, overlap audits and scored maps, computed from saved SAM predictions with no new inference. Full-manifest inference/scoring remains pending. Five-class averages require matching five-class predictions across all compared branches; the current demo still has four prompts. ACDC vegetation is not treated as tree.

六部影片共同人工選片請使用 [Drive 選片 → CVAT 打包](../data/road_v1/COLLABORATIVE_SELECTION.md)。Gary 只負責選圖；Yun-Tong 負責整理選片、CVAT 打包與標註、複查及實驗。新入口 `python -m evaluation.shared_selection` 提供 `candidates`／`inventory`／`freeze`，保留完整人工選取集合、合併兩人的同圖選擇，輸出可接本模組 `inspect`／`check` 的 batch。下方 `evaluation.pilot prepare` 仍是舊的均勻抽樣流程。

已實作 session registry、候選標註包、人工審核狀態與 COCO polygon 初步檢查。2026-11-13 的 [更新版人工標註](../data/annotations/road_pilot_001/README.md) 有 46 個 polygons，已補建築並通過格式檢查；[mask AP evaluator](mask_ap.py) 已實作，但尚未核准完整 ground truth。新的 57 張、五類標註資料與下載方式見 [交接流程](../mutual/DATA_SHARING_PIPELINE.md)；目前評分輸入仍採 pilot run 格式。

目前 annotation protocol 為 v0.4：廣義 sign 納入商業招牌；兩個外殼不可辨的號誌保留 visible-emitter-only 局部參考。詳細規則與版本理由見 [ANNOTATION_PROTOCOL.md](ANNOTATION_PROTOCOL.md)。`annotation_notes.json` 以 COCO hash 綁定語意／可見性註記；評分器已提供 ignore／strict／drop 三種處理，正式比較須同時交代使用模式與局部參考。類別 IDs 與文字 prompts 未改變。

預設類別為 `car`、`building`、`traffic light`、`sign`，與 SAM 3 baseline 共用 `sam3_baseline/categories.py`。2026-11-11 的 v3 在 building 替換 person 後新增 sign；原三類 IDs 保留，sign 為 4。舊版 task／COCO export 明確拒絕，必須補查所有目標後重新審核，不能把缺少 sign 的舊三類標註視為四類完整 GT。

The self-collected export with `tree` uses the explicit schema
`road_car_building_traffic_light_sign_tree_v4` (`TREE_CATEGORIES` / `TREE_PROMPTS`;
tree is canonical ID 5). `evaluation.pilot inspect/check` validates the category
set declared by the batch, and annotation previews support tree in orange.
Four-class defaults and historical ACDC results remain unchanged. A five-class
task must contain all five category names and every expected image; adding a
category does not certify annotation completeness or produce tree predictions.
Keep the original frozen package and export, record any missing-image decision,
and use a separate task manifest when importing a revised inventory. Report
four-class and five-class averages explicitly; ACDC vegetation is not silently
relabelled as tree.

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
