# 第一批人工標註：更新版 v2

2026-11-13 已匯入 `test (1).zip` 的 `annotations/instances_default.json`。目前共 **46 個 polygons：car 15、building 8、traffic light 3、sign 20**。五張圖片的檔名、720×1280 尺寸、四類名稱與 polygon 結構均通過檢查。

使用者明確說明：商業招牌是為了與 05b 的廣義 `sign` 比較而標註；只圈亮點的號誌因外殼無法辨識。因此依 [標註規則 v0.4](../../../evaluation/ANNOTATION_PROTOCOL.md) 保留這些標註，不要求刪除招牌或猜畫號誌外殼。

[使用中的 COCO](annotations.coco.json) 與 [v2 原始快照](exports/2026-11-13_v2/instances_default.json) 逐位元組相同。沒有自動改類別、座標或輪廓。來源 hashes、變更摘要與格式結果見 [import_report.json](import_report.json)。

## 五張圖與匯出數量

| 影格／原圖與人工標註疊圖 | car | building | traffic light | sign | 合計 |
|---|---:|---:|---:|---:|---:|
| [IMG_6078，8 秒](previews_v2/01_img6078_08s__000000.png) | 4 | 3 | 0 | 3 | 10 |
| [IMG_6078，27 秒](previews_v2/02_img6078_27s__000000.png) | 0 | 3 | 3 | 1 | 7 |
| [IMG_6079，41 秒](previews_v2/03_img6079_41s__000000.png) | 5 | 0 | 0 | 6 | 11 |
| [IMG_6080，16 秒](previews_v2/04_img6080_16s__000000.png) | 3 | 1 | 0 | 8 | 12 |
| [IMG_6088，4 秒](previews_v2/05_img6088_04s__000000.png) | 3 | 1 | 0 | 2 | 6 |
| **合計** | **15** | **8** | **3** | **20** | **46** |

預覽 v2 顯示完整影格，# 為本次 COCO annotation ID，不保證等於 CVAT UI 的物件 ID。左側原圖、右側人工匯出，不是 SAM 3 預測。上述數量不是完整性或準確率成績。

## 與上一版相比

- 新增 8 個 building polygons。
- 原第一張 sign #7 的空 segmentation 已補為 polygon；本次該路標為 #5。
- 37 個原有物件的類別及 segmentation 保持相同；COCO instance IDs 有重新編號，不可直接沿用上版 IDs 對照。
- 商業招牌保留：第二張 #17、第五張 #44／#45 符合目前廣義 sign 範圍。
- 第二張 #11／#16 保留可見亮點；外殼看不清楚，不需要補畫猜測輪廓。

第一版 [原始 JSON](exports/2026-11-13/instances_default.json)、[當時匯入報告](exports/2026-11-13/import_report.json) 與 `previews/` 均保留。第一版「移除商業招牌」建議已由使用者澄清及 v0.4 規則取代，不是目前待辦。歷史報告中的相對路徑以本批資料夾為基準。

## 如何使用這份參考標註

[annotation_notes.json](annotation_notes.json) 以本次 COCO hash 綁定註記，不把額外資訊寫入原始匯出：

- `sign` 包含道路與商業招牌。三個明顯商業招牌附有初步 subtype 註記，並非所有 sign 子類均已人工審核；不能據此直接產生完整道路標誌子集成績。
- traffic light #11／#16 註記 `visible_emitter_only`、`housing_boundary_visible=false`、`boundary_uncertain=true`、`full_housing_iou_eligible=false`。這是局部參考，可供定性比較，不能當完整燈體輪廓直接計算普通 mask AP。
- 未實作 ignore／局部參考評分；正式 AP 前必須讓所有方法使用一致的處理規則，不能把未評分的號誌當背景誤檢。
- 看過 development 預測後修訂了 sign 範圍，已在 protocol 版本中記錄。後續所有方法、所有可辨識標牌都套用同一規則，包含模型漏檢的目標。

**格式已通過，人工完整性與跨人複核仍未核准。** `review.json` 仍是 pending，沒有代填審核者，未計算 IoU 或 AP。下一步可做 Original／各曝光分支的疊圖比較，並以原圖複查漏標、建築逐棟與遮擋邊界；正式評分另需確認不完整號誌的處理方式。

## 重現檢查

```bash
# 應通過 polygon 結構檢查，不代表人工審核已完成。
python -m evaluation.pilot inspect \
  --batch data/pilots/road_pilot_001 \
  --annotations data/annotations/road_pilot_001/annotations.coco.json

# 產生新的完整影格檢查圖；output 須不存在。
python scripts/preview_annotations.py \
  --batch data/pilots/road_pilot_001 \
  --annotations data/annotations/road_pilot_001/annotations.coco.json \
  --output outputs/yun_tong/annotation_review/new_preview
```

人工逐圖確認、填寫 `review.json` 後才執行 `python -m evaluation.pilot check ...`。格式檢查不修改 review，也不代替 mask evaluator。這五張仍是 development pilot，正式 test 使用獨立拍攝 session。
