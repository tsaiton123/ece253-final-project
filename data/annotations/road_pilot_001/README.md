# 第一批人工標註匯入：待補建築與複查

2026-11-13 匯入使用者下載的 `test.zip`／`annotations/instances_default.json`。五張圖片的檔名、720×1280 尺寸與四類名稱皆符合既有 task。使用者確認 **building 尚未標，之後補上**；維持四類與既有 label schema。

[annotations.coco.json](annotations.coco.json) 與 [原始匯出快照](exports/2026-11-13/instances_default.json) 均逐位元組保留下載內容，沒有自動修改分類、輪廓或旋轉框。來源 hashes 與檢查狀態見 [import_report.json](import_report.json)。五張的人工 review 仍是 pending，沒有代填審核者，也未計算 AP。

## 匯出內容

| 影格／檢查圖 | car | building | traffic light | sign | 合計 |
|---|---:|---:|---:|---:|---:|
| [IMG_6078，8 秒](previews/01_img6078_08s__000000.png) | 4 | 0 | 0 | 3 | 7 |
| [IMG_6078，27 秒](previews/02_img6078_27s__000000.png) | 0 | 0 | 3 | 1 | 4 |
| [IMG_6079，41 秒](previews/03_img6079_41s__000000.png) | 5 | 0 | 0 | 6 | 11 |
| [IMG_6080，16 秒](previews/04_img6080_16s__000000.png) | 3 | 0 | 0 | 8 | 11 |
| [IMG_6088，4 秒](previews/05_img6088_04s__000000.png) | 3 | 0 | 0 | 2 | 5 |
| **合計** | **15** | **0** | **3** | **20** | **38** |

38 筆物件中，37 筆有 polygon，1 筆只有旋轉框。這些是匯出數量，不表示已完整標出所有物件。building 的 0 明確是尚未完成，不能當作沒有建築的負例。

## 回 CVAT 優先修正

1. **補畫建築。** 第一、二、五張有明顯建築；其他圖也需檢查遠景。依可辨識實體建築逐棟標註，不按店家品牌拆棟。
2. **第一張 sign #7 缺少 mask。** 位置在道路右側、停放車輛上方的黃色菱形交通牌。匯出只有 `bbox` 與 `rotation: 314.8`，`segmentation` 為空，不能用於 mask 評估。回 CVAT 沿牌面重畫 polygon，再取代舊框並重新匯出。預覽中的紅框只指出儲存的 bbox 位置，沒有把它重建成旋轉 mask。
3. **商業招牌與道路標誌混用。** 第二張 #11 是建築品牌招牌；第五張 #35、#36 是兩家店的招牌。依目前 [sign 規則](../../../evaluation/ANNOTATION_PROTOCOL.md)，這三筆不屬於道路 sign，應在人工修訂時移除該類標註。第一張 #6 的大型立牌用途也需確認。若要改成廣義 sign，須先明確修訂整批規則與實驗設定，不能只對個別圖片例外。
4. **第二張 traffic light #9、#10 只沿亮點畫小圈。** 目前規則是號誌實體燈體／外殼；需檢查可辨識的外殼邊界。若嚴重過曝使外殼無法判定，記為 needs_review，不猜輪廓，也不把光暈當燈體。
5. **仍需整圖檢查漏標與邊界。** 例如第五張停車場有部分遮擋車輛，需要人工確認是否仍可辨識；第三張 #14、第四張 #32 的車型也需確認是否納入 car 的約定。不能以 SAM 3 有無偵測到作為標註標準。

以上 # 為本次 **COCO annotation ID**，不保證等於 CVAT 畫面上的物件 ID。預覽左側是原圖、右側是本次人工匯出；不是 SAM 3 預測。為方便閱讀，預覽僅裁切原圖 `(0, 380, 720, 900)` 區域，JSON、來源圖片與標註座標未變更。

## 格式檢查結果與重現

完整匯出在 #7 被明確拒絕。另以暫存副本排除 #7 作診斷，其餘 37 筆通過既有 polygon 結構檢查；該副本未保存為標註，原始 38 筆保持不變。結構通過仍不能證明語意或輪廓正確。

```bash
# 只檢查結構；目前預期回報 annotation 7 缺少 polygon。
python -m evaluation.pilot inspect \
  --batch data/pilots/road_pilot_001 \
  --annotations data/annotations/road_pilot_001/annotations.coco.json

# 產生新的人工檢查圖，不修改標註或 review；output 須不存在。
python scripts/preview_annotations.py \
  --batch data/pilots/road_pilot_001 \
  --annotations data/annotations/road_pilot_001/annotations.coco.json \
  --output outputs/yun_tong/annotation_review/new_preview \
  --crop 0 380 720 900
```

修正後重新匯出 COCO instances，先保存新版本，再更新使用中的檔案。人工逐圖確認完整性、填寫 `review.json` 的審核者與狀態後，才執行 `python -m evaluation.pilot check ...`。初次下載或格式檢查通過不會自動核准 GT。這五張仍是 development pilot，不能當成未看過的 test。
