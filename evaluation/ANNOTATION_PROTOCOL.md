# M1 第一批標註規則 v0.1

狀態：2026-11-11 的初始規則，先用五張 development images 試標並由 Yun-Tong／Gary 交叉確認。規則調整後須對整批重查，不能因某個模型的結果好壞而個別改答案。

## 標註目標與座標

- 每個可見 instance 建立獨立 polygon 與 class。只標 `car`、`person`、`traffic light`。
- 在工作影格原本的 720×1280 像素座標上標註；左上是 `(0,0)`。縮放檢視可以，匯出圖片尺寸不能改變。
- 一張圖裡的兩輛車是兩個 instance。跨幀 tracking ID 不在這次任務內。
- 可以參考原始高解析度影片與相鄰影格來判斷，但 polygon 必須對齊指定工作影格。
- Original／A／B／Exposure-slot 使用同一份標註，不針對各分支重新標註。

## 類別約定

| 類別 | 本 pilot 的約定 |
|---|---|
| car | 乘用車、SUV、小型廂車；停放車也標註。巴士、大型貨車、機車不直接歸入 car，疑義先記 needs_review。 |
| person | 可辨識的真人可見部分；不要把柱子、座椅、車內遮擋物或玻璃上的模糊光影當人。 |
| traffic light | 控制道路通行的號誌燈體／外殼；不含支撐桿、周圍光暈、車尾燈、路燈或招牌。此階段不標紅黃綠燈色。 |

## 輪廓與困難區域

1. 沿物件可見邊界畫 polygon，不用 bounding box 代替 mask。框可由 mask 推算。
2. 被遮擋或超出畫面的部分不補畫；分離的可見區域要維持同一 instance 關係。
3. 不因為影像很暗就漏掉仍可辨識的目標，也不猜測無法分辨的物件或輪廓。
4. 遇到小到無法判斷的號誌、重度模糊行人、反光中的疑似物件，將整張 review 狀態設為 `needs_review`，在 notes 寫清位置與疑點。
5. Proposal 的 ignore-region 規則仍需在 M1.3 評分器實作。現階段有待處理 ignore 區域的影格不能通過批次審核，更不能直接當成「沒有物件」。

先以原圖標註，再檢查 SAM 3 的預測；本工具不產生預測草稿，不把 SAM 3 的輸出複製為 GT。

## 狀態與交付

| review.json 的 status | 意義 |
|---|---|
| pending | 尚未完成查看／標註，不可評分 |
| annotated | 全圖三種類別已檢查，至少有一個已標實例 |
| empty | 已檢查全圖，確定沒有三類目標；仍要填 reviewed_by |
| needs_review | 類別、輪廓或 ignore 規則尚有疑問，不可評分 |

每張圖填 `reviewed_by`，必要時填 `notes`。空的 COCO annotations 清單不等於所有影格都已確認無物件。

本次使用 **COCO instances 的 polygon segmentation**。匯出的 categories 名稱必須精確為 `car`、`person`、`traffic light`；工具依名稱對應，不要求標註工具產生相同的 category IDs。圖片檔名須與 batch 清單一致。

檢查器驗證圖片 hashes、尺寸、類別、非空合法座標、image/annotation IDs 與人工審核狀態；不驗證語意正確性，不計算 IoU/AP。缺乏某一類別實例時，後續該類指標應標 NA，不能宣稱已測得該類準確率。

五張試標確認後再擴充 20–30 張 development images；測試資料按獨立 recording session 保留，不能從同一段影片抽幀後隨機分到 development 和 test。
