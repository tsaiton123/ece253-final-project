# M1 第一批標註規則 v0.3

狀態：2026-11-11 的初始規則，先用五張 development images 試標並由 Yun-Tong／Gary 交叉確認。規則調整後須對整批重查，不能因某個模型的結果好壞而個別改答案。

2026-11-11 修訂：先依使用者確認的素材內容，以 building 替換 person，再新增路標 `sign`。目前四類為 `car`、`building`、`traffic light`、`sign`，schema 為 `road_car_building_traffic_light_sign_v3`；原三類 IDs 維持 1–3，sign 為 4。這是正式比較前的資料範圍調整。五張圖片與座標保持不變，標註與固定 SAM 3 prompts 一起更新。

## 標註目標與座標

- 每個可見 instance 建立獨立 polygon 與 class。只標 `car`、`building`、`traffic light`、`sign`。
- 在工作影格原本的 720×1280 像素座標上標註；左上是 `(0,0)`。縮放檢視可以，匯出圖片尺寸不能改變。
- 一張圖裡的兩輛車是兩個 instance。跨幀 tracking ID 不在這次任務內。
- 可以參考原始高解析度影片與相鄰影格來判斷，但 polygon 必須對齊指定工作影格。
- Original／A／B／Exposure-slot 使用同一份標註，不針對各分支重新標註。

## 類別約定

| 類別 | 本 pilot 的約定 |
|---|---|
| car | 乘用車、SUV、小型廂車；停放車也標註。巴士、大型貨車、機車不直接歸入 car，疑義先記 needs_review。 |
| building | 每棟可辨識的實體建築為一個 instance，標可見外牆、屋頂及其窗戶／門面；不按窗戶、樓層或店家招牌分成不同棟。排除天空、樹木、車輛、獨立招牌、圍牆、橋梁與車內反射影像。 |
| traffic light | 控制道路通行的號誌燈體／外殼；不含支撐桿、周圍光暈、車尾燈、路燈或招牌。此階段不標紅黃綠燈色。 |
| sign | 道路交通標誌：停止、速限、警告、方向、出口及道路名稱等牌面。每塊獨立牌面是一個 instance，只標可見部分，不含支架、立桿、龍門架或光暈；不包含店家招牌、廣告、車身文字與地面標線。 |

## 輪廓與困難區域

1. 沿物件可見邊界畫 polygon，不用 bounding box 代替 mask。框可由 mask 推算。
2. 被遮擋或超出畫面的部分不補畫；分離的可見區域要維持同一 instance 關係。
3. 不因為影像很暗就漏掉仍可辨識的目標，也不猜測無法分辨的物件或輪廓。
4. 遇到小到無法判斷的號誌、無法區分的連棟建築、反光中的疑似物件，將整張 review 狀態設為 `needs_review`，在 notes 寫清位置與疑點。
5. Proposal 的 ignore-region 規則仍需在 M1.3 評分器實作。現階段有待處理 ignore 區域的影格不能通過批次審核，更不能直接當成「沒有物件」。

依使用者要求，這五張 development pilot 先以 05b 檢查四個 prompt 的概念差異，再回到原圖人工標註。檢查器不產生標註草稿，SAM 3 輸出不直接複製為 GT；由另一位成員檢查漏標與輪廓，避免只標模型已找到的物件。這五張不能再當未看過的 held-out test。正式 test 的標註應獨立於模型預測；類別定義與 prompts 在比較前固定。

## 路標的 instance 約定

- 同一塊牌面上有多行文字、箭頭或數字，仍是一個 sign；同一支桿上的兩塊牌面分別標註。
- 沿牌面可見外緣畫 polygon，不逐字標註，也不補畫被遮擋部分；亮到超出牌面的光暈排除。
- 文字讀不清楚，但仍能確認是道路標誌且外緣可辨識，可以標註；無法確認類別或輪廓時設為 `needs_review`。
- CVAT label 與本次 SAM 3 固定文字 prompt 都使用使用者指定的 `sign`。若模型因此找出商業招牌，依本規則屬於非目標，不在看過結果後改 GT 定義。
- 新增類別後，已完成的 car／building／traffic light polygons 可保留，但每張圖片須補查 sign，再更新審核狀態。舊三類匯出檔不能直接當成四類完整 GT。

## 建築的 instance 約定

- 同一棟的不同立面、窗戶與附著門面維持同一 instance；可分辨為不同棟的建築要分開。
- 同一排商店不能只按品牌或招牌數量拆分；依可辨識的建築結構邊界判斷。不能確定時先 `needs_review`，不要把整條街任意合成一個物件。
- 樹木或車輛遮住的部分不補畫，也不把它們包進建築 mask。可見部分被切成數塊時，需以多個 polygons 表示同一 instance；匯出應是一筆 annotation 的 segmentation 清單，不是多棟建築。尚未確定工具操作時先留待複查。
- 不要用第二個 polygon 當作「挖洞」；COCO polygon 清單表示區域的聯集。這階段遇到需要複雜孔洞的輪廓先標記 `needs_review`，待補齊 mask/RLE 支援或確認可用 polygons 正確表示。
- 這是本專案自訂的建築 instance 規則。建築在部分公共資料集是 semantic 類別，不能直接拿其語意區域當成本專案的逐棟 GT。
- 沒有建築的高速公路影格仍保留，檢查其他目標並保留建築的負例。四類 AP 分開報告；沒有該類 GT 的 split 指標記 NA。

## 狀態與交付

| review.json 的 status | 意義 |
|---|---|
| pending | 尚未完成查看／標註，不可評分 |
| annotated | 全圖四種類別已檢查，至少有一個已標實例 |
| empty | 已檢查全圖，確定沒有四類目標；仍要填 reviewed_by |
| needs_review | 類別、輪廓或 ignore 規則尚有疑問，不可評分 |

每張圖填 `reviewed_by`，必要時填 `notes`。空的 COCO annotations 清單不等於所有影格都已確認無物件。

本次使用 **COCO instances 的 polygon segmentation**。匯出的 categories 名稱必須精確為 `car`、`building`、`traffic light`、`sign`；工具依名稱對應，不要求標註工具產生相同的 category IDs。圖片檔名須與 batch 清單一致。

舊版 person 任務／COCO 匯出不會自動轉為 building。若已開始標註，保留原始匯出，重新核對類別與每張圖片；不能只改既有 person masks 的名稱或直接沿用舊版審核狀態。尚未畫任何 person 物件的 CVAT 任務可將空類別改為 building；保留已畫好的 car／traffic light，補標建築後再重新審核全圖。

檢查器驗證圖片 hashes、尺寸、類別、非空合法座標、image/annotation IDs 與人工審核狀態；不驗證語意正確性，不計算 IoU/AP。缺乏某一類別實例時，後續該類指標應標 NA，不能宣稱已測得該類準確率。

五張試標確認後再擴充 20–30 張 development images；測試資料按獨立 recording session 保留，不能從同一段影片抽幀後隨機分到 development 和 test。
