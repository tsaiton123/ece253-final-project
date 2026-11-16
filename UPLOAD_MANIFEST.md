# Repository 上傳篩選

整理日期：2026-11-11。來源檔案維持在原工作資料夾；本 repository 是另外建立的精選版本。

| 項目 | 處理 | 原因 |
|---|---|---|
| 四份 SAM 3 notebook | 收錄，保留實際 PNG／數值輸出 | 可直接閱讀與重跑 |
| Yun-Tong 工作區與 notebook 05 | 收錄，保留 CPU 資料檢查輸出 | 曝光工作與基礎 SAM 3 示範分開 |
| Notebook 05b 與 20 組道路 prompt 檢查 | 收錄執行輸出、分數／框／數量、PNG 疊圖與 hashes | 檢查四類概念差異；不是 GT 或準確率 |
| Notebook 06、A／B 程式與四分支比較 | 收錄測試、執行輸出、精選比較圖、候選資訊及 hashes；原始 NPZ／全解析度中間檔留本機 | 單組 development 設定；Original 可驗證重用，沒有 AP 或調參結論 |
| 06 完整參數網格 | 收錄 20 張 JPEG 九宮格預覽、90 列影像診斷、45 列方法差異與 hashes | 90 張全解析度 PNG 及完整 PNG 圖留本機；沒有新增 SAM 推論 |
| Notebook 07 local 敏感度分析 | 收錄執行輸出、30 張輕量 JPEG 圖、45 列診斷、控制與 hashes | 完整 RGB PNG、float64 基底 NPZ 與 PNG 圖留本機；無新增 SAM 推論 |
| 五張道路候選影格、來源紀錄與 pending review | 收錄 | 新 clone 不需原始影片即可試標與檢視 |
| 第一批人工標註草稿、原始 JSON 快照與檢查圖 | 收錄 | 保留下載原文與待修正事項；尚未核准為完整 GT |
| 共用標註規則、session registry、格式檢查器 | 收錄 | 準備人工 GT；尚無真實 GT 或 AP 成績 |
| 重複嵌入的 MP4 | 改成共用檔案連結 | 避免每份 notebook 重複攜帶影片 |
| 最新 SAM 3 proposal | 收錄 `.tex`、`.bib`、`.sty`、`.bst`、必要圖片與 PDF | 可獨立編譯、Overleaf 可用 |
| Python pipeline、設定、測試、執行器 | 收錄 | 重現模型與影片流程 |
| 十張示範影格＋原始抽樣預覽 | 收錄 | 不依賴完整原始影片即可重跑 |
| 精選比較圖、追蹤 MP4、結果摘要 | 收錄 | 展示已完成的真實結果 |
| SAM 3 權重約 3.2 GiB | 排除 | 由使用者自行取得模型授權、下載固定版本 |
| 直升機與五段道路原始 MOV | 排除 | 收錄十張示範與五張精選道路影格即可 |
| `data/prepared/` 完整前處理暫存 | 排除 | 本機保留，pilot 另有可攜帶來源紀錄 |
| `.venv`、`.cache`、登入資訊與機器設定 | 排除 | 環境由依賴檔重建，不散布機器私有資料 |
| 三份舊 proposal／重複資料夾、課程 handout、handoff | 排除 | 避免與目前研究設定混淆 |
| 全部暫存 masks、重複 overlays、失敗 run、完整 HTML 副本 | 排除 | 可由 notebook 重新產生，保留必要展示即可 |
| `.aux`、`.log`、ZIP、編譯暫存檔 | 排除 | 不屬於必要原始碼 |

沒有自動產生 descriptor 的額外模型；沒有虛構實驗數字；`person` 誤判仍在 notebook 與說明中。
