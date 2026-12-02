# Learn-Sign-Language：互動式手語學習桌面應用程式

結合 **How2Sign** 手語資料集、**MediaPipe** 即時骨架追蹤與**動態時間規整（DTW）**演算法的桌面應用程式。使用者跟著老師示範影片比劃，系統即時擷取上半身與雙手骨架，與老師的動作比對後給出 0~100 分。

## 核心功能

### 左右雙欄互動介面
- **左側（老師示範）**：循環播放 How2Sign 示範影片，可按「重播示範」從頭開始。
- **右側（學生練習）**：即時顯示鏡像攝影機畫面，並繪製上半身與雙手共 67 點的骨架連線。
- 頂部下拉選單列出本機可用的句子，選擇後顯示英文原文與影片秒數。
- 底部評分面板以大字顯示分數、評語與「再試一次」按鈕。
- 沒有攝影機時，右側會顯示提示，並提供「載入影片檔模擬比劃」備援按鈕。

### 同步倒數與錄製
點擊「開始比劃（3秒倒數）」後倒數 3 秒，倒數結束時老師影片會從頭播放，同時依老師影片時長自動錄製動作，錄完立即評分。

### 精準動作評分與防作弊機制
- **肩寬中心正規化**：以兩肩中心為原點、肩寬為單位，不受距離與位置影響。
- **64 幀重取樣**：老師與學生序列都依時間比例重取樣為 64 幀，消除幀率差異。
- **DTW + 20% 視窗限制**：使用帶狀 DTW（Sakoe-Chiba band，半徑為序列長度的 20%），限制時間拉伸。
- **位置 + 速度向量**：距離同時計入座標 (x, y) 與相鄰幀位移速度 (dx, dy)，方向錯誤的動作會被明顯扣分。
- **手部缺失遮罩懲罰**：保留每幀左右手「是否實際偵測到」的遮罩。老師有手、學生沒偵測到時，加上固定懲罰距離，不使用補齊的座標。
- **未偵測到手部**：學生有偵測到手的幀數比例過低時，總分上限 12 分，並提示「未偵測到手部，請將雙手舉入鏡頭內」。
- **靜止不動偵測**：雙手幾乎沒動，總分上限 10 分。
- **高頻亂晃懲罰**：手部位移過大且雜亂，總分上限 20 分。

### 驗證結果
`test_scoring_scenarios.py` 以 14 個本機句子驗證（學生資料為 MediaPipe 處理老師影片的結果）：

| 情境 | 分數中位數 | 目標 |
|---|---|---|
| 同一支老師影片 | 100.0 | 90~100 |
| 另一個句子的老師影片 | 47.5 | 30~55 |
| 雙手不在鏡頭內 | 12.0 | < 15 |
| 手在鏡頭內但完全不動 | 10.0 | < 15 |
| 隨機高頻亂晃 | 16.6 | < 30 |

「另一個句子」情境約 73% 的組合落在目標範圍內。老師手部動作較少的句子，分數會偏高。以上為影片模擬的結果，真人實機的表現可能不同。

## 專案檔案結構

```
Learn-Sign-Lauguage/
├── desktop_app.py               # 主程式：tkinter 介面、攝影機/影片擷取、MediaPipe 偵測與 67 點轉換
├── test_pipeline.py             # 評分核心（evaluate / calculate_score）與命令列測試流程
├── normalization.py             # 肩寬中心正規化與手部缺失處理，同時輸出左右手遮罩
├── load_how2sign_skeleton.py    # 讀取 CSV 句子清單與 OpenPose 骨架 JSON
├── test_scoring_scenarios.py    # 4 種情境的評分驗證腳本
├── requirements.txt             # Python 套件需求
├── how2sign_realigned_val.csv   # How2Sign 驗證集句子與時間標註（Tab 分隔）
├── val_2D_keypoints/            # 老師骨架（OpenPose JSON）
└── val_rgb_front/               # 老師示範影片（mp4，不納入版本控制）
```

| 檔案 | 職責 |
|---|---|
| `desktop_app.py` | 桌面視窗、倒數與錄製流程、MediaPipe Holistic 偵測、MediaPipe 轉 OpenPose 67 點（身體 25 + 左手 21 + 右手 21）、骨架繪製。偵測一律使用未翻轉畫面，之後才翻轉顯示。 |
| `test_pipeline.py` | `evaluate()` 回傳分數、評語與判定原因；`calculate_score()` 只回傳分數。直接執行可測試單一句子。 |
| `normalization.py` | `normalize_sequence()` 先正規化，再處理缺失的手部，並回傳逐幀遮罩。 |
| `load_how2sign_skeleton.py` | `load_sentence_clips()` 從 CSV 取得句子，並過濾出本機實際存在的資料夾；`load_clip_keypoints()` 讀取老師骨架與手部遮罩。 |
| `test_scoring_scenarios.py` | 印出 4 種情境的分數分布；MediaPipe 結果快取在 `scenario_cache/`。 |
| `requirements.txt` | numpy、pandas、scipy、opencv-python、pillow、mediapipe。 |

## 環境安裝與執行

### 需求
- Python 3.10 以上（開發與測試環境為 Python 3.14，Windows）
- 攝影機（沒有時可用影片檔模擬）
- 老師示範影片放在 `val_rgb_front/`，檔名為 `<SENTENCE_NAME>.mp4`（How2Sign 驗證集，需自行下載）

### 安裝
```bash
pip install -r requirements.txt
```

### 模型
首次啟動時，程式會自動下載 MediaPipe `holistic_landmarker.task`（約 14 MB）到 `models/`，不需要手動操作。第一次啟動需要網路連線。

### 啟動
```bash
python desktop_app.py
```

### 其他指令
```bash
python test_pipeline.py            # 單一句子的命令列評分測試
python test_scoring_scenarios.py   # 4 種情境的評分驗證
```

## 資料來源
- [How2Sign](https://how2sign.github.io/)：American Sign Language 資料集。
- [MediaPipe](https://ai.google.dev/edge/mediapipe)：即時骨架追蹤。
