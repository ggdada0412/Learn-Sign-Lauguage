# Learn-Sign-Language：單元化手語學習系統

結合 **How2Sign** 手語資料集、**MediaPipe** 即時骨架追蹤與**動態時間規整（DTW）**演算法的桌面應用程式。系統把本機可用的句子分成 3 個學習單元，引導使用者依「觀察 → 比劃 → 診斷」三個步驟練習，並用 0~100 分與具體建議告訴你哪裡做得不好。

## 核心功能

### 1. 單元化課程與步驟式學習
- **3 個學習單元**：依老師影片幀數（動作長度）由短到長均分，例如 Unit 1 基礎短句、Unit 2 日常表達、Unit 3 進階長句。
- **課程側邊欄**：列出各單元與句子（繁體中文翻譯），每句顯示歷史最高分，**≥80 分標示 ✅ 已通關**。進度存在本機 `learning_progress.json`，不會上傳。
- **步驟條**：頂部標示目前階段。
  1. **觀察與拆解**：看老師示範、自然的繁體中文翻譯與學習提示，可用慢動作與分段循環把動作看懂。
  2. **實戰比劃錄製**：開啟攝影機，倒數 3 秒後依老師影片時長自動錄製。
  3. **AI 診斷與複習**：顯示總分、分項指標與改善建議，提供「重看失分片段」、「再練一次」、「下一課」。
- **介面**：使用 customtkinter，支援深色／淺色切換（側邊欄左下角開關）。

### 2. 自然的繁體中文翻譯
`translations.json` 以 clip_id 為 key，每句包含 `zh_tw`（符合台灣用語的自然翻譯，非逐字直譯）與 `note`（學習提示）。介面會與英文原文並列顯示。

### 3. 老師影片：倍速與逐幀分段循環
- **倍速**：0.25x、0.5x、0.75x、1.0x、1.25x，隨時切換。播放位置依時間推進，切換倍速不會造成畫面錯亂。
- **分段循環（A-B 循環）**：完整播放、切 2／3／4 段，或自訂每 N 幀一段。介面會產生對應按鈕，例如「片段 1：1–63 幀」，點擊後只在該區間循環。
- **播放控制**：播放／暫停、上一幀／下一幀、重播，以及「Frame 42 / 189」進度條（可拖曳跳幀）。

### 4. 低分原因診斷
`evaluate()` 在不改變分數的前提下，額外回傳 `diagnostics`：

| 指標 | 內容 |
|---|---|
| 左右手個別偏差 | 分別計算左、右手誤差，指出「左手偏高」、「右手偏高」或「雙手皆有偏差」 |
| 位置 vs. 移動方向 | 拆分座標誤差與速度向量誤差，判斷主要失分是「位置／手型」或「軌跡／方向」 |
| 動作節奏 | 以 DTW 對齊路徑的平均偏移判斷「搶拍」、「落拍」或「節奏穩定」 |
| 失分最嚴重區段 | 把 64 幀誤差分成前／中／後段，換算回老師影片的幀範圍 |
| 手部偵測狀態 | 觸發缺手、靜止、亂晃懲罰時，說明改善方式（調整與鏡頭的距離、放慢速度避免模糊） |

診斷面板會顯示總分、4 條分項指標（左手準確度、右手準確度、動作軌跡、時間節奏）與 2~3 條建議。**「重看失分片段」**會把老師影片切到失分最多的幀區間，並降速為 0.5x 循環播放。

### 5. 精準評分與防作弊機制
- **肩寬中心正規化**：以兩肩中心為原點、肩寬為單位，不受距離與位置影響。
- **64 幀重取樣 + 20% 視窗限制 DTW**：帶狀 DTW（Sakoe-Chiba band），距離同時計入座標 (x, y) 與相鄰幀位移速度 (dx, dy)。
- **手部缺失遮罩懲罰**：保留每幀左右手「是否實際偵測到」的遮罩。老師有手、學生沒偵測到時加固定懲罰，不使用補齊座標。
- **未偵測到手部**：有偵測到手的幀數比例過低，總分上限 12 分。
- **靜止不動偵測**：雙手幾乎沒動，總分上限 10 分。
- **高頻亂晃懲罰**：手部位移過大且雜亂，總分上限 20 分。
- **鏡像處理**：偵測一律使用未翻轉畫面，左右手與 OpenPose 老師骨架同側，之後才翻轉顯示。

### 驗證結果
`test_scoring_scenarios.py` 以 14 個本機句子驗證（學生資料為 MediaPipe 處理老師影片的結果）：

| 情境 | 分數中位數 | 目標 |
|---|---|---|
| 同一支老師影片 | 100.0 | 90~100 |
| 另一個句子的老師影片 | 47.5 | 30~55 |
| 雙手不在鏡頭內 | 12.0 | < 15 |
| 手在鏡頭內但完全不動 | 10.0 | < 15 |
| 隨機高頻亂晃 | 16.6 | < 30 |

「另一個句子」情境約 73% 的組合落在目標範圍內；老師手部動作較少的句子，分數會偏高。「同一支影片」有一支為 89.1 分。節奏診斷以「學生整體提早／延後 25%」模擬驗證，能正確判為搶拍／落拍。以上為影片模擬的結果，真人實機的表現可能不同。

## 專案檔案結構

```
Learn-Sign-Lauguage/
├── desktop_app.py               # 主程式：customtkinter 介面、課程流程、播放器、攝影機與 MediaPipe 偵測
├── course.py                    # 課程資料：翻譯載入、單元劃分、學習進度儲存
├── test_pipeline.py             # 評分核心 (evaluate / calculate_score) 與診斷
├── normalization.py             # 肩寬中心正規化與手部缺失處理，輸出左右手遮罩
├── load_how2sign_skeleton.py    # 讀取 CSV 句子清單與 OpenPose 骨架 JSON
├── test_scoring_scenarios.py    # 4 種情境的評分驗證腳本
├── translations.json            # 句子的繁體中文翻譯與學習提示
├── requirements.txt             # Python 套件需求
├── how2sign_realigned_val.csv   # How2Sign 驗證集句子與時間標註 (Tab 分隔)
├── val_2D_keypoints/            # 老師骨架 (OpenPose JSON)
└── val_rgb_front/               # 老師示範影片 (mp4，不納入版本控制)
```

| 檔案 | 職責 |
|---|---|
| `desktop_app.py` | 視窗與步驟流程、老師影片播放器（倍速、分段、逐幀）、倒數與錄製、MediaPipe 轉 OpenPose 67 點、診斷面板。 |
| `course.py` | `build_units()` 劃分單元、`load_translations()` 載入翻譯、`ProgressStore` 讀寫 `learning_progress.json`。 |
| `test_pipeline.py` | `evaluate()` 回傳分數、評語、判定原因與 `diagnostics`；`calculate_score()` 只回傳分數。直接執行可測試單一句子。 |
| `normalization.py` | `normalize_sequence()` 先正規化，再處理缺失的手部，並回傳逐幀遮罩。 |
| `load_how2sign_skeleton.py` | `load_sentence_clips()` 從 CSV 取得句子並過濾出本機存在的資料夾；`load_clip_keypoints()` 讀取老師骨架與手部遮罩。 |
| `test_scoring_scenarios.py` | 印出 4 種情境的分數分布；MediaPipe 結果快取在 `scenario_cache/`。 |
| `translations.json` | 以 clip_id 為 key，內容為 `zh_tw` 與 `note`。 |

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

### 操作說明
1. 從左側選擇單元中的句子，閱讀翻譯與學習提示。
2. **步驟 1**：用倍速與分段按鈕反覆觀看老師示範，直到看懂動作。
3. **步驟 2**：按「開始比劃（3秒倒數）」。第一次按下時才會開啟攝影機；沒有攝影機時，改按「載入影片檔模擬比劃」。錄製期間會固定以 1.0x 完整播放老師影片。
4. **步驟 3**：查看分數、分項指標與建議。按「重看失分片段」複習，「再練一次」重新錄製，達 80 分後按「下一課」。

### 其他指令
```bash
python test_pipeline.py            # 單一句子的命令列評分測試
python test_scoring_scenarios.py   # 4 種情境的評分驗證
```

## 資料來源
- [How2Sign](https://how2sign.github.io/)：American Sign Language 資料集。
- [MediaPipe](https://ai.google.dev/edge/mediapipe)：即時骨架追蹤。
- [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter)：現代化桌面介面。
