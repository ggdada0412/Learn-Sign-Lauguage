# Learn-Sign-Language：單元化手語學習系統

結合 **How2Sign** 手語資料集、**MediaPipe** 即時骨架追蹤與**動態時間規整（DTW）**演算法的桌面應用程式。使用者登入後，在兩個學習單元中依「觀察 → 比劃 → 診斷」三個步驟練習，系統用 0~100 分與具體建議告訴你哪裡做得不好。學習進度綁定帳號，預留 Supabase 雲端資料庫，尚未設定時自動使用本機模式。

## 核心功能

### 1. 兩個學習單元與步驟式學習
- **2 個學習單元**：依資料集（`how2sign_realigned_val.csv`）原本順序劃分，不做排序。

  | 單元 | 句子範圍 | 句數 |
  |---|---|---|
  | 學習手語時的技巧細節 | 第 1~16 句 | 16 |
  | 小鳥照顧須知 | 第 17~38 句 | 22 |

- **單元切換器**：側邊欄上方是兩張單元卡片，點選即可切換，卡片顯示完成進度（例如「已完成 3 / 16 句」）與進度條。
- **課程側邊欄**：列出目前單元的句子（繁體中文翻譯），每句顯示歷史最高分，**≥80 分標示 ✅ 已通關**。
- **骨架動畫示範**：本機只有 14 句有老師影片，其餘 24 句沒有 mp4。沒有影片時，系統會用 OpenPose 骨架資料即時繪製骨架動畫當示範，倍速、分段與逐幀控制都可使用；補上 `val_rgb_front/<clip_id>.mp4` 後會自動改播影片。
- **步驟條**：頂部標示目前階段。
  1. **觀察與拆解**：看老師示範、自然的繁體中文翻譯與學習提示，可用慢動作與分段循環把動作看懂。
  2. **實戰比劃錄製**：開啟攝影機，倒數 3 秒後依老師影片時長自動錄製。
  3. **AI 診斷與複習**：顯示總分、分項指標與改善建議，提供「重看失分片段」、「再練一次」、「下一課」。
- **介面**：使用 customtkinter，支援深色／淺色切換（側邊欄左下角開關）。

### 2. 帳號系統
- 啟動後先顯示登入／註冊畫面（Email、密碼，註冊時另有顯示暱稱）。右上角標示連線狀態：「本機測試模式（待綁定 Supabase）」或「已連線至 Supabase 雲端」。
- 登入後主畫面頂部顯示「Hi, 暱稱」與「登出」按鈕，所有單元進度與歷史最高分都綁定目前帳號，不同帳號的進度互相獨立。

### 3. 自然的繁體中文翻譯
`translations.json` 涵蓋全部 38 句，以 clip_id 為 key，每句包含 `zh_tw`（符合台灣用語的自然翻譯，非逐字直譯）與 `note`（動作觀察重點）。介面會與英文原文並列顯示。

### 4. 老師示範：倍速與逐幀分段循環
- **倍速**：0.25x、0.5x、0.75x、1.0x、1.25x，隨時切換。播放位置依時間推進，切換倍速不會造成畫面錯亂。
- **分段循環（A-B 循環）**：完整播放、切 2／3／4 段，或自訂每 N 幀一段。介面會產生對應按鈕，例如「片段 1：1–63 幀」，點擊後只在該區間循環。
- **播放控制**：播放／暫停、上一幀／下一幀、重播，以及「Frame 42 / 189」進度條（可拖曳跳幀）。

### 5. 低分原因診斷
`evaluate()` 在不改變分數的前提下，額外回傳 `diagnostics`：

| 指標 | 內容 |
|---|---|
| 左右手個別偏差 | 分別計算左、右手誤差，指出「左手偏高」、「右手偏高」或「雙手皆有偏差」 |
| 位置 vs. 移動方向 | 拆分座標誤差與速度向量誤差，判斷主要失分是「位置／手型」或「軌跡／方向」 |
| 動作節奏 | 以 DTW 對齊路徑的平均偏移判斷「搶拍」、「落拍」或「節奏穩定」 |
| 失分最嚴重區段 | 把 64 幀誤差分成前／中／後段，換算回老師影片的幀範圍 |
| 手部偵測狀態 | 觸發缺手、靜止、亂晃懲罰時，說明改善方式（調整與鏡頭的距離、放慢速度避免模糊） |

診斷面板會顯示總分、4 條分項指標（左手準確度、右手準確度、動作軌跡、時間節奏）與 2~3 條建議。**「重看失分片段」**會把老師影片切到失分最多的幀區間，並降速為 0.5x 循環播放。

### 6. 精準評分與防作弊機制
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
├── course.py                    # 課程資料：翻譯載入、兩個單元的劃分
├── supabase_service.py          # 帳號與進度的服務抽象層 (Supabase 雲端 / 本機備援)
├── supabase_schema.sql          # Supabase 資料表與 RLS 權限，複製到 SQL Editor 執行
├── .env.example                 # Supabase 環境變數範本
├── test_pipeline.py             # 評分核心 (evaluate / calculate_score) 與診斷
├── normalization.py             # 肩寬中心正規化與手部缺失處理，輸出左右手遮罩
├── load_how2sign_skeleton.py    # 讀取 CSV 句子清單與 OpenPose 骨架 JSON
├── test_scoring_scenarios.py    # 4 種情境的評分驗證腳本
├── test_services.py             # 帳號與進度服務層的單元測試
├── translations.json            # 句子的繁體中文翻譯與學習提示
├── requirements.txt             # Python 套件需求
├── how2sign_realigned_val.csv   # How2Sign 驗證集句子與時間標註 (Tab 分隔)
├── val_2D_keypoints/            # 老師骨架 (OpenPose JSON)
└── val_rgb_front/               # 老師示範影片 (mp4，不納入版本控制)
```

| 檔案 | 職責 |
|---|---|
| `desktop_app.py` | 登入／註冊畫面、單元切換、步驟流程、老師播放器（影片或骨架動畫；倍速、分段、逐幀）、倒數與錄製、MediaPipe 轉 OpenPose 67 點、診斷面板。 |
| `course.py` | `build_units()` 依資料集順序切成兩個單元（索引 0~15、16~37），`load_translations()` 載入翻譯。 |
| `supabase_service.py` | 五個對外介面：`register_user`、`login_user`、`logout_user`、`get_user_progress`、`save_user_progress`。自動選擇 Supabase 或本機後端，UI 不需要知道資料存在哪裡。 |
| `supabase_schema.sql` | `profiles`、`learning_progress` 資料表、Row Level Security 規則、註冊時自動建立 profile 的觸發器。 |
| `test_services.py` | 本機模式實測；Supabase 模式以假的 client 驗證呼叫內容。 |
| `test_pipeline.py` | `evaluate()` 回傳分數、評語、判定原因與 `diagnostics`；`calculate_score()` 只回傳分數。直接執行可測試單一句子。 |
| `normalization.py` | `normalize_sequence()` 先正規化，再處理缺失的手部，並回傳逐幀遮罩。 |
| `load_how2sign_skeleton.py` | `load_sentence_clips()` 依 CSV 原始順序取得句子，並過濾出本機有骨架的資料夾；`load_clip_keypoints()` 讀取老師骨架、手部遮罩與原始幀編號。 |
| `test_scoring_scenarios.py` | 印出 4 種情境的分數分布；MediaPipe 結果快取在 `scenario_cache/`。 |
| `translations.json` | 38 句的 `zh_tw` 與 `note`，以 clip_id 為 key。 |

## 環境安裝與執行

### 需求
- Python 3.10 以上（開發與測試環境為 Python 3.14，Windows）
- 攝影機（沒有時可用影片檔模擬）
- 老師示範影片放在 `val_rgb_front/`，檔名為 `<SENTENCE_NAME>.mp4`（How2Sign 驗證集，需自行下載）

### 安裝
```bash
pip install -r requirements.txt
```

### 帳號與 Supabase 設定
**不設定也能使用**：沒有 `.env` 時，程式自動進入本機測試模式，可完整測試註冊、登入、登出與各帳號獨立進度。

| 模式 | 條件 | 資料位置 |
|---|---|---|
| 本機測試模式 | `.env` 未設定或仍是範例值 | `local_users.json`（密碼以 PBKDF2 雜湊儲存）與 `learning_progress.json` |
| Supabase 雲端模式 | `.env` 有有效的 `SUPABASE_URL` 與 `SUPABASE_ANON_KEY`，且已安裝 `supabase` 套件 | Supabase Auth 與 `learning_progress` 資料表 |

綁定 Supabase 的步驟：
1. 到 [Supabase](https://supabase.com/) 建立專案。
2. 在 Dashboard 的 **SQL Editor** 貼上 `supabase_schema.sql` 的全部內容並執行。
3. 複製 `.env.example` 為 `.env`，填入 **Project Settings → API** 的 Project URL 與 `anon` public key：
   ```
   SUPABASE_URL=https://xxxxxxxx.supabase.co
   SUPABASE_ANON_KEY=eyJ...
   ```
4. 重新啟動程式，登入畫面右上角會顯示「已連線至 Supabase 雲端」。

注意事項：
- `.env`、`local_users.json`、`learning_progress.json` 都已加入 `.gitignore`，不會被推上 GitHub。只能使用 `anon` key，不要放 `service_role` key。
- 若專案開啟了 Email 驗證，註冊後需先到信箱點擊驗證連結才能登入。
- 本機與雲端的帳號互相獨立，切換模式不會搬移既有資料。
- Supabase 部分目前只用假的 client 測試過呼叫內容，尚未用真實專案連線驗證。

### 模型
首次啟動時，程式會自動下載 MediaPipe `holistic_landmarker.task`（約 14 MB）到 `models/`，不需要手動操作。第一次啟動需要網路連線。

### 啟動
```bash
python desktop_app.py
```

### 操作說明
0. 註冊或登入帳號。
1. 在左側點選單元（「學習手語時的技巧細節」或「小鳥照顧須知」），再選擇句子，閱讀翻譯與學習提示。
2. **步驟 1**：用倍速與分段按鈕反覆觀看老師示範，直到看懂動作。
3. **步驟 2**：按「開始比劃（3秒倒數）」。第一次按下時才會開啟攝影機；沒有攝影機時，改按「載入影片檔模擬比劃」。錄製期間會固定以 1.0x 完整播放老師影片。
4. **步驟 3**：查看分數、分項指標與建議。按「重看失分片段」複習，「再練一次」重新錄製，達 80 分後按「下一課」。

### 其他指令
```bash
python test_pipeline.py            # 單一句子的命令列評分測試
python test_scoring_scenarios.py   # 4 種情境的評分驗證
python test_services.py            # 帳號與進度服務層測試
```

## 資料來源
- [How2Sign](https://how2sign.github.io/)：American Sign Language 資料集。
- [MediaPipe](https://ai.google.dev/edge/mediapipe)：即時骨架追蹤。
- [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter)：現代化桌面介面。
- [Supabase](https://supabase.com/)：雲端使用者與進度資料庫。
