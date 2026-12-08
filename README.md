# Suno → ComfyUI MV 工具包（MiniMax H3 本機生成）

把一首 Suno 生成的歌，做成**切點對齊節拍、附歌詞字幕**的完整 MV。
影片在自己電腦的 ComfyUI 上用 **MiniMax H3** 生成，全部是內建節點，不用點數。
副歌可以另外做成**對嘴**段落：人物對著鏡頭唱，嘴型跟著歌聲動。

<p align="center"><img src="docs/images/highlights.gif" width="560" alt="《汪洋》重製版 MV 精華片段"></p>

<p align="center"><img src="docs/images/shots_grid.jpg" alt="《汪洋》重製版其中 10 段畫面"></p>
<p align="center"><sub>範例《汪洋》重製版（3:58、27 段）其中 10 段：0.6 MP 生成，再用 RealESRGAN 放大到 1920×1080；05、09 是對嘴段落</sub></p>

---

## 目錄

- [需要的東西](#需要的東西)
- [整體流程](#整體流程)
- [圖文教學：從一首歌到 MV](#圖文教學從一首歌到-mv)
- [看片 → 修正：一輪一輪改到滿意](#看片--修正一輪一輪改到滿意)
- [run_mv.py 參考](#run_mvpy-參考)
- [在 ComfyUI 裡手動操作：放大、關鍵幀圖生影](#在-comfyui-裡手動操作放大關鍵幀圖生影)
- [人物長相一致：先做首幀（選用）](#人物長相一致先做首幀選用)
- [家庭錄影帶風格：日期戳記＋生活音效（選用）](#家庭錄影帶風格日期戳記生活音效選用)
- [對嘴段落（選用）](#對嘴段落選用)
- [重點段落用高畫質重做（選用）](#重點段落用高畫質重做選用)
- [放大到 1080p 與局部修正（選用）](#放大到-1080p-與局部修正選用)
- [實驗中：MiniMax H3 官方提示詞格式](#實驗中minimax-h3-官方提示詞格式)
- [風格與畫質測試紀錄](#風格與畫質測試紀錄)
- [各步驟細節](#各步驟細節)
- [檔案](#檔案)
- [授權提醒](#授權提醒)

---

## 需要的東西

- **ComfyUI**（新版，要有內建的 MiniMax H3 節點）
- **MiniMax H3 模型**，放進 `ComfyUI/models/`（下載：<https://huggingface.co/Comfy-Org/MiniMax-H3>）

  | 資料夾 | 檔名 | 大小 | 用在 |
  |---|---|---|---|
  | `diffusion_models/` | `minimax_h3_fl2va_pruned_int8_convrot.safetensors` | 19.5 GB | 一般段落 |
  | `diffusion_models/` | `minimax_h3_ref2va_pruned_int8_convrot.safetensors` | 19.5 GB | 對嘴（選用） |
  | `text_encoders/` | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 14.6 GB | 都要 |
  | `vae/` | `minimax_h3_video_vae_int8_convrot.safetensors` | 2.6 GB | 都要 |
  | `vae/` | `minimax_h3_audio_vae_fp32.safetensors` | 0.6 GB | 都要 |
  | `loras/` | `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` | 1.8 GB | 一般段落（[lightx2v](https://huggingface.co/lightx2v/Minimax-h3-Turbo)） |
  | `loras/` | `minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors` | 1.8 GB | 對嘴（選用） |

- **Python 3.8+**、**ffmpeg**（Windows：`winget install ffmpeg`）
- 對嘴另需 `pip install demucs`（第一次分離會下載約 80 MB 的模型）

---

## 整體流程

![整體流程](docs/images/pipeline.png)

| 步驟 | 做什麼 | 你要動手嗎 |
|---|---|---|
| ① Suno 歌曲 | 取得歌詞（含段落標籤）、節拍、每個字的演唱時間 | 提供歌曲（或請 Claude 透過 Suno 連接器抓） |
| ② `prepare_song.py` | 依節拍把整首歌切成每段約 9 秒，產生字幕 | 執行一行指令 |
| ③ 分鏡設定 | 每段要拍什麼畫面 | 自己寫，或請 AI 依歌詞寫 |
| ④ `write_prompts.py` | 組成英文提示詞（`shots.json`） | 執行一行指令 |
| ⑤ `run_mv.py` | 草稿 → 正式 → 對嘴 → 放大 → 剪輯，自動排進 ComfyUI | 執行一行指令，等它跑完 |
| ⑥ 看片 → 修正 | 看左上角有段號的看片版，挑要改的段落，改設定再跑一輪 | 看片、決定改哪裡 |

⑤ 也可以不用 `run_mv.py`，自己把工作流程拖進 ComfyUI 一段一段按 Run（見[圖文教學 Step 5b](#圖文教學從一首歌到-mv)）。

### 為什麼這樣分

```
文生影草稿 0.3 ──► 看片版挑段落 ──► 文生影正式 0.6 ──► 對嘴 ──► 放大 1080p ──┐
                                                                              ├─► 疊回 ──► 剪輯
               某一鏡有錯 ──► 修好一張關鍵幀 ──► 關鍵幀圖生影 0.6 ──► 放大 1080p ┘
```

- **先草稿、後正式**：0.3 約 5 分鐘一段，先看構圖、挑段落；確定後再用 0.6 跑正式版，約 13 分鐘一段
- **生成和放大分開做**：H3 直接開到 1080p 很慢、記憶體也不夠，所以用 0.6 生成，再用 RealESRGAN 放大
- **錯誤只修那一鏡**：整段重跑常常修好一處、壞了另一處。修好一張關鍵幀當首尾幀，只重新生成那幾秒，再疊回原段落的時間點
- **自動化和手動的分工**：
  - `run_mv.py` 負責排程、跳過已完成的段落、看門狗、疊回、剪輯
  - `workflows/` 裡的兩個工作流程讓你在 ComfyUI 裡一支一支試，看到畫面再決定
  - 修關鍵幀要先看過畫面才知道改哪裡，所以是人來做
- **一輪一輪修**：看完片只重做要改的段落，其他段落沿用上一輪，見[看片 → 修正](#看片--修正一輪一輪改到滿意)

---

## 圖文教學：從一首歌到 MV

### Step 1　準備一個資料夾

```
projects/我的歌/
├─ 我的歌.mp3                原曲
├─ suno_retrieve.json        歌名、風格、帶 [Verse]/[Chorus] 標籤的歌詞
├─ suno_analysis.json        BPM、調性、拍子
└─ suno_alignment.json       每個字的演唱時間
```

三份 JSON 是 Suno API 的回傳內容。用 Claude 搭配 Suno 連接器時，給它歌曲連結，它會幫你存好。

### Step 2　依節拍切段

```
python prepare_song.py projects/我的歌 --folder my_song_mv
```

會產生 `分鏡草稿.md`，打開就能看到每段的時間、段落和歌詞：

| # | 時間 | 長度 | 段落 | 歌詞 | 畫面 |
|---|---|---|---|---|---|
| 03 | 0:17–0:26 | 8.8s | 主歌一 | 你又夢見那片海 / 潮水退得很遠 | （待寫） |
| 04 | 0:26–0:35 | 8.3s | 主歌一 | 他背對著你 / 一直走 一直走 | （待寫） |
| 09 | 1:13–1:22 | 8.8s | 副歌一 | 你追尋是一片的汪洋 / 是你流乾淚水的海洋 | （待寫） |

切點都在拍子上，每個段落從人聲進來前的強拍開始，不會切在一個字唱到一半。

### Step 3　寫分鏡

在資料夾裡建立 `分鏡設定.json`，寫共用風格、角色外型、每段 1～3 個鏡頭：

```jsonc
{
  "style": "Dreamlike surreal live-action music video shot, cinematic: moonlit deep teal …",
  "characters": { "the woman": "a young East Asian woman in her late twenties with long loose black hair …" },
  "shots": {
    "9": { "zh": "她站在汪洋中央的小沙洲，眼淚落下化成整片海",
           "chars": ["the woman"],
           "overview": "The chorus opens into a vast surreal ocean …",
           "shots": ["Wide aerial shot: she stands alone on a tiny sandbar …",
                     "Close-up: a tear falls and the sea rises around her …"] }
  }
}
```

完整範例見 [`examples/汪洋/分鏡表.md`](examples/汪洋/分鏡表.md)。

### Step 4　產生提示詞（和 ComfyUI 工作流程）

```
python write_prompts.py  projects/我的歌
python build_workflow.py projects/我的歌
```

`write_prompts.py` 產生 `shots.json`（每段的英文提示詞），`run_mv.py` 只需要它。
`build_workflow.py` 再產生 `我的歌MV_MiniMaxH3_本機.json`，要在 ComfyUI 手動操作時才用得到。不管幾段，都會自動排好提示詞節點：

<p align="center"><img src="docs/images/comfyui_prompts.png" width="640" alt="ComfyUI 裡的分鏡提示詞區"></p>
<p align="center"><sub>拖進 ComfyUI 後的樣子：中間每一格是一段的提示詞（可以直接改文字），右邊每 9 段接一個 Create List</sub></p>

### Step 5　用 run_mv.py 生成（建議）

在專案資料夾放一份 `mv.json`（範例 [`examples/mv.json`](examples/mv.json)），最少只要：

```json
{"name": "mysong", "title": "我的歌", "shots": "all", "lipsync": [4, 5, 12]}
```

```
python run_mv.py projects/我的歌 --stages draft,cut      # 先全部 0.3 草稿（每段約 5 分鐘）→ 看片版，挑段落
python run_mv.py projects/我的歌                          # 0.6 正式 → 對嘴 → 放大到 1080p → 剪輯
```

- ComfyUI 開著就好，不用打開任何工作流程；`run_mv.py` 直接送 API
- 中途斷掉，重跑同一行就會接著做（已經有成品的段落都會跳過）
- 每段卡住會自動中斷、跳過，寫進 `run_mv.log`
- 成品：`我的歌_MV.mp4`（正式版）和 `我的歌_MV_標號.mp4`（看片版）

### Step 5b　手動在 ComfyUI 生成

不用 `run_mv.py`，想自己一段一段看的話：

1. 把 `我的歌MV_MiniMaxH3_本機.json` **拖進 ComfyUI**
2. 左邊 `clip_no` 設 **1**，視窗上方 **Run 旁的批次數量設 1**，按 **Run** → 先看第 1 段的畫面和速度
3. 滿意後 `clip_no` 設 **2**、批次數量設**剩下的段數**，按一次 Run，就會一段一段跑完
4. 檔案存在 `ComfyUI/output/my_song_mv/shot_01_00001_.mp4`、`shot_02_…` …

> 某段不滿意：`clip_no` 設那段、`reroll` +1、批次數量 1，按 Run。新檔不會蓋掉舊檔，剪輯時自動用最新的。

### Step 6　剪成 MV、看片

```
python assemble_mv.py --project projects/我的歌 --allow-missing --subs --labels   # 修改用
python assemble_mv.py --project projects/我的歌 --subs                            # 成品
```

修改用版本的左上角會標出「第幾段・哪個版本」，還沒生成的段落是黑畫面，方便邊跑邊看：

<p align="center"><img src="docs/images/review_cut.jpg" width="720" alt="修改用版本：左上角段號、下方歌詞"></p>

`run_mv.py` 跑完會自動剪好這兩支；手動生成的話用上面的 `assemble_mv.py`。

### Step 7　看片、修正

把要改的段號和想要的樣子記下來，照下一節「看片 → 修正」改設定、再跑一輪。

---

## 看片 → 修正：一輪一輪改到滿意

第一版跑完通常會有幾段不對：道具長得不一樣、少了一個動作、慢了半拍。**不用整支重跑**，每一輪只重做要改的段落，其他段落沿用上一輪的成品。

![一輪一輪修正](docs/images/revision_loop.png)

### 實例：《讓我留下來》v2 → v5

<p align="center"><img src="docs/images/revision_letmestay.jpg" width="900" alt="《讓我留下來》v2 到 v5 的修正前後"></p>

| 版 | 要改的地方 | 做法 | 時間 |
|---|---|---|---|
| v3 | 3 面具只遮半邊臉、12 面具被畫成口罩、15 兩人睡覺位置跳來跳去、25 窗戶有玻璃 | 改提示詞重新生成 3、12、15、25 | 約 75 分鐘 |
|  | 16 推鏡慢半拍 | `{"shift": 0.458}` 整段往前挪 11 格 | 不用生成 |
|  | 23 不要對嘴 | 從 `lipsync` 拿掉 | 不用生成 |
| v4 | 12 沒有撕面具、25 看不到花瓣飛走 | 動作寫成**開場第一個鏡頭**、寫成「一片接一片」的過程，`reroll` 換種子 | 約 46 分鐘 |
| v5 | 12 的面具變成全臉款 | 把第 3、11 段的面具定義補進第 12 段的 `Characters:`，再換種子 | 約 31 分鐘 |
|  | 12 第三鏡開頭又出現面具（0.5 秒） | 剪輯修：前一鏡放慢 13% 蓋掉 | 幾秒鐘 |

### 每一輪要改的設定

v5 的 `mv.json`（只重做第 12 段，其他段落從 v4 的成品拿）：

```jsonc
{
  "name": "let_me_stay_v5",                       // 這一輪的輸出前綴
  "title": "讓我留下來",
  "shots": [12],                                   // 這一輪要重新生成的段落
  "lipsync": [4, 5, 12, 14, 21, 22],               // 對嘴段落（只會重做 shots 裡有的）
  "reroll": {"12": 2},                             // 換種子：同一段每換一次 +1
  "base": {"final": "let_me_stay_v4_cut",          // 沒重做的段落從上一輪的成品拿
           "final_lip": "let_me_stay_v4_cut_lip"},
  "folders": {"out": "let_me_stay_v5_cut",         // 這一輪的成品，下一輪的 base 指到這裡
              "out_lip": "let_me_stay_v5_cut_lip"},
  "fixes": {},                                     // 首尾幀修正、對拍（v3 的 16 對拍已經在 base 的成品裡，不要再加一次）
  "notes": {"12": "v5 撕面具（同 3、11 款）"}       // 看片版左上角的附註
}
```

```
python run_mv.py projects/讓我留下來 --stages hq,lip,up,fix,cut --version v5
```

下一輪只要：`name` 和 `folders` 換成 v6、`base` 指到 `let_me_stay_v5_cut`、`shots` 換成要改的段落。改提示詞前先把 `shots.json`、`mv.json` 備份一份（例如 `記錄/shots_v4備份.json`），改壞了可以退回。

### 修正的訣竅

- **動作要放在最前面、寫成過程**：「撕下面具」只寫一句，H3 常常跳過。寫成「一開場他戴著面具 → 抓住邊緣 → 一把扯下 → 甩到地上碎掉 → 露出臉」，而且放在第一個鏡頭
- **「一片一片」要寫出順序**：「花瓣飛出窗外」會變成一團或完全沒有；寫「第一片先飄出去，接著第二片、第三片……一片接一片」才會一片一片出現
- **道具、人物的外型每段都要寫**：H3 不知道其他段長什麼樣。第 12 段少了面具的定義，就自己生了一款全臉面具。把 `Characters:` 那一行的定義原封不動寫進每一段，必要時再加一句否定（「不是全臉面具，嘴巴不會被遮住」）
- **提示詞對了還是不對，就換種子**：種子是 `20261125 + 段號×1000 + reroll`，同一段沒改 `reroll` 會用同一顆種子。改了提示詞構圖還是很像上一版時，`reroll` +1
- **只有零點幾秒多出來的東西，用剪輯修**：先找換鏡點，把前一鏡放慢一點蓋過去，對嘴段落的嘴型也不會動到：

  ```
  # 1. 找換鏡點（秒）
  ffmpeg -i shot_12_00001_.mp4 -vf "select='gt(scene,0.25)',showinfo" -f null - 2>&1 | grep pts_time
  # 2. 第 34～126 格（93 格）放慢成 105 格，跳過第 127～138 格（有面具的 0.5 秒），總長不變
  ffmpeg -i 原片.mp4 -filter_complex "[0:v]trim=end_frame=34,setpts=PTS-STARTPTS[a];[0:v]trim=start_frame=34:end_frame=127,setpts=(PTS-STARTPTS)*105/93,fps=24[b];[0:v]trim=start_frame=139,setpts=PTS-STARTPTS[c];[a][b][c]concat=n=3:v=1:a=0[v]" -map "[v]" -c:v libx264 -crf 14 修好.mp4
  ```

  修好的片段放回這一輪的 `<name>_cut_lip`（或 `_cut`）資料夾，再跑 `--stages cut`。**之後只能跑 `cut`**，跑 `fix` 會用沒修過的片段蓋回去
- **給人看之前先抽格檢查**：每段抽 8 格拼成一張圖，自己先確認動作有沒有出來、有沒有多出不該有的東西：

  ```
  ffmpeg -ss 92.8 -i 我的歌_MV_v5.mp4 -t 8.4 -vf "fps=2,scale=240:-1,tile=6x3" -frames:v 1 第12段.jpg
  ```

- **跑的時候不要用 GPU 做別的事**（算圖、遊戲）：H3 一步會從 1～2 分鐘變成十幾分鐘，觸發看門狗

---

## run_mv.py 參考

分鏡寫好之後，可以把整條流程交給 `run_mv.py`。它會依序跑：文生影草稿、正式版、對嘴、放大、圖生影修正、疊回、剪輯。

```
python run_mv.py projects/我的歌 --stages draft,cut      # 1. 全部 0.3 草稿 → 看片版，挑段落
python run_mv.py projects/我的歌                          # 2. 0.6 正式版 → 對嘴 → 放大 → 剪輯
python run_mv.py projects/我的歌 --stages fix,cut --version v2   # 3. 看完片，修幾個鏡頭再剪一版
```

設定寫在專案的 `mv.json`，範例見 [`examples/mv.json`](examples/mv.json)，完整欄位說明在 `run_mv.py` 開頭。

**mv.json 欄位**
- 正式段落、對嘴段落；要修的鏡頭：關鍵幀、提示詞、起訖秒數
- `"title"`：成品檔名用的歌名
- `"reroll"`：換種子重抽（正式和對嘴都套用）
- `"keyframes"`：`{"5": {"first": "首幀/05.png", "last": "首幀/05_end.png"}}`，草稿和正式版都用指定的首幀／尾幀生成（見「人物長相一致」）
- `"draft_shots"`：只跑這幾段草稿，例如 `[1, 2, 3]`
- `"base"`：這一輪只重做部分段落時，其餘段落從哪個資料夾拿（通常是上一輪的 `_cut`、`_cut_lip`）
- `fixes` 裡的 `{"shift": 0.458}`：整段往前挪（動作比拍子慢時用），片段要比段落長 shift 秒以上
- 修正片段的起訖會自動對齊 0.5 秒內最近的換鏡點；起訖已經手動對好的，加 `"snap": false`
- `"vars"`：很多鏡頭共用同一段長的風格描述時寫在這裡，提示詞裡用 `{STYLE}` 引用
- `"notes_from"`：讀上一版的段落說明，看片版的標籤會接著上一版寫
- 關鍵幀（修手、畫上指定的細節）還是要人來做：看完畫面再決定改哪裡，存成圖片寫進 `mv.json`，其他交給程式

**執行方式**
- 已經有成品的段落都會跳過，中途斷掉的話，重跑同一行就會接著做
- 用 `templates/MiniMaxH3_api.json`（API 格式的 H3 文生影／圖生影工作流程）直接送 ComfyUI，不用先在瀏覽器裡開工作流程
- 開始前會等 ComfyUI 佇列空下來；工作一次送一個，有看門狗，卡住就中斷、跳過、寫進 `run_mv.log`（見下面「看門狗怎麼判斷卡住」）
- `--dry-run` 只列出會做哪些事

**輸出**
- 資料夾：`<name>_draft`、`_hq`、`_hq_lipsync`、`_final`、`_final_lip`、`_fix_<key>`、`_fixup_<key>`、`_out`、`_out_lip`
- 對嘴工作流程會另存成 `對嘴_<name>.json`，不會蓋掉專案裡原本的對嘴工作流程

### 看門狗怎麼判斷卡住

`run_mv.py`、`upscale_clips.py` 都用 `comfy_client.py` 送工作：

- 送出前先等佇列空下來，不會疊工作
- **排隊的時間不算**：前面有別的工作時，從這個工作真的開始執行才計時
- 第一步太久（預設 25 分鐘，載入模型可能很慢）、步與步之間太久（預設 10 分鐘；`run_mv.py` 的 0.6 生成和對嘴放寬到 15 分鐘）、總時間太久 → 判定卡住
- 卡住時**只處理自己的工作**：從佇列刪掉，正在跑的是它才中斷，再等 ComfyUI 空下來才送下一個

---

## 在 ComfyUI 裡手動操作：放大、關鍵幀圖生影

`workflows/` 裡有兩個工作流程，**拖進 ComfyUI 就能用**。只用內建節點，每個工作流程左邊都有一張說明卡。

### workflows/放大1080p.json

| 節點 | 作用 |
|---|---|
| Load Video | 選要放大的影片（按 upload，或先放進 ComfyUI 的 input 資料夾） |
| 拆成畫面 | 拆出每一格畫面和聲音 |
| RealESRGAN ＋ 放大 4 倍 | 每格放大 4 倍，補出細節 |
| 縮成 1920×1088 | lanczos 縮回 1080p，置中裁切 |
| 接回影片 ＋ Save Video | 接回原本的聲音，存到 `output/upscaled/` |

需要 `models/upscale_models/RealESRGAN_x4.pth`。RTX 3090 上一段 10 秒約 10 分鐘（x4 模型；換成 `RealESRGAN_x2plus.pth` 約 3 分鐘，見下方「放大到 1080p」）。

### workflows/關鍵幀圖生影.json

| 節點 | 作用 |
|---|---|
| 首幀／尾幀 | 上傳修好的關鍵幀。兩格放同一張，就是「從這張畫面出發，也停在這張畫面」，動作會很小、很穩 |
| 提示詞 | H3 格式：風格 → 鏡頭內容 → 輕微動作 → 限制條件 → 環境音 |
| 解析度 | 0.6 = 1056×608（正式）；0.3 = 736×416（草稿） |
| MiniMax H3 首尾幀生成 | `length` 是影格數，要是 17 的倍數加 5（124≈5 秒、243≈10 秒、362≈15 秒） |
| seed | 不滿意就改數字重抽 |
| 步數 8 | 搭配 Turbo LoRA。用 fl2va 模型和 fl2v turbo 8 步 LoRA；對嘴用的是另一組 ref2va 模型 |
| Save Video | 存到 `output/keyframe_i2v/` |

**教學：修一個手指畫錯的鏡頭**

1. 找出錯的那一格：`ffmpeg -ss 1.5 -i shot_14_00001_.mp4 -frames:v 1 frame.png`
2. 修圖：用圖片編輯模型把手修好（「舉起的手，手背朝鏡頭，手指張開」最穩），要加的細節（例如無名指上的紅線）自己畫上去
   - 先放大加格線，數清楚是哪一根手指
   - 修完裁一塊放大確認，六根手指的圖不要用
3. 打開 **關鍵幀圖生影**，首幀、尾幀都放這張圖
4. 提示詞只寫輕微動作，再加限制條件，例如：
   > close-up of a raised left hand ... the wind blows, the city lights drift behind it, the fingers tremble slightly; the camera slowly pushes in. Only this one hand is in the frame for the whole clip; the hand keeps five fingers and the same pose.
   - 霓虹場景加上 "the hand stays naturally lit and never glows"，不然整隻手會被染成粉紅色
5. Run，看結果；不滿意就改 seed 重抽
6. 用 **放大1080p** 放大
7. 找原段落的換鏡點：
   ```
   ffmpeg -i shot_14_00001_.mp4 -vf "select='gt(scene,0.2)',showinfo" -f null - 2>&1 | grep pts_time
   ```
8. 用 `overlay_inserts.py` 蓋回那幾秒，或寫進 `mv.json` 的 `fixes` 交給 `run_mv.py`

要重新產生這兩個工作流程（例如模型檔名換了）：`python build_tool_workflows.py`

---

## 人物長相一致：先做首幀（選用）

只用文字生成時，同一個角色在每一段會長得不太一樣：有的段落比較老，有的段落像換了一個人。
H3 只吃首幀和尾幀，沒辦法直接放角色參考圖，所以要先把參考圖做成首幀：

1. **做定裝照**：每個角色準備一張清楚的正面照，放在 `角色/`（可以用 `make_cast.py` 做，見〈家庭錄影帶風格〉的定裝照一節）。
2. **做首幀**：用 `make_keyframe.py`（Qwen-Image-Edit-2509＋Lightning 4 步，一張約 1 分鐘）把定裝照放進該段的場景：
   ```
   python make_keyframe.py key_05 "Close-up of the woman in image 1 on a foggy pier at blue hour, facing the camera" 角色/女主.png --seed 1005 --copy-to projects/我的歌/首幀/05.png
   python make_keyframe.py key_21 "An old photo of the woman in image 1, the man in image 2 and the boy in image 3 on a beach" 角色/女主.png 角色/男主.png 角色/小孩.png
   ```
   提示詞用 "the woman in image 1" 指定誰是誰，最多放 3 張參考圖。
3. **寫進 mv.json**：`"keyframes": {"5": {"first": "首幀/05.png"}}`，再跑 `run_mv.py`。已經有成品的段落會跳過，要重做就先把舊片段移走。

**修首幀**：把做好的首幀當 image 1，提示詞寫 `Same photo as image 1 ... change only ...`。只改要改的地方，例如眉毛、手的位置、拿掉某個物件。

**一鏡到底的動作**（摺紙船、俯身親額頭）：從首幀用同樣的方法改出尾幀，兩張都給 H3，提示詞寫 `One continuous shot, no cuts`。
這樣中間不會憑空變出東西，也比較不會自己加切點。如果還是切了，就剪出中間連續的那一段，再放慢補足長度。

**手機、照片裡的小臉**：影片模型很容易把這些小臉糊掉。直接用做好的清楚首幀加一點慢推（ffmpeg `zoompan`），比生成可靠。

### 用 check_cuts.py 檢查切點

H3 有時會在一鏡到底的段落自己切鏡，或在片尾剛好切到下一個畫面，剪進 MV 後就會閃一下。生成完先掃一次：

```
python check_cuts.py --project projects/我的歌 --clips <ComfyUI output>/mysong_hq
python check_cuts.py --video projects/我的歌/我的歌_MV.mp4
```

- 標「跳鏡」的段落：分鏡寫 1 鏡，片段卻有切點。可以加尾幀重做，或剪出連續的部分。
- 標「閃格」的段落：切點落在片尾前 0.1 秒內。在該切點前截斷，最後一格靜止補足長度（`trim=end=…,tpad=stop_mode=clone`）。

### 調膚色

畫面偏冷時，孩子的臉容易看起來氣色不好。用 ffmpeg `colorbalance` 調時要**減綠、加紅**，不要減藍：
減藍會讓臉偏黃，看起來反而發綠。

```
colorbalance=rm=0.08:gm=-0.08:bm=0.03:gh=-0.04,eq=brightness=0.05:gamma=1.12
```

---

## 家庭錄影帶風格：日期戳記＋生活音效（選用）

像翻出一捲老家庭錄影帶：每一鏡是孩子成長的不同時刻，右下角有拍攝日期，
歌的底下隱約聽得到笑聲、呼吸、水聲。範例是《睡在我手臂上》（3:27、52 鏡、4:3），
一鏡跟一個小節或半小節，比一般 9 秒一段短很多。

| 步驟 | 用什麼 | 說明 |
|---|---|---|
| ① 切點 | `shots.json` | 每鏡的 `start`／`end`。家庭錄影帶節奏快，建議照小節切（2～4 秒一鏡），不用 `prepare_song.py` 的 9 秒段落 |
| ② 定裝照 | `make_cast.py` | 每個角色、每個年紀一張（嬰兒、1 歲、3 歲、6 歲⋯⋯）。Z-Image 從文字畫，大一點的年紀用 Qwen-Image-Edit 從定稿改。年紀對不上是最常被抓到的問題（見下方〈定裝照〉） |
| ③ 每鏡首幀 | `make_keyframe.py` | 定裝照放進場景。同一鏡用不同 `--seed` 做 2 張，放大看手和人數再挑 |
| ④ 每鏡影片 | `workflows/關鍵幀圖生影.json` | 首幀＋提示詞 → H3。H3 會同時生成聲音，提示詞的 `overall_soundscape` 寫想要的生活音效 |
| ⑤ 剪輯 | `home_video.py` | 日期戳記、片段音效、歌詞、個別鏡頭的調色和起點，一次剪好 |

```
python home_video.py projects/我的歌 --init         # 產生 home_video.json，填每鏡的日期
python home_video.py projects/我的歌 --labels       # 看片版：左上角標段號
python home_video.py projects/我的歌 --version v2   # 成品：我的歌_MV_v2.mp4
python home_video.py projects/我的歌 --sfx-report   # 列出每鏡的音效有沒有用、為什麼
```

`home_video.json` 範例（完整欄位見 `home_video.py` 開頭的說明、`examples/home_video.json`）：

```json
{
  "size": "960x720",
  "look": "stamp",
  "v8_shots": [52],
  "dates": {"1": "2018.06.14 14", "22": "2020.11.02 15"},
  "trim": {"30": 2.2},
  "grade": {"19": "eq=brightness=-0.07:gamma=0.80:saturation=0.95"},
  "sfx": {"gain": {"13": 4, "50": -8}, "offset": {"34": 0.8}, "force": [34]}
}
```

- **`look`**：`stamp` 只加日期（畫面保持乾淨，推薦）；`v8` 全片加 V8 錄影帶質感（降解析、色偏、雜訊、暗角）；`none` 什麼都不加。
  `v8_shots` 的段落一律加 V8，適合「電視上播的當年錄影」這種片中片。
- **片段音效**：每鏡只取剪進成品的那一截聲音，音量拉齊到 −34 dBFS，壓在原曲底下（歌大聲時自動再壓低）。
  H3 有時會在片段裡配上背景音樂或哼唱，聽起來像音樂的段落（主頻長時間穩定）會自動跳過；
  哭聲常被誤判成音樂，用 `force` 強制使用。`gain` 調個別音量，`offset` 指定從第幾秒取聲音（笑聲在後段時）。
- **`trim`**：動作在片段後段（例如最後才笑），從第幾秒開始用，聲音也一起對齊。
- **`grade`**：個別鏡頭顏色跑掉時，用 ffmpeg 的 `eq`、`colorbalance` 調，不用重新生成。

### 定裝照：從文字畫、換年紀

<p align="center"><img src="docs/images/cast_sheet.jpg" width="560" alt="定裝照總覽"></p>
<p align="center"><sub>《睡在我手臂上》的定裝照：爸爸、媽媽各 3 個候選，孩子從新生兒到 6 歲</sub></p>

```
python make_cast.py examples/角色.json              # 所有角色：Z-Image Turbo 從文字畫，每個角色 count 張候選
python make_cast.py examples/角色.json dad boy3     # 只畫這幾個
python make_cast.py examples/角色.json --age boy6   # 換年紀：從定稿的 boy3 改成 6 歲（Qwen-Image-Edit）
```

- **從文字畫**：一張畫出同一個人的正面、四分之三側面、側面（小孩兩格）。外型寫具體的辨識特徵：髮型、單雙眼皮、痣、鬍渣、衣服。
- **換年紀**：只用文字分別畫 3 歲和 6 歲，常常變成兩個不同的小孩。先挑定一張，再從它改，五官才接得上。
- 成品在 `角色.json` 旁邊的 `定裝/`，另外拼一張 `定裝總覽.jpg`。挑好的存成 `定裝/定稿/角色鍵.png`。
- 想在 ComfyUI 裡一張一張做：`workflows/定裝照_ZImage.json`、`workflows/定裝照_換年紀.json`。

### 用 Dreamina 做（ComfyUI 節點）

本機算不動、或想要 720p 以上的畫質時，可以在 ComfyUI 裡直接用自己的 Dreamina 帳號生成：

1. 安裝官方 `dreamina-canvas` CLI，執行 `dreamina-canvas auth login` 登入
2. 把 `custom_nodes/comfyui-dreamina-cli` 整個資料夾複製到 ComfyUI 的 `custom_nodes/`，重開 ComfyUI
3. 打開工作流程：
   - `workflows/Dreamina_定裝照.json`：從文字畫定裝照、從定稿換年紀（Seedream）
   - `workflows/Dreamina_分鏡到影片.json`：定裝照 → 分鏡首幀（Seedream，一次出 2 張候選）→ 挑一張 → 影片（Seedance）

| 節點 | 做什麼 |
|---|---|
| Dreamina 生圖片・定裝／分鏡 | Seedream 等圖片模型。接參考圖，提示詞用 `[圖1]` `[圖2]` 指定；沒接就是從文字畫。`count` 出幾張候選 |
| Dreamina 生影片 | Seedance 首幀（＋尾幀）圖生影，會一起生成聲音 |
| Dreamina 生影片・多參考圖 | 最多 6 張參考圖，不當首幀 |

**不會亂扣點**：`run_mode` 預設**只報價**，只顯示要花幾點；改成 **generate 生成** 才會真的生成，而且報價超過 `credit_ceiling` 就停止。
同樣的輸入再按一次 Run，直接用已經下載的結果，不會重複扣點。生成的檔案在 ComfyUI `output/dreamina/`。

### 本機 H3 和 Dreamina 比一比

<p align="center"><img src="docs/images/local_vs_dreamina.gif" width="560" alt="本機 H3 與 Dreamina 同一鏡比較"></p>
<p align="center"><sub>同一鏡、同樣的首幀構想：左邊本機 MiniMax H3 0.3 MP 草稿，右邊 Dreamina Seedance（720p）</sub></p>

<p align="center"><img src="docs/images/generation_time.png" alt="生成時間比較"></p>

| | 本機 MiniMax H3（RTX 3090） | Dreamina Seedance |
|---|---|---|
| 一鏡要等 | 4 秒的鏡頭約 2 分鐘、8 秒約 4 分鐘（0.3 MP 草稿） | 2～5 分鐘，跟片長關係不大 |
| 一整輪 | 一次只能跑一鏡：22 鏡 58 分鐘，跑的時候電腦很卡 | 同時送出：9 鏡 5 分鐘 |
| 畫質 | 0.3 MP（736×416）；0.6 MP＋放大要 25～30 分鐘一鏡 | 720p 起，細節和光線比較好；手指一樣會崩，要挑候選 |
| 費用 | 不花點數（電費） | 2.0 Fast 每秒 6 點、2.5 每秒 20 點；首幀一張約 6 點 |
| 適合 | 先做草稿確認分鏡、節奏 | 定稿的正式版 |

《睡在我手臂上》的做法：先用本機 H3 做 22 鏡草稿確認節奏和分鏡，正式版 52 鏡全部用 Dreamina，再改了 8 輪。

### 看片修正時常見的問題

《睡在我手臂上》改了八輪，下面是最常被抓到的問題和解法：

| 問題 | 解法 |
|---|---|
| 手指崩、多一隻手 | 手藏進被子或放在畫面外；首幀和尾幀放同一張，動作變小；做 2～4 張首幀候選，放大挑手正常的；提示詞加 "no other hands, arms or people ever appear" |
| 小孩年紀前後不一 | 定裝照照年紀分開做；後段的鏡頭拿同年紀、已經滿意的那一鏡畫面當參考圖 |
| 人物沒在呼吸、像靜止畫面 | 提示詞寫出具體的小動作：肩膀隨呼吸起伏、睫毛顫動、臉蹭一下手臂、手指動一動 |
| 背景（門、窗簾）在動 | 鏡頭移動會讓背景看起來在動：改成 "locked-off static camera"，並寫明門窗 "stay completely closed and still" |
| 光太強、多一塊不知道哪來的亮光 | 修首幀：`Same photo as image 1 ... change only the lighting`，寫清楚光源在哪、多暗 |
| 憑空多出人 | 首幀裡就不要有那個人；提示詞寫 "only the two of them" |
| 動作節奏不對（例如吹蠟燭前等太久） | 提示詞寫 "right from the first moment ..."；或用 `trim` 從動作開始的地方用 |
| 顏色太暗、太綠、不夠日系 | `grade` 調色；全片風格在首幀提示詞就統一（例如 cream／pale blue，避免 cyan-green） |
| 片段音效太大、太小、是音樂 | `sfx` 的 `gain`、`force`、`skip`；`--sfx-report` 看每鏡的判定 |

## 對嘴段落（選用）

![兩種生成方式](docs/images/two_modes.png)

一般段落只看文字生成，人物不會照著歌詞張嘴。對嘴是**第二階段**：所有段落先用一般方式跑完、剪好，看完整支片後，再挑想讓人物開口唱的段落。

對嘴版是從原本的片段重新生成：

- 自動偵測原片段裡的硬切點，把**第 0 格和每個切點後的第一格**當錨點 → 場景、人物、構圖、剪接點都跟原本一樣
- 那段的人聲（Demucs 從原曲分離、切出 10 秒）錨定在第 0 格 → 動作和嘴型重新生成，跟著歌聲
- 原本的片段永遠保留，對嘴版另存一個資料夾，剪輯時指定才換上

```
pip install demucs
python build_lipsync_workflow.py projects/我的歌 --shots 5,9
```

1. 產生 `我的歌_對嘴_MiniMaxH3_本機.json`，拖進 ComfyUI
2. `lip_no` 設 1、批次數量設對嘴段數，按 Run
3. 輸出存到**另一個資料夾** `output/<資料夾>_lipsync/`，不會蓋掉原本的段落
4. 剪輯時指定要換上的段落：`python assemble_mv.py --project projects/我的歌 --subs --lipsync 5,9`

<p align="center"><img src="docs/images/lipsync.gif" width="720" alt="第 05 段：原版和對嘴版"></p>
<p align="center"><sub>第 05 段：左邊原版、右邊對嘴版。同一個場景、同一個切點（4.42 秒），右邊跟著「你怕他回頭」開口唱</sub></p>

**有聲示範**（點開播放，聽得到原曲才看得出嘴型）：[第 05 段・原版 vs 對嘴版](docs/videos/lipsync_shot05_compare.mp4)

<p align="center"><img src="docs/images/lipsync_compare.jpg" width="720" alt="第 05 段逐格比較"></p>
<p align="center"><sub>上排原版、下排對嘴版：場景和切點都保留；「回頭」嘴唇嘟圓對得上；人聲時間誤差 0 毫秒</sub></p>

**第二個範例《讓我留下來》**（男聲、35mm 底片風、29 段，其中 7 段對嘴）：

<p align="center"><img src="docs/images/lipsync_letmestay.jpg" width="720" alt="《讓我留下來》第 04 段：原版和對嘴版"></p>
<p align="center"><sub>第 04 段「臉上藏不住的迷戀」：上排原版嘴巴閉著，下排對嘴版跟著歌聲開口；臉、髮型、背景都一樣</sub></p>

**有聲示範**：[第 04 段・原版 vs 對嘴版](docs/videos/lipsync_letmestay_shot04_compare.mp4)

**怎麼挑對嘴段落：先看縮圖表**

```
python contact_sheet.py projects/我的歌
```

每段抽 5 格畫面拼成 `縮圖表_1.jpg`、`縮圖表_2.jpg`…（每張 10 段），再加一份 `縮圖表.md` 列出每段的歌詞。一眼就能看出哪幾段有臉、有在唱：

<p align="center"><img src="docs/images/contact_sheet.jpg" width="720" alt="縮圖表：每段 5 格畫面"></p>
<p align="center"><sub>《讓我留下來》第 04～09 段。04（後半特寫）、05（後半正面）適合對嘴；07 主要是背影和遠景、09 後半是信紙特寫，不適合</sub></p>

- 要**有歌詞**，而且原片段裡**唱歌的人臉要清楚**（特寫、正面最好）。遠景、背影、只有手或物件的段落就算對嘴也看不出來
- 歌是男聲就挑男主角露臉的段落；不露臉的角色（只拍背影的設定）不要挑
- 一段裡只要有一個鏡頭是清楚的臉就值得做，其他鏡頭會照原本的錨點畫面延續
- 交給 Claude 也行：它會看縮圖表和歌詞，挑好段落、產生工作流程並排進佇列
- 想自己寫某段的對嘴提示詞：`--prompts 檔案.json`（`{"5": "…"}`），或在 `分鏡設定.json` 那段加 `"lipsync_prompt"`
- 原片段重抽過的話，重新執行 `build_lipsync_workflow.py`，錨點會換成最新版本的畫面

對嘴版用的是 H3 的 **ref2va** 模型和 4 步 Turbo LoRA，736×416 每段約 3.5 分鐘；整支 MV（29 段＋7 段對嘴）約 3 小時。

---

## 重點段落用高畫質重做（選用）

整支用 0.3 解析度跑完後，只挑重點段落（對嘴、副歌、橋段）用更高的設定重做，其他段落沿用。

1. 複製一份工作流程，把 Resolution 改成 **0.6**（1056×608）、Turbo 關掉（**20 步**），檔名節點的資料夾改成 `<資料夾>_hq`
2. `clip_no` 設要重做的段落，一段一段跑
3. 高畫質段落要對嘴：`python build_lipsync_workflow.py projects/我的歌 --shots 4,12 --clips <ComfyUI>/output/<資料夾>_hq`（輸出到 `<資料夾>_hq_lipsync/`）
4. 剪輯：

```
python assemble_mv.py --project projects/我的歌 --subs --labels --hq 4,10,12 --lipsync 4,12 --hq-note 4=20步,10=8步,12=20步
```

看片版裡，換過的段落左上角是**金底標籤**（「第 04 段 · 高畫質(20步) 對嘴 00001」），其他段落是黑底。成品版（不加 `--labels`）沒有標籤。

| 設定（RTX 3090、每段 10 秒） | 每段時間 |
|---|---|
| 0.3、Turbo 8 步（預設） | 約 5 分鐘 |
| 0.6、Turbo 8 步 | 約 13～14 分鐘 |
| RealESRGAN 放大到 1080p | x2plus 約 3 分鐘；x4 約 10.5 分鐘 |
| 0.6、20 步 | 約 31 分鐘 |
| 對嘴 0.6、4 步 | 約 8 分鐘 |

`--hq-clips` 可以指定任何資料夾、`--hq-label` 改標籤文字，所以也能拿來並排比較不同設定（例如下面的 H3 格式）。

---

## 放大到 1080p 與局部修正（選用）

### 0.6 生成 → RealESRGAN 放大

畫質最好、也最划算的組合是 **0.6、Turbo 8 步生成，再用 RealESRGAN 放大到 1920×1088**。時間大約是直接跑 20 步的一半（13＋3 分鐘，對比 31 分鐘），細節更銳利。

```
python upscale_clips.py --src let_me_stay_mv_hq --dst let_me_stay_mv_final
python upscale_clips.py --src let_me_stay_mv_hq_lipsync --dst let_me_stay_mv_final_lip   # 對嘴段落也要放大
python assemble_mv.py --project projects/我的歌 --subs --clips <ComfyUI>/output/let_me_stay_mv_final        --lipsync 4,5,12 --lipsync-clips <ComfyUI>/output/let_me_stay_mv_final_lip
```

- 需要 `models/upscale_models/` 裡有放大模型；一段一段送，已放大的段落會跳過
- **建議放 2 倍模型 `RealESRGAN_x2plus.pth`**（[官方下載](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth)，約 64 MB）：1056×608 → 1920×1088 只需要約 1.8 倍，4 倍模型會先放到 4224×2432 再縮回來，多算很多。`--model auto`（預設）有 2 倍模型就用 2 倍，沒有才用 `RealESRGAN_x4.pth`；`run_mv.py` 用 `--upscale-model` 指定
- 實測（RTX 3090，同一段片各跑一次）：

  | 片段 | x2plus | x4 | 快幾倍 |
  |---|---|---|---|
  | 實拍風 3 秒 | 53 秒 | 234～245 秒 | 約 4.5 倍 |
  | 2D 動畫 2 秒 | 44 秒 | 194 秒 | 約 4.4 倍 |
  | 換算每段 10 秒 | 約 3 分鐘 | 約 10.5～13 分鐘 | |

- 畫質（左 x2plus、右 x4，局部放大）：兩者很接近（SSIM 0.956）。**實拍風** x2 保留較多細節（頭髮、布料花紋），x4 稍微抹平；**2D 動畫** x4 色塊更平整乾淨，x2 會連源片的小雜點一起保留。動畫風想要最乾淨的賽璐璐感可以指定 `--model RealESRGAN_x4.pth`，差別不大，時間差很多

  ![實拍風 x2 vs x4](docs/images/upscale_x2_vs_x4_real.jpg)
  ![2D 動畫 x2 vs x4](docs/images/upscale_x2_vs_x4_anime.jpg)

- 整支時間（29 段、0.6＋8 步生成約 13 分鐘）：放大用 x4 全部約 11 小時，用 x2 約 7.5 小時

### 只修某一鏡：插入片段

整段重跑常常修好一個地方、又壞了另一個地方。只有某一鏡出錯（多一根手指、紅線綁錯手指、表情不對）時，比較穩的做法是：

1. 另外生成一支**只有那一鏡**的短片
   - 細節要放在特定位置（例如紅線綁在左手無名指）時，純文字提示詞幾乎做不到。先修好一張關鍵幀（圖片編輯模型修手、自己畫上紅線），**同一張圖當首幀和尾幀**丟給 H3，動作寫輕微就好（風吹、光影流動、鏡頭慢推）
   - 手部特寫提示詞加上「只有這一隻手、每隻手五根手指、手上沒有其他東西」，霓虹場景再加「手保持自然膚色、不發光」
2. 一樣放大到 1080p
3. 用 `overlay_inserts.py` 蓋回原段落的指定時間：

```
python overlay_inserts.py fixes.json
```

```json
{"base": "redline_mv_final", "out": "redline_mv_fix",
 "shots": {"14": [["vid", "redline_fix_14/shot_14_00001_.mp4", 0.0, 3.058]],
           "25": [["crop", [373, 0, 1094, 620], 0.0, 4.167],
                  ["vid", "redline_fix_25/shot_25_00001_.mp4", 4.167, 6.3]]}}
```

- `vid`：插入會動的影片（推薦）；`img`：圖片慢推近；`crop`：裁切放大，把畫面邊緣的錯誤裁掉
- 插入的起訖要**對準原片實際的換鏡點**。H3 換鏡常比提示詞寫的時間早或晚一點，多 0.1 秒就會閃到下一鏡。可以這樣找換鏡點：
  `ffmpeg -i shot_25_00001_.mp4 -vf "select='gt(scene,0.2)',showinfo" -f null - 2>&1 | grep pts_time`
- 盡量不要用 `img`：靜止圖片一插進去，觀眾馬上看得出「畫面停住了」，前後接起來也會像在跳
- 剪輯時加 `--version-notes 每段版本.md`（每行 `14=v8 修正`），看片版的標籤會寫出每段用的是哪一版

---

## 實驗中：MiniMax H3 官方提示詞格式

MiniMax 官方有一份 H3 提示詞寫法（[h3-prompt-writing skill](https://github.com/MiniMax-AI/MiniMax-H3/tree/main/skills/h3-prompt-writing)），用三段式結構，切點寫成 `[Shot 2] At 00:03.500, …`，歌詞寫成 `<d>[Chinese] …</d>`。工具包可以產生這種格式，但**還在比較測試，預設仍是原本的格式**。

```
# 一般段落：寫到另一個檔案，不動原本的 shots.json
python write_prompts.py projects/我的歌 --format h3 --shots-out projects/我的歌_H3/shots.json

# 對嘴段落：Ref2VA 六段式，錨點畫面＝<Picture N>、人聲＝<Audio 1>、歌詞寫進提示詞
python build_lipsync_workflow.py projects/我的歌 --shots 4,12 --format h3 --singer "the man"
```

產生的一般段落提示詞長這樣：

```
integrated_multimodal_description: [Shot 1] …風格、場景、角色… [Shot 2] At 00:03.404, the camera cuts to the next shot. …
  Nobody in the video speaks or sings; every visible face keeps its lips closed. No text, subtitles …
overall_soundscape: Only soft room tone and distant city ambience …
non_diegetic_music: N/A
```

《讓我留下來》挑 12 段做初步比較（同解析度、同 seed）：構圖大致相同，部分鏡頭更貼近分鏡；但也出現新問題（提示詞裡的「面具」被畫成口罩、一段畫面重影）。還需要更多測試才會改成預設。

---

## 風格與畫質測試紀錄

第三首測試歌《紅線斷了》（男聲 R&B ＋ 80 年代 synthwave、98 BPM、32 段）用來測 **2D 動畫風格**和**讓人物更立體鮮明**的方法。以下時間都是 RTX 3090、每段 10 秒。

### 2D 動畫風格（H3 格式＋每個鏡頭重申媒材）

<p align="center"><img src="docs/images/style_2d_anime.jpg" width="900" alt="2D 動畫風格測試：8 段畫面"></p>
<p align="center"><sub>90 年代賽璐璐動畫風、霓虹 synthwave 配色。測試的 9 段都維持 2D（圖中是其中 8 段），沒有跑成寫實或 3D；主角（黑髮、黑外套配暗紅帽T、小指上的紅線）9 段都認得出是同一人</sub></p>

做法：`分鏡設定.json` 的 `style` 寫明媒材並排除寫實，另外加 `medium`，`write_prompts.py --format h3` 會在每個 `[Shot N]` 開頭重申一次（MiniMax 官方對非寫實風格的建議）：

```jsonc
"style": "2D hand-drawn anime music video, 1990s Japanese cel animation look: clean ink line art, flat cel shading … not photorealistic, not 3D CG.",
"medium": "2D cel-shaded anime, hand-drawn line art",
"negative": "No text, captions, logos or watermarks; no photorealistic rendering, no live-action footage, no 3D CG look."
```

- **角色一致性比寫實版好很多**：動畫的臉比較簡化，模型比較容易維持同一個人
- 學到的事：
  - 角色要**逐鏡頭**標出場，不要整段一起列。整段列了，只在倒影出現的角色也會被畫進場景
  - 關鍵動作要寫成連續過程（繃緊 → 一根根斷開 → 彈開 → 碎成光點），只寫「斷了」會不明顯
  - 遠景人物要佔畫面至少 1/10，太小會被省略
  - 招牌會出現假文字；要避免就寫「沒有文字的霓虹燈管圖案」

### 讓人物更立體鮮明：五種做法比較

<p align="center"><img src="docs/images/quality_compare.jpg" width="900" alt="第 11 段五種做法比較"></p>

| 做法 | 立體感 | 清晰度 | 每段時間 |
|---|---|---|---|
| 原版（0.3、8 步） | 光線平 | 普通 | 5 分 |
| **加光影提示詞**（0.3） | ⭐ 最大差別：輪廓光、明暗分明，人物跳出背景 | 同原版 | 5 分 |
| 0.6 解析度 | 普通 | 線條、睫毛更細 | 14 分 |
| 原版＋RealESRGAN 放大 | 同原版 | 線條更銳利，畫面不變 | 5＋5 分 |
| **0.6＋光影＋RealESRGAN** | ⭐ 最好 | ⭐ 最好 | 15＋11 分 |

<p align="center"><img src="docs/images/quality_best.jpg" width="720" alt="0.6＋光影＋RealESRGAN"></p>
<p align="center"><sub>0.6＋光影提示詞＋RealESRGAN：頭髮兩側的青色、洋紅輪廓光，清楚的陰影邊緣，1080p 全螢幕也不糊</sub></p>

光影提示詞（加在 `style` 後面；原本的「soft gradient shadows」改成「crisp hard-edged shadows」）：

```
Strong cinematic lighting for depth: bright magenta and cyan rim light outlining hair and shoulders,
crisp cel-shaded shadows with hard clean edges on faces and clothing, high contrast between lit and
shadow sides, sharp focus on the characters' faces.
```

RealESRGAN 放大在 ComfyUI 用內建節點就能做：`LoadVideo → GetVideoComponents → UpscaleModelLoader(RealESRGAN_x4) → ImageUpscaleWithModel → ImageScale(1920×1088) → CreateVideo → SaveVideo`。

**建議組合**：

| 段落 | 設定 |
|---|---|
| 全部段落 | 光影提示詞＋0.3 |
| 臉部特寫、對嘴、副歌（6～8 段） | 0.6＋光影＋RealESRGAN |

整支約 6～7 小時。改變解析度或提示詞時，同一個 seed 的構圖也會改變。

### 時間估算（每段 10 秒）

0.3、0.6 是實測，其他依實測比例推估：megapixels 加倍，時間約變 3 倍；20 步約是 8 步的 2.2 倍。

| megapixels | 尺寸 | 8 步 | 20 步 |
|---|---|---|---|
| 0.3 | 736×416 | 5 分（實測） | 11 分 |
| 0.4 | 832×480 | 8 分 | 18 分 |
| 0.5 | 960×544 | 11 分 | 25 分 |
| 0.6 | 1056×608 | 14 分（實測） | 31 分（實測） |
| 0.8 | 1216×672 | 22 分 | 51 分 |
| 0.98 | 1344×768 | 30 分 | 72 分 |

0.8 以上，顯示卡記憶體可能不夠放 10 秒（243 格），會更慢或失敗，請先跑一段實測。

### 跑的時候電腦很卡／生成卡住

- **電腦很卡**：H3 跑起來會把 24 GB 顯示卡吃滿。在 ComfyUI 啟動參數加 `--reserve-vram 3`，保留 3 GB 給桌面和瀏覽器；實測生成速度沒有變慢。
  - **Comfy Desktop 新版**的啟動參數存在 `%APPDATA%\Comfy Desktop\installations.json` 的 `launchArgs`，不是 ComfyUI 設定裡的 `Comfy.Server.LaunchArgs`。
  - 要改的話，先完全關掉 Desktop 再改，改完確認啟動紀錄（`user/comfyui_8000.log` 的 `Args:`）裡有這個參數。
- **生成卡住**：遇過一次，取樣第一步就卡了 46 分鐘（使用率 100%、沒有報錯）。重開 ComfyUI 就恢復正常。
  - 排大量工作時，一段一段送，並加看門狗：第一步太久或步與步之間太久就自動中斷。`run_mv.py`、`upscale_clips.py` 已經內建（`comfy_client.py`，預設值見上方「看門狗怎麼判斷卡住」）。

---

## 各步驟細節

### Suno 資料的精簡格式

```jsonc
// suno_analysis.json：只存強拍，其餘拍子會自動補上
{"bpm": 108.2, "duration_s": 238.4, "key": "F minor", "time_signature": 4,
 "downbeats": [2.364, 6.779, 11.197, ...]}

// suno_alignment.json：每個字 [文字, 開始秒, 結束秒]，"\n" 代表換句
{"words": [["你", 18.254, 18.569], ["又", 18.569, 18.649], ["\n潮", 22.632, 22.712], ...]}
```

也接受 Suno API 的原始格式（`/audio/{id}`、`/audio/{id}/analysis`、`/audio/{id}/lyrics-alignment`）。

### prepare_song.py

- 每段 4～10 秒（理想 8.8 秒），切點在拍子上，優先強拍
- 歌詞唱完後的器樂尾奏另成一段；字幕前後句不重疊（字幕高度不會跳）
- 想少幾段：`--target 9.5`；多幾段：`--target 7.5`

### write_prompts.py

每段的鏡頭時間依那段實際長度、對齊拍子分配，產生的提示詞結構：

```
[共用風格]
Characters: [這段出場的角色和外型]
Scene overview: …
Storyboard (2 shots, hard cuts landing on the beat):
[0.0s-3.4s] Shot 1: …
[3.4s-10.0s] Shot 2: …
Camera: … / Audio: … / No text, subtitles, logos or watermarks …
```

- `--format h3`：改用 MiniMax 官方三段式（實驗中，見上方說明）
- `--shots-out 檔案.json`：寫到別的檔案，不覆寫 `shots.json`
- `分鏡設定.json` 加 `"medium"`（例如 `2D cel-shaded anime`）：`--format h3` 時每個 `[Shot N]` 開頭都會重申，動畫風格比較不會跑成寫實

### build_workflow.py

以 `templates/MiniMaxH3_本機_範本.json` 為範本，依段數重建提示詞節點。CreateList 一個最多 10 個輸入，所以每 9 段一組再合併（最多 90 段）。改範本（解析度、步數…），之後產生的都會跟著改。

- **解析度**：預設 megapixels 0.3（736×416）；要更清楚改 0.6（1056×608）或 0.98（1344×768），會慢很多
- **Turbo**：預設 8 步；關掉 = 20 步，畫質好一些，約慢 2.2 倍（0.6：14 分 → 31 分）

### build_lipsync_workflow.py

- `--shots` 對嘴段落（一次最多 10 段）；那幾段要先有原本的片段
- 自動偵測原片段的硬切點（最多 2 個），抽出錨點畫面放進 `ComfyUI/input/`；解析度跟原片段一樣
- `--face` 選用：再加一張臉部參考圖，讓長相更穩定
- `lip_no` 會自動帶出那段的人聲起點、錨點畫面和影格、段落編號、提示詞、檔名
- 自訂對嘴提示詞：`--prompts 檔案.json`，或在 `分鏡設定.json` 那段加 `"lipsync_prompt": "..."`
- 輸出到 `output/<資料夾>_lipsync/`，和一般段落分開
- `--clips <資料夾>`：改用別的資料夾的片段當原片（例如高畫質版 `<資料夾>_hq`），輸出到 `<那個資料夾>_lipsync/`
- `--format h3`、`--singer "the man"`：官方 Ref2VA 六段式對嘴提示詞（實驗中）；`--singer` 指定唱歌的角色，其他人會加上「嘴巴閉著」

### contact_sheet.py

- 每段在 6%、30%、54%、78%、96% 的位置各抽一格，左上角標段號
- `--lipsync`：改看對嘴版（`_lipsync` 資料夾），可以跟原版的縮圖表對照
- `--per-sheet 10`：每張幾段；`--width 240`：每格寬度

### assemble_mv.py

- 依 `shots.json` 把每段剪到精確影格數、接起來、換上原曲
- 同一段有多個版本時，自動用編號最大（最新）的
- `--lipsync 9,22`：這幾段換成 `_lipsync` 資料夾裡的對嘴版（`--lipsync all` = 有對嘴版的全部換）；左上角標籤會標「對嘴」
- `--hq 4,12`：這幾段換成 `<資料夾>_hq`（或 `--hq-clips` 指定的資料夾）的版本，標籤改成金底；`--hq-label` 改標籤文字、`--hq-note 4=20步` 加附註。和 `--lipsync` 一起用時，會用 `<高畫質資料夾>_lipsync` 的對嘴版
- 1920×1080、24fps、H.264 + AAC 320k，開頭淡入、結尾淡出
- `--clips` 指定片段資料夾（例如放大後的 `_final`）、`--lipsync-clips` 指定對嘴片段資料夾
- `--version-notes 檔案`：看片版標籤顯示每段的版本說明；含 `--gold-match` 字樣（預設「0.6,高畫質」）的段落用金底
- ComfyUI output 位置：環境變數 `COMFYUI_OUTPUT` → Comfy Desktop 設定的輸出資料夾 → `~/Documents/ComfyUI/output`，也可用 `--comfy-output` 指定（輸出資料夾搬到別的磁碟也不用改）
- 其他選項：`--fontsize 34`、`--marginv 10`（字幕大小和高度）、`--size native`

---

## 檔案

| 檔案 | 用途 |
|---|---|
| `prepare_song.py` | Suno 資料 → 切點、字幕、分鏡草稿 |
| `write_prompts.py` | 分鏡設定 → 英文提示詞 |
| `build_workflow.py` | shots.json → ComfyUI 工作流程 |
| `build_lipsync_workflow.py` | 指定段落 → 對嘴版 ComfyUI 工作流程 |
| `assemble_mv.py` | 生成的片段 + 原曲 → 完整 MV |
| `contact_sheet.py` | 每段抽畫面拼成縮圖表，挑對嘴段落或檢查整支片用 |
| `upscale_clips.py` | 用 ComfyUI 的 RealESRGAN 把片段放大到 1920×1088 |
| `overlay_inserts.py` | 把修好的插入片段蓋回原段落的指定時間 |
| `comfy_paths.py` | 自動找 ComfyUI 的 input／output 資料夾 |
| `comfy_client.py` | 送工作給 ComfyUI＋看門狗＋放大工作流程（共用） |
| `run_mv.py` | 一行跑完：草稿 → 正式 → 對嘴 → 放大 → 修正 → 剪輯 |
| `make_keyframe.py` | 用 Qwen-Image-Edit 從角色參考圖做首幀／尾幀 |
| `make_cast.py` | 定裝照：Z-Image 從文字畫多角度參考照、Qwen-Image-Edit 換年紀 |
| `check_cuts.py` | 檢查每段的切點：跳鏡、片尾閃格 |
| `home_video.py` | 家庭錄影帶風格剪輯：日期戳記、片段生活音效、歌詞、個別調色 |
| `templates/MiniMaxH3_api.json` | API 格式的 H3 工作流程（run_mv.py 直接送出用） |
| `examples/mv.json` | run_mv.py 設定檔範例 |
| `examples/home_video.json` | home_video.py 設定檔範例 |
| `examples/角色.json` | make_cast.py 設定檔範例（《睡在我手臂上》的一家人） |
| `workflows/放大1080p.json` | ComfyUI 工作流程：影片放大到 1080p |
| `workflows/關鍵幀圖生影.json` | ComfyUI 工作流程：關鍵幀當首尾幀生成一鏡 |
| `workflows/定裝照_ZImage.json`、`定裝照_換年紀.json` | ComfyUI 工作流程：本機做定裝照、換年紀 |
| `workflows/Dreamina_定裝照.json`、`Dreamina_分鏡到影片.json` | ComfyUI 工作流程：用 Dreamina 做定裝照、分鏡首幀和影片 |
| `custom_nodes/comfyui-dreamina-cli/` | ComfyUI 自訂節點：透過 dreamina-canvas CLI 用自己的 Dreamina 帳號生成 |
| `build_tool_workflows.py` | 重新產生上面的工作流程 |
| `templates/MiniMaxH3_本機_範本.json` | ComfyUI 工作流程範本（全部內建節點） |
| `templates/object_info_lipsync.json` | 對嘴工作流程用到的節點定義快照（連不到 ComfyUI 時使用） |
| `templates/object_info_dreamina.json` | Dreamina 節點的定義快照（產生工作流程用） |
| `examples/汪洋/` | 完整範例：分鏡表、提示詞、字幕、工作流程 |
| `docs/` | 本頁的圖片和示範短片 |

---

## 授權提醒

MiniMax H3 使用 MiniMax H3 Community License，美國、歐盟、英國、韓國不在授權範圍內；
商用前請先看 <https://huggingface.co/MiniMaxAI/MiniMax-H3> 的條款。
範例歌曲《汪洋》《讓我留下來》的音樂只以 10 秒內的示範片段收錄於 `docs/videos/`。
