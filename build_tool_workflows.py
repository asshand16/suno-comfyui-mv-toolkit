#!/usr/bin/env python3
"""產生兩個可以直接拖進 ComfyUI 使用的工作流程（全部內建節點）：

  workflows/放大1080p.json          選一支影片 → RealESRGAN 放大 → 1920×1088
  workflows/關鍵幀圖生影.json        一張（或兩張）關鍵幀當首尾幀 ＋ 提示詞 → MiniMax H3 生成一鏡
  workflows/定裝照_ZImage.json       文字 → 多角度定裝照（本機 Z-Image Turbo）
  workflows/定裝照_換年紀.json        定稿定裝照 → 同一個孩子大幾歲（本機 Qwen-Image-Edit）
  workflows/Dreamina_定裝照.json      文字 → 定裝照、定稿 → 換年紀（Dreamina Seedream，用自己的點數）
  workflows/Dreamina_分鏡到影片.json   定裝照 → 分鏡首幀（Seedream）→ 影片（Seedance）
  （Dreamina 兩個要先裝 custom_nodes/comfyui-dreamina-cli）

用法：python build_tool_workflows.py      （ComfyUI 開著時會讀即時節點定義，否則用 templates 裡的快照）
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_lipsync_workflow import Graph, load_object_info

MODELS = {  # 首尾幀生成用 fl2va 模型（對嘴用的是 ref2va，不一樣）
    "unet": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    "lora8": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
    "clip": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "vae": "minimax_h3_video_vae_int8_convrot.safetensors",
    "avae": "minimax_h3_audio_vae_fp32.safetensors",
}

OUTDIR = os.path.join(HERE, "workflows")

UPSCALE_NOTE = """## 放大到 1080p（RealESRGAN）

**用途**：把 H3 生成的 0.6（1056×608）影片放大成 1920×1088，細節更銳利。

**步驟**
1. 左邊 **Load Video** 按 upload 選一支影片（或把影片放進 ComfyUI 的 input 資料夾後從清單選）
2. 按 **Run**
3. 成品在 `output/upscaled/clip_00001_.mp4`（要改資料夾就改 Save Video 的檔名）

**需要**：`models/upscale_models/RealESRGAN_x4.pth`。有 `RealESRGAN_x2plus.pth` 的話，在 **RealESRGAN** 節點換成它，快很多（只需要放大約 1.8 倍）

**邏輯**：拆成一張張畫面 → 每張用 RealESRGAN 放大 4 倍 → 用 lanczos 縮回 1920×1088（置中裁切）→ 接回原本的聲音、24 fps 存成影片。
RTX 3090 上一段 10 秒約 10 分鐘。整批放大請用 `upscale_clips.py` 或 `run_mv.py`。"""

I2V_NOTE = """## 關鍵幀圖生影（修某一鏡用）

**用途**：某一鏡出錯（多一根手指、紅線綁錯手指、表情不對）時，先把一張畫面修好，再讓 H3 從這張畫面生成會動的那一鏡。

**步驟**
1. **首幀**、**尾幀** 都上傳同一張修好的關鍵幀（要從 A 動到 B 才放兩張不同的）
2. 在 **提示詞** 寫這一鏡：
   - 風格
   - 鏡頭裡有什麼
   - 只寫輕微的動作（風吹、光影流動、鏡頭慢推）
   - 限制條件（「只有這一隻手」「每隻手五根手指」「手上沒有其他東西」）
3. 按 **Run**，成品在 `output/keyframe_i2v/shot_00001_.mp4`
4. 用 **放大1080p** 工作流程放大，再用 `overlay_inserts.py` 蓋回原段落的那幾秒

**設定**
- **解析度**：預設 0.6（1056×608），草稿可改 0.3
- **影格數**：243 = 10 秒，必須是 17 的倍數加 5，例如 124 約 5 秒、362 約 15 秒
- **Turbo LoRA 8 步**：0.6 約 13 分鐘；不滿意就改 **seed** 重抽

**為什麼不用純文字**：H3 很難把細節放在指定位置（例如「左手無名指」），首尾幀直接把答案畫給它看，比寫提示詞穩得多。"""


def upscale_graph(info):
    g = Graph(info)
    g.add("note", "MarkdownNote", [-760, 0], [700, 640], "說明", text=UPSCALE_NOTE)
    g.add("load", "LoadVideo", [0, 0], [380, 560], "Load Video", file="")
    g.add("parts", "GetVideoComponents", [420, 0], [300, 90], "拆成畫面")
    g.add("model", "UpscaleModelLoader", [420, 160], [300, 60], "RealESRGAN", model_name="RealESRGAN_x4.pth")
    g.add("up", "ImageUpscaleWithModel", [760, 0], [300, 50], "放大 4 倍")
    g.add("scale", "ImageScale", [760, 120], [300, 150], "縮成 1920×1088", upscale_method="lanczos", width=1920, height=1088, crop="center")
    g.add("vid", "CreateVideo", [1100, 0], [300, 110], "接回影片", fps=24)
    g.add("save", "SaveVideo", [1100, 160], [600, 460], "Save Video", filename_prefix="upscaled/clip")
    g.link("load", 0, "parts", "video")
    g.link("parts", 0, "up", "image"); g.link("model", 0, "up", "upscale_model")
    g.link("up", 0, "scale", "image")
    g.link("scale", 0, "vid", "images"); g.link("parts", 1, "vid", "audio")
    g.link("vid", 0, "save", "video")
    return g


def i2v_graph(info):
    g = Graph(info)
    g.add("note", "MarkdownNote", [-860, 0], [800, 900], "說明", text=I2V_NOTE)
    # 模型
    g.add("unet", "UNETLoader", [0, 0], [420, 82], "H3 模型", unet_name=MODELS["unet"], weight_dtype="default")
    g.add("lora", "LoraLoaderModelOnly", [0, 120], [420, 82], "Turbo LoRA（8 步）", lora_name=MODELS["lora8"], strength_model=1.0)
    g.add("clip", "CLIPLoader", [0, 240], [420, 106], "文字編碼", clip_name=MODELS["clip"], type="minimax", device="default")
    g.add("vae", "VAELoader", [0, 380], [420, 58], "影像 VAE", vae_name=MODELS["vae"])
    g.add("avae", "VAELoader", [0, 470], [420, 58], "聲音 VAE", vae_name=MODELS["avae"])
    # 輸入
    g.add("first", "LoadImage", [480, 0], [340, 380], "首幀（修好的關鍵幀）", image="")
    g.add("last", "LoadImage", [480, 420], [340, 380], "尾幀（通常同一張）", image="")
    g.add("prompt", "PrimitiveStringMultiline", [860, 0], [560, 420], "提示詞",
          value="integrated_multimodal_description: 2D hand-drawn anime ... One single continuous shot, no cuts: "
                "close-up of ... the camera slowly pushes in. Only this one hand is in the frame for the whole clip; "
                "it has exactly five fingers ...\n\noverall_soundscape: Quiet night city ambience.\n\nnon_diegetic_music: N/A")
    g.add("res", "ResolutionSelector", [860, 460], [360, 130], "解析度（0.6 = 1056×608）",
          aspect_ratio="16:9 (Widescreen)", megapixels=0.6, multiple=32)
    # 生成
    g.add("h3", "MiniMaxH3ImageToVideo", [1460, 0], [400, 230], "MiniMax H3 首尾幀生成", length=243)
    g.add("noise", "RandomNoise", [1460, 280], [320, 82], "seed", noise_seed=20261130, _control="fixed")
    g.add("sampler", "KSamplerSelect", [1460, 400], [320, 58], sampler_name="res_multistep")
    g.add("sched", "BasicScheduler", [1460, 500], [320, 106], "步數 8", scheduler="simple", steps=8, denoise=1.0)
    g.add("guider", "BasicGuider", [1900, 0], [240, 50])
    g.add("adv", "SamplerCustomAdvanced", [1900, 100], [300, 110])
    g.add("dec", "VAEDecode", [2240, 0], [220, 50])
    g.add("adec", "VAEDecodeAudio", [2240, 100], [220, 50])
    g.add("vid", "CreateVideo", [2240, 200], [280, 110], "接成影片", fps=24)
    g.add("save", "SaveVideo", [2560, 0], [700, 520], "Save Video", filename_prefix="keyframe_i2v/shot")
    L = g.link
    L("unet", 0, "lora", "model")
    L("prompt", 0, "h3", "prompt"); L("clip", 0, "h3", "clip"); L("vae", 0, "h3", "vae")
    L("res", 0, "h3", "width"); L("res", 1, "h3", "height")
    L("first", 0, "h3", "first_frame"); L("last", 0, "h3", "last_frame")
    L("lora", 0, "sched", "model"); L("lora", 0, "guider", "model"); L("h3", 0, "guider", "conditioning")
    L("noise", 0, "adv", "noise"); L("guider", 0, "adv", "guider"); L("sampler", 0, "adv", "sampler")
    L("sched", 0, "adv", "sigmas"); L("h3", 1, "adv", "latent_image")
    L("adv", 0, "dec", "samples"); L("vae", 0, "dec", "vae")
    L("adv", 0, "adec", "samples"); L("avae", 0, "adec", "vae")
    L("dec", 0, "vid", "images"); L("adec", 0, "vid", "audio")
    L("vid", 0, "save", "video")
    return g


CAST_SHEET = ("Character reference sheet photo: the same person shown three times side by side on one plain light grey "
              "studio backdrop, left a front view, middle a three-quarter view, right a side profile, head and shoulders, "
              "soft even window daylight, natural realistic skin texture, Japanese film photography color, pale and soft, "
              "no text. The person: a Taiwanese father aged 32, short slightly messy black hair, thick straight eyebrows, "
              "single eyelids, a small mole under his left eye, light stubble, wearing a plain heather grey crew-neck t-shirt.")
AGE_CHANGE = ("Show him three years older, at age six: clearly older and slimmer, a longer oval face with much less baby fat, "
              "slightly longer hair. Keep exactly the same boy from the reference photo: same face shape, same eyes, same "
              "eyebrows, same nose, same mouth, same hair. Same layout as the reference: same backdrop, same views side by "
              "side, soft even window daylight, Japanese film photography color, realistic photo, no text.")

CAST_NOTE = """## 定裝照（本機 Z-Image Turbo）

每個角色先做一張多角度定裝照，之後做首幀（make_keyframe.py／定裝照_換年紀）都拿它當參考，每一鏡的人才會長一樣。

**步驟**
1. 改右邊的提示詞：保留前面的版面描述（正面、四分之三側面、側面三格），只換 `The person:` 後面的外型
   - 寫具體的辨識特徵：髮型、眉毛、單雙眼皮、痣、鬍渣、衣服
   - 小孩改成兩格：`the same child shown twice side by side ... left a front view, right a three-quarter view`
2. Run 幾次（seed 設 randomize），挑一張最像你想要的
3. 存成 `定裝/定稿/角色.png`

**需要**：`z_image_turbo_bf16.safetensors`、`qwen_3_4b.safetensors`、`ae.safetensors`。RTX 3090 一張約 10 秒。
整批畫請用 `make_cast.py 角色.json`。"""

AGE_NOTE = """## 換年紀（本機 Qwen-Image-Edit-2509）

只用文字分別畫 3 歲和 6 歲，常常變成兩個不同的小孩。從已經定稿的定裝照改，五官才接得上。

**步驟**
1. 左邊 **Load Image** 選定稿的定裝照（例如 3 歲）
2. 提示詞前半寫要改哪裡（幾歲、臉型、頭髮、衣服），後半保留「Keep exactly the same boy ...」那段
3. Run，seed 換幾個挑一張，存成 `定裝/定稿/boy6.png`

**需要**：同 make_keyframe.py（Qwen-Image-Edit-2509 fp8＋Lightning 4 步 LoRA）。一張約 1 分鐘。"""

DREAMINA_CAST_NOTE = """## Dreamina 定裝照（Seedream，用自己的 Dreamina 點數）

跟本機的兩個定裝照工作流程一樣，只是在 Dreamina 上畫：上面一組從文字畫，下面一組從定稿換年紀。

**第一次用**
1. 安裝官方 `dreamina-canvas` CLI，執行 `dreamina-canvas auth login` 登入
2. 把工具包的 `custom_nodes/comfyui-dreamina-cli` 整個資料夾複製到 ComfyUI 的 `custom_nodes/`，重開 ComfyUI

**安全設計**
- `run_mode` 預設 **只報價**：會在畫布建好節點、顯示要花幾點，**不扣點**。確認後改成 **generate 生成**
- `credit_ceiling`：報價超過就停止，不扣點
- 同樣的輸入再按一次 Run，會直接用已經下載的圖，不會重複扣點

**用法**：`count` 一次出幾張候選（seedream_5.5 2K 每張約 6 點）。提示詞用 `[圖1]` 指定參考圖。
成品存在 `output/dreamina/`，也會出現在 Dreamina 網頁的「ComfyUI 生成」畫布。"""

DREAMINA_SHOT_NOTE = """## Dreamina 分鏡到影片（Seedream 首幀 → Seedance 影片）

《睡在我手臂上》每一鏡的做法：
1. **分鏡首幀**：定裝照接 `ref_1`、`ref_2`⋯⋯，提示詞寫場景，用 `[圖1]` `[圖2]` 指定誰是誰。`count` 出 2 張候選
2. **挑一張**：看上面的預覽，把 **挑候選** 的 `batch_index` 改成要用的那張（0 是第一張）
3. **影片**：Seedance 首幀圖生影。`last_frame` 可以接同一張圖，動作會很小、手比較不會崩
4. 兩個 Dreamina 節點都先用 **只報價** 跑一次看點數，再改 **generate 生成**

**點數參考**（2026-12）：seedream_5.5 2K 每張約 6 點；seedance_2.0_fast 每秒 6 點（4 秒＝24 點）；
seedance_2.5 每秒 20 點，畫質和動作比較好。

**提示詞技巧**：寫具體的小動作（呼吸起伏、蹭一下手臂）人物才不會像靜止畫面；
背景會動就寫 `locked-off static camera`；不要多出人寫 `No other hands, arms or people ever appear`。
影片存在 `output/dreamina/`，再用 `home_video.py` 剪成家庭錄影帶風格。"""


def zimage_cast_graph(info):
    g = Graph(info)
    g.add("note", "MarkdownNote", [-760, 0], [700, 640], "說明", text=CAST_NOTE)
    g.add("unet", "UNETLoader", [0, 0], [400, 82], "Z-Image Turbo", unet_name="z_image_turbo_bf16.safetensors", weight_dtype="default")
    g.add("clip", "CLIPLoader", [0, 120], [400, 106], "文字編碼", clip_name="qwen_3_4b.safetensors", type="lumina2", device="default")
    g.add("vae", "VAELoader", [0, 260], [400, 58], vae_name="ae.safetensors")
    g.add("shift", "ModelSamplingAuraFlow", [0, 360], [400, 58], shift=3.0)
    g.add("pos", "CLIPTextEncode", [440, 0], [520, 300], "定裝照提示詞", text=CAST_SHEET)
    g.add("neg", "ConditioningZeroOut", [440, 340], [300, 30])
    g.add("lat", "EmptySD3LatentImage", [440, 420], [300, 106], "4:3", width=1152, height=864, batch_size=1)
    g.add("ks", "KSampler", [1000, 0], [320, 262], "8 步", seed=20181208, _control="randomize", steps=8, cfg=1.0,
          sampler_name="res_multistep", scheduler="simple", denoise=1.0)
    g.add("dec", "VAEDecode", [1360, 0], [220, 50])
    g.add("save", "SaveImage", [1360, 100], [600, 500], filename_prefix="cast/角色")
    L = g.link
    L("unet", 0, "shift", "model"); L("clip", 0, "pos", "clip"); L("pos", 0, "neg", "conditioning")
    L("shift", 0, "ks", "model"); L("pos", 0, "ks", "positive"); L("neg", 0, "ks", "negative"); L("lat", 0, "ks", "latent_image")
    L("ks", 0, "dec", "samples"); L("vae", 0, "dec", "vae"); L("dec", 0, "save", "images")
    return g


def qwen_age_graph(info):
    g = Graph(info)
    g.add("note", "MarkdownNote", [-760, 0], [700, 520], "說明", text=AGE_NOTE)
    g.add("unet", "UNETLoader", [0, 0], [420, 82], "Qwen-Image-Edit", unet_name="qwen_image_edit_2509_fp8_e4m3fn.safetensors", weight_dtype="default")
    g.add("lora", "LoraLoaderModelOnly", [0, 120], [420, 82], "Lightning 4 步",
          lora_name="Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors", strength_model=1.0)
    g.add("shift", "ModelSamplingAuraFlow", [0, 240], [420, 58], shift=3.0)
    g.add("clip", "CLIPLoader", [0, 340], [420, 106], clip_name="qwen_2.5_vl_7b_fp8_scaled.safetensors", type="qwen_image", device="default")
    g.add("vae", "VAELoader", [0, 480], [420, 58], vae_name="qwen_image_vae.safetensors")
    g.add("ref", "LoadImage", [460, 0], [340, 380], "定稿的定裝照", image="")
    g.add("scale", "ImageScaleToTotalPixels", [460, 420], [340, 106], upscale_method="lanczos", megapixels=1.0, resolution_steps=8)
    g.add("pos", "TextEncodeQwenImageEditPlus", [840, 0], [520, 320], "要改哪裡＋保持同一個人", prompt=AGE_CHANGE)
    g.add("neg", "TextEncodeQwenImageEditPlus", [840, 360], [520, 160], "負面（空白）", prompt="")
    g.add("lat", "EmptySD3LatentImage", [840, 560], [300, 106], "4:3", width=1152, height=864, batch_size=1)
    g.add("ks", "KSampler", [1400, 0], [320, 262], "4 步", seed=20181209, _control="randomize", steps=4, cfg=1.0,
          sampler_name="euler", scheduler="simple", denoise=1.0)
    g.add("dec", "VAEDecode", [1760, 0], [220, 50])
    g.add("save", "SaveImage", [1760, 100], [600, 500], filename_prefix="cast/換年紀")
    L = g.link
    L("unet", 0, "lora", "model"); L("lora", 0, "shift", "model"); L("ref", 0, "scale", "image")
    for k in ("pos", "neg"):
        L("clip", 0, k, "clip"); L("vae", 0, k, "vae"); L("scale", 0, k, "image1")
    L("shift", 0, "ks", "model"); L("pos", 0, "ks", "positive"); L("neg", 0, "ks", "negative"); L("lat", 0, "ks", "latent_image")
    L("ks", 0, "dec", "samples"); L("vae", 0, "dec", "vae"); L("dec", 0, "save", "images")
    return g


def dreamina_cast_graph(info):
    g = Graph(info)
    g.add("note", "MarkdownNote", [-760, 0], [700, 760], "說明", text=DREAMINA_CAST_NOTE)
    g.add("sheet", "DreaminaImageGenerate", [0, 0], [460, 520], "從文字畫定裝照（t2i）", prompt=CAST_SHEET,
          model="seedream_5.5", ratio="4:3", resolution="2K", count=2, credit_ceiling=30,
          run_mode="quote_only 只報價", project_id="", timeout_minutes=10); g.nodes["sheet"]["widgets"]["title"] = "定裝 dad"
    g.add("prev1", "PreviewImage", [500, 0], [600, 460], "候選")
    g.add("ref", "LoadImage", [0, 600], [340, 380], "定稿的定裝照（例如 3 歲）", image="")
    g.add("age", "DreaminaImageGenerate", [380, 600], [460, 520], "換年紀（i2i）",
          prompt=AGE_CHANGE.replace("from the reference photo", "in [圖1]"),
          model="seedream_5.5", ratio="4:3", resolution="2K", count=2, credit_ceiling=30,
          run_mode="quote_only 只報價", project_id="", timeout_minutes=10); g.nodes["age"]["widgets"]["title"] = "定裝 boy6"
    g.add("prev2", "PreviewImage", [880, 600], [600, 460], "候選")
    L = g.link
    L("sheet", 0, "prev1", "images"); L("ref", 0, "age", "ref_1"); L("age", 0, "prev2", "images")
    return g


def dreamina_shot_graph(info):
    g = Graph(info)
    g.add("note", "MarkdownNote", [-760, 0], [700, 820], "說明", text=DREAMINA_SHOT_NOTE)
    g.add("dad", "LoadImage", [0, 0], [320, 340], "定裝照 1（爸爸）", image="")
    g.add("kid", "LoadImage", [0, 380], [320, 340], "定裝照 2（孩子）", image="")
    g.add("frame", "DreaminaImageGenerate", [360, 0], [460, 560], "分鏡首幀（Seedream）",
          prompt=("Candid home video still, Japanese film photography color, pale and soft. Medium close-up from beside the bed: "
                  "the father from [圖1] lies on his side, and the two-year-old boy from [圖2], wearing a blue-and-white striped shirt, "
                  "sleeps with his cheek resting on the father's outstretched arm. Soft morning window light. Only the two of them."),
          model="seedream_5.5", ratio="4:3", resolution="2K", count=2, credit_ceiling=30,
          run_mode="quote_only 只報價", project_id="", timeout_minutes=10); g.nodes["frame"]["widgets"]["title"] = "S22 首幀"
    g.add("prev", "PreviewImage", [860, 0], [600, 460], "候選（看完再挑）")
    g.add("pick", "ImageFromBatch", [860, 500], [300, 82], "挑候選（0 = 第一張）", batch_index=0, length=1)
    g.add("video", "DreaminaVideoGenerate", [1200, 500], [460, 520], "影片（Seedance 首幀圖生影）",
          prompt=("The boy sleeps on the father's arm, breathing slowly; partway through he stirs a little in his sleep: he nuzzles "
                  "his cheek against the father's arm, his small hand twitches, then settles back into deep sleep. No other hands, "
                  "arms or people ever appear. Static camera. Natural ambient sound only: slow soft breathing. No music."),
          model="seedance_2.0_fast", ratio="4:3", resolution="720p", duration=4, credit_ceiling=30,
          run_mode="quote_only 只報價", project_id="", timeout_minutes=20); g.nodes["video"]["widgets"]["title"] = "S22 影片"
    g.add("vid", "CreateVideo", [1700, 500], [280, 110], "接成影片", fps=24)
    g.add("save", "SaveVideo", [2020, 500], [600, 500], filename_prefix="dreamina_mv/shot")
    L = g.link
    L("dad", 0, "frame", "ref_1"); L("kid", 0, "frame", "ref_2"); L("frame", 0, "prev", "images")
    L("frame", 0, "pick", "image"); L("pick", 0, "video", "first_frame")
    L("video", 0, "vid", "images"); L("video", 1, "vid", "audio"); L("vid", 0, "save", "video")
    return g


def main():
    info = load_object_info()
    snap = os.path.join(HERE, "templates", "object_info_dreamina.json")
    for k, v in json.load(open(snap, encoding="utf-8")).items():
        info.setdefault(k, v)   # ComfyUI 還沒重開、沒載入新節點時，用快照
    os.makedirs(OUTDIR, exist_ok=True)
    for name, build in (("放大1080p", upscale_graph), ("關鍵幀圖生影", i2v_graph),
                        ("定裝照_ZImage", zimage_cast_graph), ("定裝照_換年紀", qwen_age_graph),
                        ("Dreamina_定裝照", dreamina_cast_graph), ("Dreamina_分鏡到影片", dreamina_shot_graph)):
        g = build(info)
        path = os.path.join(OUTDIR, name + ".json")
        json.dump(g.ui(), open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("寫入", path)


if __name__ == "__main__":
    main()
