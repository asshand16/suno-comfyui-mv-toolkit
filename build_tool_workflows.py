#!/usr/bin/env python3
"""產生兩個可以直接拖進 ComfyUI 使用的工作流程（全部內建節點）：

  workflows/放大1080p.json          選一支影片 → RealESRGAN 放大 → 1920×1088
  workflows/關鍵幀圖生影.json        一張（或兩張）關鍵幀當首尾幀 ＋ 提示詞 → MiniMax H3 生成一鏡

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


def main():
    info = load_object_info()
    os.makedirs(OUTDIR, exist_ok=True)
    for name, build in (("放大1080p", upscale_graph), ("關鍵幀圖生影", i2v_graph)):
        g = build(info)
        path = os.path.join(OUTDIR, name + ".json")
        json.dump(g.ui(), open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("寫入", path)


if __name__ == "__main__":
    main()
