#!/usr/bin/env python3
"""定裝照：每個角色一張多角度參考照，之後做首幀（make_keyframe.py）時當參考圖，讓每一鏡的人長得一樣。

兩種做法（都在本機 ComfyUI 跑）：
  1. 從文字畫：Z-Image Turbo，一張畫出同一個人的正面／四分之三側面／側面。每個角色畫幾個 seed 挑一張。
  2. 換年紀：拿已經定稿的定裝照，用 Qwen-Image-Edit 畫出同一個孩子大一歲、大三歲的樣子。
     只用文字分別畫 3 歲和 6 歲，常常會變成兩個不同的小孩；從定稿改，五官才接得上。

用法：
  python make_cast.py 角色.json                       # 畫 角色.json 裡所有角色
  python make_cast.py 角色.json dad boy3              # 只畫這幾個
  python make_cast.py 角色.json --age boy6            # 換年紀：照 角色.json 的 ages.boy6 從定稿改
  python make_cast.py 角色.json --sheet               # 只重做總覽圖（定裝總覽.jpg）

角色.json 範例見 examples/角色.json：
  characters  每個角色的外型描述，kind 是 adult（正面、四分之三、側面三格）或 child（正面、四分之三兩格）
  ages        換年紀：from（定稿圖，相對於 角色.json）、change（改哪裡）
  count       每個角色畫幾個 seed（預設 3）

輸出：ComfyUI output 的 cast/ 資料夾，另外複製一份到 角色.json 旁邊的 定裝/，並拼一張 定裝總覽.jpg。
挑好的那張自己存成 定裝/定稿/角色鍵.png，之後的分鏡都用它。

需要的模型：
  Z-Image：diffusion_models/z_image_turbo_bf16.safetensors、text_encoders/qwen_3_4b.safetensors、vae/ae.safetensors
  換年紀：同 make_keyframe.py（Qwen-Image-Edit-2509＋Lightning 4 步）
"""
import argparse, glob, json, os, shutil, subprocess, sys, time, urllib.error, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comfy_paths import comfy_output

HERE = os.path.dirname(os.path.abspath(__file__))
SHEET = {
    "adult": ("Character reference sheet photo: the same person shown three times side by side on one plain light grey "
              "studio backdrop, left a front view, middle a three-quarter view, right a side profile, head and shoulders, "
              "soft even window daylight, natural realistic skin texture, {style}, no text. The person: {look}"),
    "child": ("Character reference photo: the same child shown twice side by side on a plain light grey backdrop, "
              "left a front view, right a three-quarter view, soft even window daylight, natural realistic skin, "
              "{style}, no text. The child: {look}"),
}
KEEP = ("Keep exactly the same {who} from the reference photo: same face shape, same eyes, same eyebrows, same nose, "
        "same mouth, same hair. Same layout as the reference: same backdrop, same views side by side, soft even window "
        "daylight, {style}, realistic photo, no text.")


def zimage(prompt, seed, prefix, w=1152, h=864):
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "z_image_turbo_bf16.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "lumina2"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.0}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        "7": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["4", 0], "positive": ["5", 0], "negative": ["6", 0],
              "latent_image": ["7", 0], "seed": seed, "steps": 8, "cfg": 1.0, "sampler_name": "res_multistep",
              "scheduler": "simple", "denoise": 1.0}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": prefix}},
    }


def run(api, g):
    try:
        r = urllib.request.urlopen(urllib.request.Request(api + "/prompt", json.dumps({"prompt": g}).encode(),
                                                          {"Content-Type": "application/json"}))
    except urllib.error.HTTPError as e:
        sys.exit(e.read().decode()[:1500])
    pid = json.load(r)["prompt_id"]
    while True:
        h = json.load(urllib.request.urlopen(f"{api}/history/{pid}"))
        if pid in h:
            return h[pid]["status"].get("status_str")
        time.sleep(2)


def contact_sheet(dst, keys):
    from PIL import Image, ImageDraw, ImageFont
    rows = [(k, sorted(glob.glob(os.path.join(dst, f"{k}_*.png")))) for k in keys]
    rows = [(k, fs) for k, fs in rows if fs]
    if not rows:
        return
    tw, th = 480, 360
    cols = max(len(fs) for _, fs in rows)
    sheet = Image.new("RGB", (cols * tw + 120, len(rows) * th), (18, 18, 18))
    d = ImageDraw.Draw(sheet)
    try:
        f = ImageFont.truetype("msjh.ttc" if os.name == "nt" else "DejaVuSans.ttf", 28)
    except OSError:
        f = ImageFont.load_default()
    for r, (k, fs) in enumerate(rows):
        d.text((12, r * th + th // 2 - 14), k, font=f, fill=(230, 230, 230))
        for c, fp in enumerate(fs):
            sheet.paste(Image.open(fp).convert("RGB").resize((tw, th)), (120 + c * tw, r * th))
            d.text((120 + c * tw + 8, r * th + 6), os.path.splitext(os.path.basename(fp))[0].split("_")[-1],
                   font=f, fill=(255, 220, 80))
    out = os.path.join(dst, "定裝總覽.jpg")
    sheet.save(out, quality=90)
    print("總覽", out)


def main():
    ap = argparse.ArgumentParser(description="定裝照（Z-Image 從文字畫／Qwen-Image-Edit 換年紀）")
    ap.add_argument("config")
    ap.add_argument("keys", nargs="*")
    ap.add_argument("--age", help="換年紀：ages 裡的鍵，例如 boy6")
    ap.add_argument("--sheet", action="store_true", help="只重做總覽圖")
    ap.add_argument("--count", type=int)
    ap.add_argument("--seed", type=int, default=20181208)
    ap.add_argument("--api", default=os.environ.get("COMFYUI_API", "http://127.0.0.1:8000"))
    a = ap.parse_args()

    cfg = json.load(open(a.config, encoding="utf-8"))
    base = os.path.dirname(os.path.abspath(a.config))
    dst = os.path.join(base, "定裝")
    os.makedirs(dst, exist_ok=True)
    style = cfg.get("style", "Japanese film photography color, pale and soft")
    chars = cfg.get("characters", {})
    n = a.count or cfg.get("count", 3)
    order = list(chars) + [k for k in cfg.get("ages", {}) if k not in chars]
    if a.sheet:
        return contact_sheet(dst, order)

    if a.age:
        spec = cfg["ages"][a.age]
        ref = os.path.join(base, spec["from"])
        who = spec.get("who", "person")
        prompt = spec["change"].rstrip() + " " + KEEP.format(who=who, style=style)
        for i in range(n):
            name = f"cast_{a.age}_s{i + 1}"
            out = os.path.join(dst, f"{a.age}_{i + 1}.png")
            subprocess.run([sys.executable, os.path.join(HERE, "make_keyframe.py"), name, prompt, ref,
                            "--seed", str(a.seed + i * 53), "--size", "1152x864", "--copy-to", out, "--api", a.api],
                           check=True)
            print(a.age, i + 1, out)
        return contact_sheet(dst, order)

    for k in a.keys or list(chars):
        c = chars[k]
        prompt = SHEET[c.get("kind", "adult")].format(style=style, look=c["look"])
        for i in range(n):
            prefix = f"cast/{k}_s{i + 1}"
            st = run(a.api, zimage(prompt, a.seed + order.index(k) * 1000 + i * 37, prefix))
            if st != "success":
                sys.exit(f"{k} {i + 1}: {st}")
            src = sorted(glob.glob(os.path.join(comfy_output(), prefix + "_*.png")), key=os.path.getmtime)[-1]
            shutil.copy(src, os.path.join(dst, f"{k}_{i + 1}.png"))
            print(k, i + 1, src)
    contact_sheet(dst, order)


if __name__ == "__main__":
    main()
