"""用 Qwen-Image-Edit-2509（Lightning 4 步）從參考圖做首幀／尾幀，讓每段的人物長相一致。

MiniMax H3 只吃首幀和尾幀，不能直接放角色參考圖。所以先用這支把「定裝照＋場景描述」做成首幀，
再在 mv.json 的 "keyframes" 指定給 run_mv.py 用。

用法：
  python make_keyframe.py 輸出名稱 "提示詞" 參考圖1 [參考圖2] [參考圖3] [--seed 1] [--size 1344x768]
  例：python make_keyframe.py key_05 "Close-up of the woman in image 1 on a foggy pier, facing the camera" 角色/女主.png --seed 1005

輸出：ComfyUI output 資料夾下的 keyframes/輸出名稱_00001_.png（--copy-to 可另外複製一份到專案）

需要的模型（放在 ComfyUI 的 models 底下）：
  diffusion_models/qwen_image_edit_2509_fp8_e4m3fn.safetensors
  loras/Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors
  text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors
  vae/qwen_image_vae.safetensors

小技巧：
  - 提示詞用 "the woman in image 1"、"the boy from image 2" 指定誰是誰。
  - 要改已經做好的首幀（例如修眉毛、拿掉手），把那張首幀當 image 1，提示詞寫
    "Same photo as image 1 ... change only ..."。
  - 尾幀用同樣方法從首幀改出來，構圖才接得上。
"""
import argparse, glob, json, os, shutil, sys, time, urllib.error, urllib.request
from comfy_paths import comfy_input, comfy_output

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("prompt"); ap.add_argument("refs", nargs="+")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--size", default="1344x768")
ap.add_argument("--api", default=os.environ.get("COMFYUI_API", "http://127.0.0.1:8000"))
ap.add_argument("--copy-to", help="另外複製一份到這個路徑")
a = ap.parse_args()
if len(a.refs) > 3:
    sys.exit("最多 3 張參考圖")
W, H = map(int, a.size.lower().split("x"))
INP = comfy_input()

g = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "qwen_image_edit_2509_fp8_e4m3fn.safetensors", "weight_dtype": "default"}},
     "1b": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors", "strength_model": 1.0}},
     "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors", "type": "qwen_image"}},
     "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
     "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1b", 0], "shift": 3.0}},
     "7": {"class_type": "EmptySD3LatentImage", "inputs": {"width": W, "height": H, "batch_size": 1}},
     "8": {"class_type": "KSampler", "inputs": {"model": ["4", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0],
           "seed": a.seed, "steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
     "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
     "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "keyframes/" + a.out}}}
enc = {"clip": ["2", 0], "vae": ["3", 0], "prompt": a.prompt}
for i, p in enumerate(a.refs, 1):
    n = f"kf_{a.out}_{i}{os.path.splitext(p)[1]}"
    shutil.copy(p, os.path.join(INP, n))
    g[f"r{i}"] = {"class_type": "LoadImage", "inputs": {"image": n}}
    g[f"s{i}"] = {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": [f"r{i}", 0], "upscale_method": "lanczos", "megapixels": 1.0, "resolution_steps": 8}}
    enc[f"image{i}"] = [f"s{i}", 0]
g["5"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": enc}
g["6"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": dict(enc, prompt="")}

try:
    r = urllib.request.urlopen(urllib.request.Request(a.api + "/prompt", json.dumps({"prompt": g}).encode(), {"Content-Type": "application/json"}))
except urllib.error.HTTPError as e:
    sys.exit(e.read().decode()[:1500])
pid = json.load(r)["prompt_id"]
while True:
    h = json.load(urllib.request.urlopen(f"{a.api}/history/{pid}"))
    if pid in h:
        st = h[pid]["status"].get("status_str"); break
    time.sleep(2)
if st != "success":
    sys.exit(f"{a.out}: {st}")
out = sorted(glob.glob(os.path.join(comfy_output(), "keyframes", a.out + "_*.png")), key=os.path.getmtime)[-1]
if a.copy_to:
    shutil.copy(out, a.copy_to); out = a.copy_to
print(out)
