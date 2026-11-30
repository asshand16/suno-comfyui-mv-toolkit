#!/usr/bin/env python3
"""用 ComfyUI 的 RealESRGAN 把每段影片放大到 1920×1088（一段一段排隊，跑完一段才送下一段）。

用法：
  python upscale_clips.py --src let_me_stay_mv_hq --dst let_me_stay_mv_final
  python upscale_clips.py --src redline_mv_hq --dst redline_mv_final --shots 3,5,12

--src / --dst 是 ComfyUI output 底下的資料夾名稱；已經放大過的段落會跳過。
需要 ComfyUI 已啟動，且 models/upscale_models 裡有 RealESRGAN_x4.pth。
"""
import argparse, glob, json, os, re, shutil, sys, time, urllib.request, uuid
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comfy_paths import comfy_input, comfy_output


def call(api, path, data=None):
    req = urllib.request.Request(api + path, data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=30))


def newest(folder, s):
    fs = sorted(glob.glob(os.path.join(folder, f"shot_{s:02d}_*.mp4")), key=os.path.getmtime)
    return fs[-1] if fs else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="來源資料夾（ComfyUI output 底下）")
    ap.add_argument("--dst", required=True, help="輸出資料夾（ComfyUI output 底下）")
    ap.add_argument("--shots", default="", help="只放大這些段（逗號分隔），預設全部")
    ap.add_argument("--model", default="RealESRGAN_x4.pth")
    ap.add_argument("--size", default="1920x1088", help="最後縮到的尺寸（寬x高，需為 16 的倍數）")
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--timeout-min", type=float, default=40, help="單段最長等待分鐘數")
    a = ap.parse_args()

    out_root, inp = comfy_output(), comfy_input()
    src = os.path.join(out_root, a.src)
    w, h = map(int, a.size.lower().split("x"))
    ids = sorted({int(m.group(1)) for f in os.listdir(src) if (m := re.match(r"shot_(\d+)_", f))})
    if a.shots:
        ids = [i for i in ids if i in {int(x) for x in a.shots.split(",")}]

    for s in ids:
        if newest(os.path.join(out_root, a.dst), s):
            print(f"第 {s:02d} 段已放大，跳過"); continue
        name = f"upscale_{a.src}_{s:02d}.mp4"
        shutil.copy(newest(src, s), os.path.join(inp, name))
        g = {"1": {"class_type": "LoadVideo", "inputs": {"file": name}},
             "2": {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}},
             "3": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": a.model}},
             "4": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["3", 0], "image": ["2", 0]}},
             "5": {"class_type": "ImageScale", "inputs": {"image": ["4", 0], "upscale_method": "lanczos",
                                                          "width": w, "height": h, "crop": "center"}},
             "6": {"class_type": "CreateVideo", "inputs": {"images": ["5", 0], "fps": a.fps}},
             "7": {"class_type": "SaveVideo", "inputs": {"video": ["6", 0], "filename_prefix": f"{a.dst}/shot_{s:02d}",
                                                         "format": "auto", "format.codec": "auto", "codec": "auto"}}}
        pid = call(a.api, "/prompt", {"prompt": g, "client_id": str(uuid.uuid4())})["prompt_id"]
        t0 = time.time()
        while time.time() - t0 < a.timeout_min * 60:
            hist = call(a.api, f"/history/{pid}").get(pid)
            if hist and hist.get("status", {}).get("completed"):
                print(f"第 {s:02d} 段：完成（{time.time() - t0:.0f} 秒）"); break
            if hist and hist.get("status", {}).get("status_str") == "error":
                print(f"第 {s:02d} 段：失敗"); break
            time.sleep(10)
        else:
            print(f"第 {s:02d} 段：逾時，跳過")


if __name__ == "__main__":
    main()
