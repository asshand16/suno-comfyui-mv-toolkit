#!/usr/bin/env python3
"""用 ComfyUI 的 RealESRGAN 把每段影片放大到 1920×1088（一段一段排隊，跑完一段才送下一段）。

用法：
  python upscale_clips.py --src let_me_stay_mv_hq --dst let_me_stay_mv_final
  python upscale_clips.py --src redline_mv_hq --dst redline_mv_final --shots 3,5,12

--src / --dst 是 ComfyUI output 底下的資料夾名稱；已經放大過的段落會跳過。
需要 ComfyUI 已啟動，且 models/upscale_models 裡有 RealESRGAN_x2plus.pth 或 RealESRGAN_x4.pth
（--model auto 會優先用 2 倍模型，快很多）。一次只送一段，卡住的段落會中斷並跳過（看門狗見 comfy_client.py）。
"""
import argparse, glob, os, re, shutil, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comfy_paths import comfy_input, comfy_output
from comfy_client import Comfy, upscale_graph


def log(m):
    print(time.strftime("%m-%d %H:%M:%S ") + m, flush=True)


def newest(folder, s):
    fs = sorted(glob.glob(os.path.join(folder, f"shot_{s:02d}_*.mp4")), key=os.path.getmtime)
    return fs[-1] if fs else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="來源資料夾（ComfyUI output 底下）")
    ap.add_argument("--dst", required=True, help="輸出資料夾（ComfyUI output 底下）")
    ap.add_argument("--shots", default="", help="只放大這些段（逗號分隔），預設全部")
    ap.add_argument("--model", default="auto", help="放大模型檔名；auto＝有 2 倍模型就用 2 倍，否則 4 倍")
    ap.add_argument("--size", default="1920x1088", help="最後縮到的尺寸（寬x高，需為 16 的倍數）")
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--timeout-min", type=float, default=40, help="單段開始執行後最長分鐘數（排隊時間不算）")
    a = ap.parse_args()

    out_root, inp = comfy_output(), comfy_input()
    src = os.path.join(out_root, a.src)
    w, h = map(int, a.size.lower().split("x"))
    ids = sorted({int(m.group(1)) for f in os.listdir(src) if (m := re.match(r"shot_(\d+)_", f))})
    if a.shots:
        ids = [i for i in ids if i in {int(x) for x in a.shots.split(",")}]

    c = Comfy(a.api, log=log)
    model = c.pick_upscale_model(a.model)
    log(f"放大模型：{model}，共 {len(ids)} 段")
    for s in ids:
        if newest(os.path.join(out_root, a.dst), s):
            log(f"第 {s:02d} 段已放大，跳過"); continue
        name = f"upscale_{a.src}_{s:02d}.mp4"
        shutil.copy(newest(src, s), os.path.join(inp, name))
        c.run_job(upscale_graph(name, f"{a.dst}/shot_{s:02d}", model, w, h, a.fps), f"第 {s:02d} 段",
                  first_limit=a.timeout_min * 60, step_limit=a.timeout_min * 60, job_limit=a.timeout_min * 60)


if __name__ == "__main__":
    main()
