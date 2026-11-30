#!/usr/bin/env python3
"""把「插入片段」疊回某一段的指定時間，用來修掉某一鏡的小錯（手指、道具、表情），不必整段重跑。

做法：另外用 H3 生成一支只有那一鏡的短片（例如手繪修好的關鍵幀當首尾幀），再用這支工具蓋上去。
三種插入方式：
  vid   另一支影片（會動，最推薦）           ["vid", "插入影片.mp4", 開始秒, 結束秒或 null]
  img   一張圖片慢慢推近（靜止，容易看出來）   ["img", "關鍵幀.png", 開始秒, 結束秒或 null]
  crop  把原片裁切放大，遮掉畫面邊緣的錯誤   ["crop", [x, y, w, h], 開始秒, 結束秒或 null]

設定檔（JSON）範例：
  {"base": "redline_mv_final", "out": "redline_mv_fix",
   "shots": {"14": [["vid", "redline_fix_14/shot_14_00001_.mp4", 0.0, 3.058]],
             "25": [["crop", [373, 0, 1094, 620], 0.0, 4.167], ["vid", "redline_fix_25/shot_25_00001_.mp4", 4.167, 6.3]]}}
路徑都相對於 ComfyUI output 資料夾（img 也可給絕對路徑）。結束秒 null＝到片尾。

小提醒：
- 插入範圍要對準原片的換鏡點（ffmpeg 的 scene 偵測可以找），多 0.1 秒就會閃到下一鏡。
- 靜止圖片插入觀眾一眼就看得出「畫面停住」，能用 vid 就用 vid。

用法：python overlay_inserts.py fixes.json
"""
import json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comfy_paths import comfy_output


def dur(f):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f]))


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    cfg = json.load(open(sys.argv[1], encoding="utf-8"))
    root = comfy_output()
    W, H = map(int, cfg.get("size", "1920x1088").split("x"))
    dst = os.path.join(root, cfg["out"]); os.makedirs(dst, exist_ok=True)
    for sid, ops in cfg["shots"].items():
        s = int(sid)
        src = os.path.join(root, cfg["base"], f"shot_{s:02d}_00001_.mp4"); D = dur(src)
        inputs, fc, cur = ["-i", src], [], "0:v"
        for k, (kind, arg, a, b) in enumerate(ops):
            b = D if b is None else b; nxt = f"v{k}"
            if kind == "vid":
                idx = inputs.count("-i"); inputs += ["-i", os.path.join(root, arg)]
                fc.append(f"[{idx}:v]trim=0:{b - a + 0.1:.3f},setpts=PTS-STARTPTS+{a}/TB,fps=24,scale={W}:{H}[z{k}]")
                fc.append(f"[{cur}][z{k}]overlay=enable='between(t,{a},{b - 0.001})':eof_action=pass[{nxt}]")
            elif kind == "img":
                idx = inputs.count("-i"); n = int(round((b - a) * 24)) + 2
                inputs += ["-loop", "1", "-t", f"{b - a + 0.2:.3f}", "-i", arg if os.path.isabs(arg) else os.path.join(root, arg)]
                fc.append(f"[{idx}:v]scale={W * 2}:{H * 2},zoompan=z='1+0.07*on/{n}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
                          f":d=1:s={W}x{H}:fps=24,setpts=PTS+{a}/TB[z{k}]")
                fc.append(f"[{cur}][z{k}]overlay=enable='between(t,{a},{b - 0.001})':eof_action=pass[{nxt}]")
            elif kind == "crop":
                x, y, w, h = arg
                fc.append(f"[{cur}]split[m{k}][c{k}];[c{k}]crop={w}:{h}:{x}:{y},scale={W}:{H}:flags=lanczos[z{k}]")
                fc.append(f"[m{k}][z{k}]overlay=enable='between(t,{a},{b - 0.001})'[{nxt}]")
            else:
                sys.exit(f"不認得的插入方式：{kind}")
            cur = nxt
        out = os.path.join(dst, f"shot_{s:02d}_00001_.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", ";".join(fc), "-map", f"[{cur}]", "-map", "0:a?",
                        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "copy", "-t", f"{D:.3f}", out], check=True)
        print(f"第 {s:02d} 段：完成 → {out}")


if __name__ == "__main__":
    main()
