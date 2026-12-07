"""檢查每段片段的切點，找出跳鏡和片尾閃格。

H3 常會在「一鏡到底」的段落自己加切點，也可能在片尾剛好切到下一個畫面，
剪進 MV 後就會閃出 1～2 格。這支用 ffmpeg 的場景偵測列出每段的切點，跟分鏡比對。

用法：
  python check_cuts.py --project 專案資料夾 --clips ComfyUI輸出/xxx_hq [--threshold 0.15]
  python check_cuts.py --video 成品.mp4            # 只檢查整支成品有沒有很接近的兩個切點（閃格）

標記：
  跳鏡   分鏡寫 1 個鏡頭，片段裡卻有切點
  閃格   切點落在 MV 用到的長度（shots.json 的 duration）結束前 0.1 秒內，剪完會閃一下
"""
import argparse, glob, json, os, re, subprocess


def cuts(path, th):
    o = subprocess.run(["ffmpeg", "-hide_banner", "-i", path, "-vf", f"select='gt(scene,{th})',metadata=print", "-an", "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace").stderr
    return [float(t) for t in re.findall(r"pts_time:([\d.]+)", o)]


ap = argparse.ArgumentParser()
ap.add_argument("--project"); ap.add_argument("--clips"); ap.add_argument("--video")
ap.add_argument("--threshold", type=float, default=0.15)
a = ap.parse_args()

if a.video:
    t = cuts(a.video, 0.12)
    close = [(x, y) for x, y in zip(t, t[1:]) if y - x < 0.3]
    print(f"{len(t)} 個切點；" + ("沒有閃格" if not close else "疑似閃格：" + ", ".join(f"{x:.2f}–{y:.2f}s" for x, y in close)))
else:
    shots = json.load(open(os.path.join(a.project, "shots.json"), encoding="utf-8"))["shots"]
    for s in shots:
        f = sorted(glob.glob(os.path.join(a.clips, f"shot_{s['id']:02d}_*.mp4")))
        if not f:
            print(f"{s['id']:02d}  缺片段"); continue
        c = cuts(f[-1], a.threshold)
        m = re.search(r"Storyboard \((\d+) shot", s.get("prompt", ""))
        n = int(m.group(1)) if m else None
        d = s.get("duration", 0)
        flags = []
        if n == 1 and any(x < d for x in c):
            flags.append("跳鏡")
        if any(0 < d - x < 0.1 for x in c):
            flags.append("閃格")
        print(f"{s['id']:02d}  分鏡 {n or '?'} 鏡  用到 {d:.2f}s  切點 {[round(x, 2) for x in c]}  {' '.join(flags)}")
