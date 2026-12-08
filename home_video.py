#!/usr/bin/env python3
"""
家庭錄影帶風格 MV 剪輯：日期戳記、V8 質感、片段自帶的生活音效、歌詞。

ComfyUI（MiniMax H3）生成的每段影片本來就有聲音：笑聲、呼吸、水聲、腳步聲⋯⋯
這支腳本把這些聲音挑出來，對齊剪接點，壓在原曲底下；畫面右下角加上每段的拍攝日期，
像翻出一捲老家庭錄影帶。範例：《睡在我手臂上》（52 鏡、4:3）。

用法（需要 Python 3.8+、numpy、ffmpeg）：
  python home_video.py projects/歌名 --init            # 產生 home_video.json 範本（每段的日期、調色⋯⋯）
  python home_video.py projects/歌名                   # 剪出成品 歌名_MV.mp4
  python home_video.py projects/歌名 --labels          # 左上角標段落編號，看片修正用
  python home_video.py projects/歌名 --version v3      # 檔名加版本 → 歌名_MV_v3.mp4
  python home_video.py projects/歌名 --sfx-report      # 只列出每段音效的判定，不剪
選項：
  --clips 資料夾   放 shot_XX 影片的資料夾（預設：ComfyUI output 底下 shots.json 的 output_folder）
  --song 檔案      原曲（預設：專案資料夾裡的 mp3）
  --no-sfx         不加片段音效，只放原曲
  --no-subs        不燒歌詞
同一段有多個檔案（重抽過）時，自動用編號最大的那一個（跟 assemble_mv.py 一樣）。

home_video.json 的欄位（段落編號用字串 "1"、"2"⋯⋯）：
  size       輸出大小，例如 "960x720"（4:3）或 "1280x720"
  look       全片的質感：stamp＝只加日期戳記（預設）、v8＝V8 錄影帶質感＋日期、none＝什麼都不加
  v8_shots   不管 look 是什麼，這幾段一律加 V8 質感（例如結尾播放的「當年錄影」）
  dates      每段的日期與時刻，例如 {"1": "2018.06.14 14"}（14＝下午 2 點）；沒填的段落不加戳記
  trim       從影片第幾秒開始用，例如 {"30": 2.2}（動作在後段時）
  grade      個別段落的 ffmpeg 調色，例如 {"17": "eq=brightness=0.06:saturation=0.9"}
  sfx        片段音效：enable、gain（dB）、offset（秒，取聲音的起點）、force（強制使用的段落）、
             skip（不用的段落）、tonal_max（像音樂的門檻）、target_db（每段的目標音量）
  subs       歌詞樣式：font、size、margin_v（以 720 高的畫面為準）
"""
import argparse, json, os, shutil, subprocess, sys, wave
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from assemble_mv import find_clips
from comfy_paths import comfy_output

SR = 48000
FONT_STAMP = {"win32": "C\\:/Windows/Fonts/OCRAEXT.TTF"}.get(sys.platform, "")
FONT_LABEL = {"win32": "C\\:/Windows/Fonts/msjh.ttc"}.get(sys.platform, "")

DEFAULT = {
    "size": "960x720",
    "look": "stamp",
    "v8_shots": [],
    "dates": {},
    "trim": {},
    "grade": {},
    "sfx": {"enable": True, "gain": {}, "offset": {}, "force": [], "skip": [],
            "tonal_max": 0.52, "target_db": -34, "max_boost_db": 12},
    "subs": {"font": "Microsoft JhengHei", "size": 36, "margin_v": 96},
}


def v8_filter(W, H):
    """V8 錄影帶質感：降解析再放大、色度偏移暈開、亮部溢出、雜訊、暗角、略柔。"""
    return (f"scale={W * 3 // 8}:{H * 3 // 8},scale={W}:{H}:flags=bicubic,chromashift=cbh=-4:crh=-6,"
            "curves=all='0/0.04 0.8/0.86 1/1',noise=alls=7:allf=t,vignette=PI/5,gblur=sigma=0.6")


def stamp_filter(spec, W, H):
    """右下角黃色日期戳記：PM 3:14 ／ NOV. 2 2020。spec 例如 "2020.11.02 15"。"""
    date, _, hour = spec.partition(" ")
    hour = int(hour or 15)
    y, m, d = date.split(".")
    mon = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"][int(m) - 1]
    t1 = f"{'PM' if hour >= 12 else 'AM'} {(hour - 1) % 12 + 1}\\:{(int(d) * 7) % 60:02d}"
    t2 = f"{mon}.{int(d):2d} {y}"
    k = H / 720
    font = f"fontfile='{FONT_STAMP}':" if FONT_STAMP else ""
    common = (f"{font}fontsize={round(30 * k)}:fontcolor=0xFFC446:shadowcolor=0x140A00:"
              f"shadowx={max(1, round(2 * k))}:shadowy={max(1, round(2 * k))}")
    x = f"w-{round(270 * k)}"
    return (f"drawtext={common}:text='{t1}':x={x}:y=h-{round(100 * k)},"
            f"drawtext={common}:text='{t2}':x={x}:y=h-{round(62 * k)}")


# ---------- 片段音效 ----------

def read_audio(path, dur, ofs=0.0):
    import numpy as np
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{ofs:.3f}", "-i", path, "-t", f"{dur:.4f}", "-vn", "-ac", "1",
                        "-ar", str(SR), "-af", "highpass=f=110,lowpass=f=9000", "-f", "s16le", "-"], capture_output=True)
    return np.frombuffer(p.stdout, np.int16).astype(np.float32) / 32768


def tonal(x):
    """主頻（80–1000 Hz）在相鄰音框間保持穩定的比例：音樂、哼唱高，笑聲、水聲、呼吸低。"""
    import numpy as np
    n, hop = 4096, 1024
    if len(x) < n * 4:
        return 0.0
    win = np.hanning(n)
    S = np.abs(np.fft.rfft(np.stack([x[i:i + n] * win for i in range(0, len(x) - n, hop)]), axis=1))
    f = np.fft.rfftfreq(n, 1 / SR)
    B = S[:, (f >= 80) & (f <= 1000)]
    e = (S ** 2).sum(1)
    loud = e > np.percentile(e, 40)
    peaky = B.max(1) > 6 * np.median(B, 1)
    stable = np.abs(np.diff(B.argmax(1))) <= 1
    ok = (loud & peaky)[1:] & (loud & peaky)[:-1]
    return float((stable & ok).sum() / max(1, loud[1:].sum()))


def build_sfx(shots, clips, cfg, out):
    """每段取「剪進成品的那一截」的聲音，濾掉像音樂的段落，音量拉齊後接成一條音效軌。"""
    import numpy as np
    fx = cfg["sfx"]
    total = shots[-1]["end"]
    track = np.zeros(int(round(total * SR)) + SR, np.float32)
    report, fl = [], int(0.12 * SR)
    for s in shots:
        k, c = str(s["id"]), clips.get(s["id"])
        if not c:
            continue
        if s["id"] in fx["skip"]:
            report.append((s["id"], None, "跳過（設定）")); continue
        x = read_audio(c, s["end"] - s["start"], fx["offset"].get(k, cfg["trim"].get(k, 0.0)))
        if len(x) == 0:
            report.append((s["id"], None, "無聲")); continue
        t = tonal(x)
        if t > fx["tonal_max"] and s["id"] not in fx["force"]:
            report.append((s["id"], t, "跳過（像音樂）")); continue
        rms = np.sqrt(np.mean(x ** 2)) + 1e-9
        x = x * min(10 ** (fx["target_db"] / 20) / rms, 10 ** (fx["max_boost_db"] / 20)) * 10 ** (fx["gain"].get(k, 0) / 20)
        env = np.ones_like(x)
        m = min(fl, len(x) // 2)
        env[:m] = np.linspace(0, 1, m)
        env[len(x) - m:] = np.linspace(1, 0, m)
        i0 = int(round(s["start"] * SR))
        track[i0:i0 + len(x)] += x * env
        report.append((s["id"], t, "使用"))
    with wave.open(out, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(track, -1, 1) * 32767).astype(np.int16).tobytes())
    return report


def srt_to_ass(srt, W, H, st):
    """歌詞：白字、淡陰影、置中下方、淡入淡出（大小以 720 高的畫面為準）。"""
    import re
    def t(x):
        h, m, sec = x.replace(",", ".").split(":")
        v = int(h) * 3600 + int(m) * 60 + float(sec)
        return f"{int(v // 3600)}:{int(v % 3600 // 60):02d}:{v % 60:05.2f}"
    k = H / 720
    head = ("[Script Info]\nScriptType: v4.00+\n"
            f"PlayResX: {W}\nPlayResY: {H}\n\n[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
            "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
            "MarginL, MarginR, MarginV, Encoding\n"
            f"Style: Lyric,{st['font']},{round(st['size'] * k)},&H00F4F4F4,&H00FFFFFF,&H50000000,&H64000000,0,0,0,0,100,100,"
            f"{3 * k:.1f},0,1,{1.2 * k:.1f},{1.5 * k:.1f},2,40,40,{round(st['margin_v'] * k)},1\n\n[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
    ev = []
    for block in re.split(r"\n\s*\n", open(srt, encoding="utf-8-sig").read().strip()):
        lines = block.strip().splitlines()
        i = next((j for j, x in enumerate(lines) if "-->" in x), None)
        if i is None:
            continue
        m = re.match(r"\s*(\S+)\s*-->\s*(\S+)", lines[i])
        text = "\\N".join(x.strip() for x in lines[i + 1:] if x.strip())
        ev.append(f"Dialogue: 0,{t(m.group(1))},{t(m.group(2))},Lyric,,0,0,0,,{{\\fad(250,250)}}{text}")
    return head + "\n".join(ev) + "\n"


# ---------- 剪輯 ----------

def load_cfg(path):
    cfg = json.loads(json.dumps(DEFAULT))
    if os.path.exists(path):
        user = json.load(open(path, encoding="utf-8"))
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict) and k != "dates":
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg


def main():
    ap = argparse.ArgumentParser(description="家庭錄影帶風格 MV 剪輯")
    ap.add_argument("project")
    ap.add_argument("--config", default="home_video.json")
    ap.add_argument("--clips")
    ap.add_argument("--song")
    ap.add_argument("--out")
    ap.add_argument("--version", default="")
    ap.add_argument("--labels", action="store_true")
    ap.add_argument("--no-sfx", action="store_true")
    ap.add_argument("--no-subs", action="store_true")
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--sfx-report", action="store_true")
    a = ap.parse_args()

    base = os.path.abspath(a.project)
    plan = json.load(open(os.path.join(base, "shots.json"), encoding="utf-8"))
    shots = plan["shots"]
    cfg_path = os.path.join(base, a.config)
    if a.init:
        if os.path.exists(cfg_path):
            sys.exit(f"{cfg_path} 已經存在，不覆蓋")
        cfg = json.loads(json.dumps(DEFAULT))
        cfg["dates"] = {str(s["id"]): "" for s in shots}
        json.dump(cfg, open(cfg_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("已產生", cfg_path, "：把每段的日期填進 dates（例如 \"2018.06.14 14\"）")
        return
    cfg = load_cfg(cfg_path)
    if not shutil.which("ffmpeg"):
        sys.exit("找不到 ffmpeg。請先安裝 ffmpeg 並加入 PATH。")
    clips_dir = a.clips or os.path.join(comfy_output(), plan.get("output_folder", ""))
    clips = find_clips(clips_dir)
    song = a.song or next((os.path.join(base, f) for f in sorted(os.listdir(base))
                           if f.lower().endswith((".mp3", ".wav", ".m4a", ".flac"))), None)
    if not song:
        sys.exit("找不到音樂檔：請把 mp3 放進專案資料夾，或用 --song 指定")
    work = os.path.join(base, "_home_video")
    os.makedirs(work, exist_ok=True)

    sfx = None
    if cfg["sfx"]["enable"] and not a.no_sfx:
        sfx = os.path.join(work, "音效軌.wav")
        report = build_sfx(shots, clips, cfg, sfx)
        if a.sfx_report:
            for sid, t, r in report:
                print(f"{sid:02d}", "—" if t is None else f"{t:.2f}", r)
            return

    W, H = (int(v) for v in cfg["size"].split("x"))
    fps = plan.get("fps", 24)
    parts = []
    for s in shots:
        k, n = str(s["id"]), round(s["end"] * fps) - round(s["start"] * fps)
        out = os.path.join(work, f"shot_{s['id']:02d}.mp4")
        c = clips.get(s["id"])
        if c:
            vf = f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},fps={fps}"
            if k in cfg["grade"]:
                vf += "," + cfg["grade"][k]
            vf += ",tpad=stop_mode=clone:stop_duration=10"
            if cfg["look"] == "v8" or s["id"] in cfg["v8_shots"]:
                vf += "," + v8_filter(W, H)
            if cfg["look"] != "none" and cfg["dates"].get(k):
                vf += "," + stamp_filter(cfg["dates"][k], W, H)
            src = ["-ss", str(cfg["trim"][k])] if k in cfg["trim"] else []
            src += ["-i", c]
        else:
            print(f"第 {s['id']:02d} 段還沒有影片，先放黑畫面")
            vf, src = "null", ["-f", "lavfi", "-i", f"color=c=black:s={W}x{H}:r={fps}"]
        if a.labels:
            open(os.path.join(work, f"{s['id']:02d}.txt"), "w", encoding="utf-8").write(
                f"{s['id']:02d}  {s.get('section', '')}  {os.path.basename(c) if c else '（缺）'}")
            font = f"fontfile='{FONT_LABEL}':" if FONT_LABEL else ""
            vf += (f",drawtext={font}textfile='{s['id']:02d}.txt':x=16:y=14:fontsize={round(22 * H / 720)}:"
                   "fontcolor=white@0.9:box=1:boxcolor=black@0.45:boxborderw=6")
        subprocess.run(["ffmpeg", "-v", "error", "-y", *src, "-vf", vf, "-an", "-frames:v", str(n),
                        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(fps), out], check=True, cwd=work)
        parts.append(out)
        print(f"\r剪接 {len(parts)}/{len(shots)}", end="", flush=True)
    print()
    open(os.path.join(work, "list.txt"), "w", encoding="utf-8").write("".join(f"file '{p}'\n" for p in parts))

    vf = []
    srt = os.path.join(base, "lyrics.srt")
    if not a.no_subs and os.path.exists(srt):
        open(os.path.join(work, "lyrics.ass"), "w", encoding="utf-8").write(srt_to_ass(srt, W, H, cfg["subs"]))
        vf = ["-vf", "subtitles=lyrics.ass"]
    if sfx:
        # 音效軌壓在歌底下：先 +2 dB，歌大聲時再被側鏈壓低，最後限幅
        fc = ("[2:a]aformat=channel_layouts=stereo,volume=2dB[fx];[1:a]asplit[s1][s2];"
              "[fx][s2]sidechaincompress=threshold=0.06:ratio=4:attack=30:release=400[fxd];"
              "[s1][fxd]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.95[a]")
        audio = ["-i", sfx, "-filter_complex", fc, "-map", "0:v", "-map", "[a]"]
    else:
        audio = ["-map", "0:v", "-map", "1:a"]
    name = f"{plan.get('song', 'MV')}_MV" + (f"_{a.version}" if a.version else "") + ("_標號" if a.labels else "") + ".mp4"
    dst = os.path.abspath(a.out or os.path.join(base, name))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", "list.txt", "-i", song]
                   + audio + vf + ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k",
                                   "-shortest", "-movflags", "+faststart", dst], check=True, cwd=work)
    print("完成", dst)


if __name__ == "__main__":
    main()
