#!/usr/bin/env python3
"""一首歌從頭到尾：文生影（草稿 0.3 → 正式 0.6）→ 對嘴 → 放大 → 圖生影修正 → 放大 → 疊回 → 剪輯。

用法：
  python run_mv.py projects/我的歌                       # 依 mv.json 跑完所有步驟
  python run_mv.py projects/我的歌 --stages draft,cut     # 只跑草稿，剪看片版給人挑
  python run_mv.py projects/我的歌 --stages fix,cut       # 只做修正和剪輯
  python run_mv.py projects/我的歌 --dry-run              # 只列出會跑什麼，不送 ComfyUI

步驟（--stages，逗號分隔，預設 hq,lip,up,fix,cut）：
  draft  全部段落 0.3、Turbo 8 步            → <name>_draft
  hq     正式段落 0.6、Turbo 8 步            → <name>_hq
  lip    對嘴段落（從 _hq 片段錨定重繪）       → <name>_hq_lipsync
  up     RealESRGAN 放大到 1920×1088         → <name>_final、<name>_final_lip
  fix    圖生影修正：關鍵幀當首尾幀生成那一鏡 → 放大 → 疊回 → <name>_out、<name>_out_lip
  cut    剪看片版（左上角標段號和版本）和正式版

每一步都會跳過已經有成品的段落，所以中斷後重跑同一行指令就會接著做。
開始送工作前會等 ComfyUI 的佇列空下來，一次只送一個工作，有看門狗（第一步或步與步之間太久就中斷、跳過）。

專案資料夾要有 shots.json（prompt 欄位）和 mv.json，mv.json 範例：
{
  "name": "redline",                 // 輸出資料夾的前綴
  "title": "紅線斷了",                // 成品檔名用的歌名，省略＝專案資料夾名稱底線前那段
  "shots": "all",                    // 正式段落："all" 或 [1, 2, 5]
  "lipsync": [8, 11, 18],            // 對嘴段落，可省略
  "clip_seconds": 10,                // 每段生成長度（段落比這長時自動加長）
  "fixes": {                         // 圖生影修正，可省略
    "14": [{"key": "14", "first": "首幀/hand_14.png", "last": "首幀/hand_14.png",
            "prompt": "integrated_multimodal_description: ...", "start": 0, "end": 3.058}],
    "25": [{"crop": [373, 0, 1094, 620], "start": 0, "end": 4.281},
           {"key": "25h", "first": "首幀/hand_25.png", "prompt": "...", "start": 4.281, "end": 6.3}]
  },
  "notes": {"14": "修正手指"},        // 看片版標籤的附註，可省略
  "reroll": {"12": 1},               // 換種子重抽（正式和對嘴都套用），可省略
  "notes_from": "版本說明_v7.md",     // 先讀上一版的段落說明（每行 06=說明），可省略
  "vars": {"STYLE": "2D hand-drawn anime ..."}   // 提示詞裡的 {STYLE} 會換成這段文字，可省略
}
{"shift": 0.458} 把整段往前挪 0.458 秒（動作比拍子慢時用），片段要比段落長 shift 秒以上。
"base": {"final": "上一版成品", "final_lip": "上一版對嘴成品"}：這一輪只重做部分段落時，其餘段落從這裡拿（要跑 fix 階段才會合併）。
fixes 的 start / end（秒；end 為 null＝到片尾）會自動對齊到 0.5 秒內最近的換鏡點，避免閃到下一鏡；
不要對齊就加 "snap": false。
"last" 省略＝跟 "first" 同一張；"first" 也省略＝純文生影。路徑相對於專案資料夾。
"folders" 可以覆寫任一個輸出資料夾名稱（draft/hq/hq_lip/final/final_lip/out/out_lip/fix_raw/fix_up，
fix_raw、fix_up 可用 {key}），方便接手舊專案已經跑好的資料夾；"fix_base": {"25": "資料夾"} 指定某段修正用的底片資料夾。
"""
import argparse, glob, json, os, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from comfy_paths import comfy_input, comfy_output
from comfy_client import Comfy, upscale_graph

API = "http://127.0.0.1:8000"
OUT, INP = comfy_output(), comfy_input()
ENV = dict(os.environ, PYTHONIOENCODING="utf-8")
LOG = None
DRY = False
C = None          # Comfy 連線（main 裡建立）
UP_MODEL = "RealESRGAN_x4.pth"


def log(m):
    line = time.strftime("%m-%d %H:%M:%S ") + m
    print(line, flush=True)
    if LOG:
        open(LOG, "a", encoding="utf-8").write(line + "\n")


def run_job(prompt, name, **kw):
    return C.run_job(prompt, name, **kw)


def newest(folder, s):
    fs = sorted(glob.glob(os.path.join(OUT, folder, f"shot_{s:02d}_*.mp4")))
    return fs[-1] if fs else None


def dur(f):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f]))


def cuts(f):
    r = subprocess.run(["ffmpeg", "-i", f, "-vf", "select='gt(scene,0.2)',showinfo", "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return [float(x) for x in re.findall(r"pts_time:([0-9.]+)", r.stderr)]


def snap(t, cs, tol=0.5):
    if t is None or t == 0:
        return t
    near = [c for c in cs if abs(c - t) <= tol]
    return min(near, key=lambda c: abs(c - t)) if near else t


# ---------- 生成 ----------
REROLL = {}  # mv.json 的 "reroll": {"12": 1}：換種子重抽


def h3_graph(tpl, s, prompt, folder, mp, seconds, first=None, last=None, tag=""):
    g = json.loads(json.dumps(tpl))
    g["20"]["inputs"]["value"] = s
    g["40"]["inputs"]["prompt"] = prompt
    g["27"]["inputs"]["megapixels"] = mp
    g["15"]["inputs"]["value"] = True
    g["25"]["inputs"]["value"] = seconds
    g["21"]["inputs"]["value"] = REROLL.get(str(s), 0)  # 種子 = 20261125 + 段號*1000 + reroll
    g["24"]["inputs"]["f_string"] = folder + "/shot_{a:02d}"
    for k2, path, node in (("first_frame", first, "300"), ("last_frame", last, "301")):
        if not path:
            continue
        name = f"runmv_{tag}_{k2}{os.path.splitext(path)[1]}"
        if not DRY:
            shutil.copy(path, os.path.join(INP, name))
        g[node] = {"class_type": "LoadImage", "inputs": {"image": name}}
        g["40"]["inputs"][k2] = [node, 0]
    return g


def upscale(s, src, folder, tag):
    name = f"runmv_up_{tag}.mp4"
    if not DRY:
        shutil.copy(src, os.path.join(INP, name))
    g = upscale_graph(name, f"{folder}/shot_{s:02d}", UP_MODEL)
    return run_job(g, f"放大 第 {s:02d} 段（{tag}）", first_limit=1800, step_limit=1800, job_limit=40 * 60)


# ---------- 疊回 ----------
def overlay(src, ops, out):
    D = dur(src)
    inputs, fc, cur = ["-i", src], [], "0:v"
    for k, op in enumerate(ops):
        a, b = op["start"], D if op["end"] is None else op["end"]
        nxt = f"v{k}"
        if "shift" in op:  # 整段往前挪（對拍用）：從第 shift 秒開始播
            fc.append(f"[{cur}]trim=start={op['shift']},setpts=PTS-STARTPTS[{nxt}]")
        elif "crop" in op:
            x, y, w, h = op["crop"]
            fc.append(f"[{cur}]split[m{k}][c{k}];[c{k}]crop={w}:{h}:{x}:{y},scale=1920:1088:flags=lanczos[z{k}]")
            fc.append(f"[m{k}][z{k}]overlay=enable='between(t,{a},{b - 0.001})'[{nxt}]")
        else:
            idx = inputs.count("-i"); inputs += ["-i", op["clip"]]
            fc.append(f"[{idx}:v]trim=0:{b - a + 0.1:.3f},setpts=PTS-STARTPTS+{a}/TB,fps=24,scale=1920:1088[z{k}]")
            fc.append(f"[{cur}][z{k}]overlay=enable='between(t,{a},{b - 0.001})':eof_action=pass[{nxt}]")
        cur = nxt
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", ";".join(fc), "-map", f"[{cur}]", "-map", "0:a?",
                    "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "copy", "-t", f"{D:.3f}", out], check=True)


def main():
    global LOG, DRY, API, C, UP_MODEL
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("--config", default="mv.json")
    ap.add_argument("--stages", default="hq,lip,up,fix,cut")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--api", default=API)
    ap.add_argument("--version", default="", help="成品檔名後綴，例如 v2 → 歌名_MV_v2.mp4")
    ap.add_argument("--upscale-model", default="auto", help="放大模型；auto＝有 RealESRGAN_x2plus 就用（快很多），否則 x4")
    a = ap.parse_args()
    API, DRY = a.api, a.dry_run
    P = os.path.abspath(a.project)
    cfg = json.load(open(os.path.join(P, a.config), encoding="utf-8"))
    LOG = os.path.join(P, "run_mv.log")
    stages = [x.strip() for x in a.stages.split(",") if x.strip()]
    plan = json.load(open(os.path.join(P, "shots.json"), encoding="utf-8"))
    shots = {s["id"]: s for s in plan["shots"]}
    ALL = sorted(shots)
    name = cfg["name"]
    F = dict(draft=f"{name}_draft", hq=f"{name}_hq", hq_lip=f"{name}_hq_lipsync", final=f"{name}_final",
             final_lip=f"{name}_final_lip", out=f"{name}_out", out_lip=f"{name}_out_lip",
             fix_raw=f"{name}_fix_{{key}}", fix_up=f"{name}_fixup_{{key}}")
    F.update(cfg.get("folders", {}))
    HQ = ALL if cfg.get("shots", "all") == "all" else sorted(cfg["shots"])
    LIP = sorted(cfg.get("lipsync", []))
    V = cfg.get("vars", {})
    REROLL.update(cfg.get("reroll", {}))

    def expand(t):  # 提示詞裡的 {變數}，變數裡也可以再用變數
        for _ in range(3):
            for k, v in V.items():
                t = t.replace("{" + k + "}", v)
        return t
    fixes = {int(k): [dict(op, prompt=expand(op["prompt"])) if "prompt" in op else op for op in v]
             for k, v in cfg.get("fixes", {}).items()}
    sec = lambda s: max(cfg.get("clip_seconds", 10), round(shots[s].get("duration", 0) + 0.3, 1))
    tpl = json.load(open(os.path.join(HERE, "templates", "MiniMaxH3_api.json"), encoding="utf-8"))
    gpu = any(x in stages for x in ("draft", "hq", "lip", "up", "fix"))
    log(f"=== run_mv {os.path.basename(P)}：{','.join(stages)}{'（dry-run）' if DRY else ''} ===")
    C = Comfy(API, log=log, dry=DRY)
    if gpu and not DRY:
        C.wait_idle()
    if any(x in stages for x in ("up", "fix")):
        UP_MODEL = C.pick_upscale_model(a.upscale_model) if not DRY else a.upscale_model
        log(f"放大模型：{UP_MODEL}")

    # mv.json 的 "keyframes": {"5": {"first": "首幀/05.png", "last": "首幀/05_end.png"}}：用固定的首幀／尾幀生成（路徑相對於專案資料夾）
    KF = {int(k): {kk: os.path.join(P, vv) for kk, vv in v.items()} for k, v in cfg.get("keyframes", {}).items()}
    kf = lambda s: (KF.get(s, {}).get("first"), KF.get(s, {}).get("last"))

    if "draft" in stages:
        for s in cfg.get("draft_shots", ALL):   # mv.json 的 "draft_shots": [1, 2, 3] 只跑這幾段草稿
            if not newest(F["draft"], s):
                run_job(h3_graph(tpl, s, shots[s]["prompt"], F["draft"], 0.3, sec(s), *kf(s), tag=f"{name}_d{s}"), f"草稿 0.3 第 {s:02d} 段")

    if "hq" in stages:
        for s in HQ:
            if not newest(F["hq"], s):
                run_job(h3_graph(tpl, s, shots[s]["prompt"], F["hq"], 0.6, sec(s), *kf(s), tag=f"{name}_h{s}"), f"正式 0.6 第 {s:02d} 段", step_limit=900)

    if "lip" in stages and LIP:
        todo = [s for s in LIP if newest(F["hq"], s) and not newest(F["hq_lip"], s)]
        if todo and not DRY:
            r = subprocess.run([sys.executable, os.path.join(HERE, "build_lipsync_workflow.py"), P, "--shots", ",".join(map(str, todo)),
                                "--clips", os.path.join(OUT, F["hq"]), "--out", os.path.join(P, f"對嘴_{name}.json")], cwd=HERE, env=ENV, capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
            log(f"產生對嘴工作流程：exit {r.returncode}")
            if r.returncode == 0:
                la = json.load(open(os.path.join(P, "lipsync_api.json"), encoding="utf-8"))
                node = next(k for k, v in la.items() if v["class_type"] == "PrimitiveInt" and "lip_no" in v.get("_meta", {}).get("title", ""))
                for k, s in enumerate(todo, 1):
                    g = json.loads(json.dumps(la)); g[node]["inputs"]["value"] = k
                    rn = next((k2 for k2, v in la.items() if v["class_type"] == "PrimitiveInt" and "reroll" in v.get("_meta", {}).get("title", "")), None)
                    if rn:
                        g[rn]["inputs"]["value"] = REROLL.get(str(s), 0)
                    run_job(g, f"對嘴 第 {s:02d} 段", step_limit=900)
        elif todo:
            log(f"[dry-run] 對嘴 {todo}")

    if "up" in stages:
        for s in HQ:
            if not newest(F["final"], s) and newest(F["hq"], s):
                upscale(s, newest(F["hq"], s), F["final"], f"{name}_{s:02d}")
        for s in LIP:
            if not newest(F["final_lip"], s) and newest(F["hq_lip"], s):
                upscale(s, newest(F["hq_lip"], s), F["final_lip"], f"{name}_lip_{s:02d}")

    BASE = cfg.get("base", {})  # 這一輪沒重做的段落沿用哪個資料夾（例如上一版的成品）

    def pick(kind, s):  # kind = "final" / "final_lip"
        return newest(F[kind], s) or (newest(BASE[kind], s) if BASE.get(kind) else None)

    notes = {s: "0.6＋放大" for s in ALL if pick("final", s)}
    if cfg.get("notes_from"):
        for line in open(os.path.join(P, cfg["notes_from"]), encoding="utf-8"):
            if "=" in line and line.split("=", 1)[0].strip().isdigit():
                k, v = line.split("=", 1); notes[int(k)] = v.strip()
    notes.update({int(k): v for k, v in cfg.get("notes", {}).items()})
    clips, clips_lip = F["final"], F["final_lip"]
    if "fix" in stages and (fixes or BASE):
        for s, ops in sorted(fixes.items()):  # 1) 生成並放大每個插入片段
            for op in ops:
                if "crop" in op or "shift" in op:
                    continue
                key = op["key"]; raw, up = F["fix_raw"].format(key=key), F["fix_up"].format(key=key)
                if newest(up, s):
                    continue
                if not newest(raw, s):
                    first = os.path.join(P, op["first"]) if op.get("first") else None
                    last = os.path.join(P, op["last"]) if op.get("last") else first
                    run_job(h3_graph(tpl, s, op["prompt"], raw, 0.6, sec(s), first, last, tag=f"{name}_{key}"),
                            f"修正 {key}（第 {s:02d} 段）", step_limit=900)
                if newest(raw, s):
                    upscale(s, newest(raw, s), up, f"{name}_fix_{key}")
        for kind, dst_dir in (("final", F["out"]), ("final_lip", F["out_lip"])):  # 2) 複製一份成品資料夾（這輪的優先，其餘用 base）
            if not DRY:
                os.makedirs(os.path.join(OUT, dst_dir), exist_ok=True)
                for s in ALL:
                    f = pick(kind, s)
                    if f:
                        shutil.copy(f, os.path.join(OUT, dst_dir, f"shot_{s:02d}_00001_.mp4"))
        for s, ops in sorted(fixes.items()):  # 3) 疊回（對嘴段落疊在對嘴版上）
            dst_dir = F["out_lip"] if s in LIP else F["out"]
            fb = cfg.get("fix_base", {}).get(str(s))
            base = newest(fb, s) if fb else pick("final_lip" if s in LIP else "final", s)
            if not base:
                log(f"第 {s:02d} 段沒有放大後的底片，跳過修正"); continue
            cs = cuts(base)
            real = []
            for op in ops:
                sn = (lambda x: snap(x, cs)) if op.get("snap", True) else (lambda x: x)
                o = dict(op, start=sn(op.get("start", 0)), end=sn(op.get("end")))
                if "shift" in op:
                    o["start"], o["end"] = 0, None
                elif "crop" not in op:
                    o["clip"] = newest(F["fix_up"].format(key=op["key"]), s)
                    if not o["clip"]:
                        log(f"修正 {op['key']} 沒有成品，跳過"); continue
                real.append(o)
            if real and not DRY:
                overlay(base, real, os.path.join(OUT, dst_dir, f"shot_{s:02d}_00001_.mp4"))
            log(f"第 {s:02d} 段疊回：" + "、".join(f"{o.get('key') or ('往前挪 %.3f 秒' % o['shift'] if 'shift' in o else 'crop')} {o['start']:.3f}–{'尾' if o['end'] is None else format(o['end'], '.3f')}" for o in real))
            notes[s] = {int(k): v for k, v in cfg.get("notes", {}).items()}.get(s, "修正")
        clips, clips_lip = F["out"], F["out_lip"]
    elif "cut" in stages and os.path.isdir(os.path.join(OUT, F["out"])) and (fixes or BASE):
        clips, clips_lip = F["out"], F["out_lip"]

    if "draft" in stages:  # 草稿階段剪的是草稿
        clips, LIP = F["draft"], []

    if "cut" in stages:
        song = cfg.get("title") or os.path.basename(P.rstrip("\\/")).split("_")[0]
        suffix = f"_{a.version}" if a.version else ""
        vn = os.path.join(P, f"版本說明{suffix}.md")
        open(vn, "w", encoding="utf-8").write("".join(f"{s:02d}={notes[s]}\n" for s in sorted(notes)))
        for extra, out in ((["--labels", "--version-notes", vn], f"{song}_MV{suffix}_標號.mp4"), ([], f"{song}_MV{suffix}.mp4")):
            cmd = [sys.executable, os.path.join(HERE, "assemble_mv.py"), "--project", P, "--subs", "--allow-missing",
                   "--clips", os.path.join(OUT, clips), "--out", os.path.join(P, out)] + extra
            if LIP:
                cmd += ["--lipsync", ",".join(map(str, LIP)), "--lipsync-clips", os.path.join(OUT, clips_lip)]
            if DRY:
                log("[dry-run] 剪輯 " + out); continue
            r = subprocess.run(cmd, cwd=HERE, env=ENV, capture_output=True, text=True, encoding="utf-8", errors="replace")
            log(f"剪輯 {out}：exit {r.returncode}" + ("" if r.returncode == 0 else " " + (r.stderr or "")[-300:]))
    log("=== run_mv 全部跑完 ===")


if __name__ == "__main__":
    main()
