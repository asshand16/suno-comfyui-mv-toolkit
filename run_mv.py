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
  "shots": "all",                    // 正式段落："all" 或 [1, 2, 5]
  "lipsync": [8, 11, 18],            // 對嘴段落，可省略
  "clip_seconds": 10,                // 每段生成長度（段落比這長時自動加長）
  "fixes": {                         // 圖生影修正，可省略
    "14": [{"key": "14", "first": "首幀/hand_14.png", "last": "首幀/hand_14.png",
            "prompt": "integrated_multimodal_description: ...", "start": 0, "end": 3.058}],
    "25": [{"crop": [373, 0, 1094, 620], "start": 0, "end": 4.281},
           {"key": "25h", "first": "首幀/hand_25.png", "prompt": "...", "start": 4.281, "end": 6.3}]
  },
  "notes": {"14": "修正手指"}         // 看片版標籤的附註，可省略
}
fixes 的 start / end（秒；end 為 null＝到片尾）會自動對齊到 0.5 秒內最近的換鏡點，避免閃到下一鏡；
不要對齊就加 "snap": false。
"last" 省略＝跟 "first" 同一張；"first" 也省略＝純文生影。路徑相對於專案資料夾。
"folders" 可以覆寫任一個輸出資料夾名稱（draft/hq/hq_lip/final/final_lip/out/out_lip/fix_raw/fix_up，
fix_raw、fix_up 可用 {key}），方便接手舊專案已經跑好的資料夾；"fix_base": {"25": "資料夾"} 指定某段修正用的底片資料夾。
"""
import argparse, glob, json, os, re, shutil, subprocess, sys, time, urllib.request, uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from comfy_paths import comfy_input, comfy_output

API = "http://127.0.0.1:8000"
OUT, INP = comfy_output(), comfy_input()
ENV = dict(os.environ, PYTHONIOENCODING="utf-8")
LOG = None
DRY = False


def log(m):
    line = time.strftime("%m-%d %H:%M:%S ") + m
    print(line, flush=True)
    if LOG:
        open(LOG, "a", encoding="utf-8").write(line + "\n")


def call(path, data=None):
    req = urllib.request.Request(API + path, data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=30).read() or b"{}")


def wait_idle():
    while True:
        try:
            q = call("/queue")
            if not q["queue_running"] and not q["queue_pending"]:
                return
            log("ComfyUI 還有工作在跑，等 1 分鐘")
        except Exception:
            log("連不到 ComfyUI，等 1 分鐘")
        time.sleep(60)


def run_job(prompt, name, first_limit=1500, step_limit=600, job_limit=75 * 60):
    """送一個工作並監看，成功回傳 True。"""
    if DRY:
        log(f"[dry-run] {name}"); return True
    try:
        import websocket
    except ImportError:
        websocket = None
    cid = "run-mv-" + uuid.uuid4().hex[:12]
    ws = None
    if websocket:
        try:
            ws = websocket.create_connection(API.replace("http", "ws") + f"/ws?clientId={cid}", timeout=10)
        except Exception:
            ws = None
    pid = call("/prompt", {"prompt": prompt, "client_id": cid})["prompt_id"]
    t0 = last = time.time(); steps = 0
    while True:
        if ws:
            try:
                m = ws.recv()
                if isinstance(m, str):
                    d = json.loads(m)
                    if d["type"] in ("progress", "executing", "executed") and d["data"].get("prompt_id", pid) == pid:
                        last = time.time()
                        if d["type"] == "progress":
                            steps = d["data"]["value"]
            except Exception as e:
                if not type(e).__name__.endswith("TimeoutException"):
                    ws = None
        else:
            time.sleep(10)
        h = call(f"/history/{pid}").get(pid)
        if h:
            ok = h["status"].get("status_str") == "success"
            log(f"{name}：{'完成' if ok else '失敗'}（{time.time() - t0:.0f} 秒）")
            if ws: ws.close()
            return ok
        now = time.time()
        try:  # 還在排隊（前面有別的工作）就不算時間
            if any(it[1] == pid for it in call("/queue")["queue_pending"]):
                t0 = last = now; continue
        except Exception:
            pass
        if (ws is not None and now - last > (first_limit if steps == 0 else step_limit)) or now - t0 > job_limit:
            log(f"{name}：卡住（{steps} 步、{now - t0:.0f} 秒）→ 中斷、跳過")
            call("/interrupt", {"prompt_id": pid}); call("/queue", {"delete": [pid]}); time.sleep(20)
            if ws: ws.close()
            return False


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
def h3_graph(tpl, s, prompt, folder, mp, seconds, first=None, last=None, tag=""):
    g = json.loads(json.dumps(tpl))
    g["20"]["inputs"]["value"] = s
    g["40"]["inputs"]["prompt"] = prompt
    g["27"]["inputs"]["megapixels"] = mp
    g["15"]["inputs"]["value"] = True
    g["25"]["inputs"]["value"] = seconds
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
    g = {"1": {"class_type": "LoadVideo", "inputs": {"file": name}},
         "2": {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}},
         "3": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": "RealESRGAN_x4.pth"}},
         "4": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["3", 0], "image": ["2", 0]}},
         "5": {"class_type": "ImageScale", "inputs": {"image": ["4", 0], "upscale_method": "lanczos", "width": 1920, "height": 1088, "crop": "center"}},
         "6": {"class_type": "CreateVideo", "inputs": {"images": ["5", 0], "fps": 24.0}},
         "7": {"class_type": "SaveVideo", "inputs": {"video": ["6", 0], "filename_prefix": f"{folder}/shot_{s:02d}",
                                                     "format": "auto", "format.codec": "auto", "codec": "auto"}}}
    return run_job(g, f"放大 第 {s:02d} 段（{tag}）", first_limit=1800, step_limit=1800, job_limit=40 * 60)


# ---------- 疊回 ----------
def overlay(src, ops, out):
    D = dur(src)
    inputs, fc, cur = ["-i", src], [], "0:v"
    for k, op in enumerate(ops):
        a, b = op["start"], D if op["end"] is None else op["end"]
        nxt = f"v{k}"
        if "crop" in op:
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
    global LOG, DRY, API
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("--config", default="mv.json")
    ap.add_argument("--stages", default="hq,lip,up,fix,cut")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--api", default=API)
    ap.add_argument("--version", default="", help="成品檔名後綴，例如 v2 → 歌名_MV_v2.mp4")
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
    fixes = {int(k): v for k, v in cfg.get("fixes", {}).items()}
    sec = lambda s: max(cfg.get("clip_seconds", 10), round(shots[s].get("duration", 0) + 0.3, 1))
    tpl = json.load(open(os.path.join(HERE, "templates", "MiniMaxH3_api.json"), encoding="utf-8"))
    gpu = any(x in stages for x in ("draft", "hq", "lip", "up", "fix"))
    log(f"=== run_mv {os.path.basename(P)}：{','.join(stages)}{'（dry-run）' if DRY else ''} ===")
    if gpu and not DRY:
        wait_idle()

    if "draft" in stages:
        for s in ALL:
            if not newest(F["draft"], s):
                run_job(h3_graph(tpl, s, shots[s]["prompt"], F["draft"], 0.3, sec(s)), f"草稿 0.3 第 {s:02d} 段")

    if "hq" in stages:
        for s in HQ:
            if not newest(F["hq"], s):
                run_job(h3_graph(tpl, s, shots[s]["prompt"], F["hq"], 0.6, sec(s)), f"正式 0.6 第 {s:02d} 段", step_limit=480)

    if "lip" in stages and LIP:
        todo = [s for s in LIP if newest(F["hq"], s) and not newest(F["hq_lip"], s)]
        if todo and not DRY:
            r = subprocess.run([sys.executable, os.path.join(HERE, "build_lipsync_workflow.py"), P, "--shots", ",".join(map(str, todo)),
                                "--clips", os.path.join(OUT, F["hq"])], cwd=HERE, env=ENV, capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
            log(f"產生對嘴工作流程：exit {r.returncode}")
            if r.returncode == 0:
                la = json.load(open(os.path.join(P, "lipsync_api.json"), encoding="utf-8"))
                node = next(k for k, v in la.items() if v["class_type"] == "PrimitiveInt" and "lip_no" in v.get("_meta", {}).get("title", ""))
                for k, s in enumerate(todo, 1):
                    g = json.loads(json.dumps(la)); g[node]["inputs"]["value"] = k
                    run_job(g, f"對嘴 第 {s:02d} 段", step_limit=480)
        elif todo:
            log(f"[dry-run] 對嘴 {todo}")

    if "up" in stages:
        for s in HQ:
            if not newest(F["final"], s) and newest(F["hq"], s):
                upscale(s, newest(F["hq"], s), F["final"], f"{name}_{s:02d}")
        for s in LIP:
            if not newest(F["final_lip"], s) and newest(F["hq_lip"], s):
                upscale(s, newest(F["hq_lip"], s), F["final_lip"], f"{name}_lip_{s:02d}")

    notes = {s: "0.6＋放大" for s in ALL if newest(F["final"], s)}
    notes.update({int(k): v for k, v in cfg.get("notes", {}).items()})
    clips, clips_lip = F["final"], F["final_lip"]

    if "fix" in stages and fixes:
        for s, ops in sorted(fixes.items()):  # 1) 生成並放大每個插入片段
            for op in ops:
                if "crop" in op:
                    continue
                key = op["key"]; raw, up = F["fix_raw"].format(key=key), F["fix_up"].format(key=key)
                if newest(up, s):
                    continue
                if not newest(raw, s):
                    first = os.path.join(P, op["first"]) if op.get("first") else None
                    last = os.path.join(P, op["last"]) if op.get("last") else first
                    run_job(h3_graph(tpl, s, op["prompt"], raw, 0.6, sec(s), first, last, tag=f"{name}_{key}"),
                            f"修正 {key}（第 {s:02d} 段）", step_limit=480)
                if newest(raw, s):
                    upscale(s, newest(raw, s), up, f"{name}_fix_{key}")
        for src_dir, dst_dir in ((F["final"], F["out"]), (F["final_lip"], F["out_lip"])):  # 2) 複製一份成品資料夾
            if os.path.isdir(os.path.join(OUT, src_dir)) and not DRY:
                os.makedirs(os.path.join(OUT, dst_dir), exist_ok=True)
                for s in ALL:
                    f = newest(src_dir, s)
                    if f:
                        shutil.copy(f, os.path.join(OUT, dst_dir, f"shot_{s:02d}_00001_.mp4"))
        for s, ops in sorted(fixes.items()):  # 3) 疊回（對嘴段落疊在對嘴版上）
            base_dir = cfg.get("fix_base", {}).get(str(s)) or (F["final_lip"] if s in LIP else F["final"])
            dst_dir = F["out_lip"] if s in LIP else F["out"]
            base = newest(base_dir, s)
            if not base:
                log(f"第 {s:02d} 段沒有放大後的底片，跳過修正"); continue
            cs = cuts(base)
            real = []
            for op in ops:
                sn = (lambda x: snap(x, cs)) if op.get("snap", True) else (lambda x: x)
                o = dict(op, start=sn(op.get("start", 0)), end=sn(op.get("end")))
                if "crop" not in op:
                    o["clip"] = newest(F["fix_up"].format(key=op["key"]), s)
                    if not o["clip"]:
                        log(f"修正 {op['key']} 沒有成品，跳過"); continue
                real.append(o)
            if real and not DRY:
                overlay(base, real, os.path.join(OUT, dst_dir, f"shot_{s:02d}_00001_.mp4"))
            log(f"第 {s:02d} 段疊回：" + "、".join(f"{o.get('key', 'crop')} {o['start']:.3f}–{'尾' if o['end'] is None else format(o['end'], '.3f')}" for o in real))
            notes[s] = cfg.get("notes", {}).get(str(s), "修正")
        clips, clips_lip = F["out"], F["out_lip"]
    elif "cut" in stages and os.path.isdir(os.path.join(OUT, F["out"])) and fixes:
        clips, clips_lip = F["out"], F["out_lip"]

    if "draft" in stages:  # 草稿階段剪的是草稿
        clips, LIP = F["draft"], []

    if "cut" in stages:
        song = os.path.basename(P.rstrip("\\/")).split("_")[0]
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
