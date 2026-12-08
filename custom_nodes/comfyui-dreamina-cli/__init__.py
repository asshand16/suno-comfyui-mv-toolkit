"""
ComfyUI custom node: generate videos with your own Dreamina account through the
official `dreamina-canvas` CLI (installed separately and signed in with `auth login`).

Safety design
- Default run mode is quote-only: it saves the node to your Dreamina canvas and
  reports the credit estimate, but never starts generation.
- In generate mode, the job stops before running if the estimate exceeds
  `credit_ceiling`.
- Every job is recorded in state/jobs.json keyed by its inputs. Re-running the
  same inputs reuses the downloaded video, or resumes waiting on the original
  submission, instead of paying again.
"""

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid

import numpy as np
import torch
from PIL import Image

import folder_paths
import comfy.model_management as mm

try:
    from comfy_execution.graph_utils import ExecutionBlocker
except Exception:  # older ComfyUI
    ExecutionBlocker = None

NODE_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_DIR = os.path.join(NODE_DIR, "state")
STATE_FILE = os.path.join(STATE_DIR, "jobs.json")

MODELS = [
    "seedance_2.5_draft",
    "seedance_2.5_flash",
    "seedance_2.5",
    "seedance_2.0_fast",
    "seedance_2.0_mini",
    "seedance_2.0",
]
# first_last_frame limits per `dreamina-canvas model list --type video` (CLI 1.3.0)
MODEL_LIMITS = {
    "seedance_2.5_draft": (["480p"], 4, 30),
    "seedance_2.5_flash": (["480p", "720p"], 4, 30),
    "seedance_2.5": (["480p", "720p", "1080p"], 4, 30),
    "seedance_2.0_fast": (["720p"], 4, 15),
    "seedance_2.0_mini": (["720p"], 4, 15),
    "seedance_2.0": (["720p", "1080p"], 4, 15),
}
# m2v (multi-reference) limits: resolutions, min s, max s, max images
M2V_LIMITS = {
    "seedance_2.5_draft": (["480p"], 4, 30, 30),
    "seedance_2.5_flash": (["480p", "720p"], 4, 30, 10),
    "seedance_2.5": (["480p", "720p", "1080p"], 4, 30, 30),
    "seedance_2.0_fast": (["720p"], 4, 15, 9),
    "seedance_2.0_mini": (["720p"], 4, 15, 9),
    "seedance_2.0": (["720p", "1080p"], 4, 15, 9),
}
MAX_REFS = 6
RATIOS = ["9:16", "16:9", "1:1", "3:4", "4:3", "21:9"]
RESOLUTIONS = ["480p", "720p", "1080p"]
RUN_MODES = ["quote_only 只報價", "generate 生成"]


# ---------------------------------------------------------------- CLI helpers

def _cli_path():
    env = os.environ.get("DREAMINA_CANVAS_BIN")
    if env and os.path.isfile(env):
        return env
    found = shutil.which("dreamina-canvas")
    if found:
        return found
    guess = os.path.join(os.path.expanduser("~"), "bin", "dreamina-canvas.exe")
    if os.path.isfile(guess):
        return guess
    raise RuntimeError(
        "找不到 dreamina-canvas CLI。請先安裝並登入，或設定環境變數 DREAMINA_CANVAS_BIN 指向 dreamina-canvas.exe。"
    )


class CliError(RuntimeError):
    def __init__(self, msg, code=None, payload=None):
        super().__init__(msg)
        self.code = code
        self.payload = payload or {}


def _run_cli(args, timeout=None):
    cmd = [_cli_path(), "--format", "json", "--non-interactive"] + args
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.run(
        cmd,
        capture_output=True,
        timeout=timeout,
        creationflags=flags,
    )
    out = proc.stdout.decode("utf-8", errors="replace").strip()
    err = proc.stderr.decode("utf-8", errors="replace").strip()
    payload = None
    start = out.find("{")
    if start >= 0:
        try:
            payload, _ = json.JSONDecoder().raw_decode(out[start:])
        except ValueError:
            payload = None
    if payload is None:
        raise CliError(
            f"dreamina-canvas {' '.join(args[:2])} 沒有回傳 JSON（exit {proc.returncode}）：{(out or err)[:500]}",
            proc.returncode,
        )
    if not payload.get("ok"):
        e = payload.get("error", {}) or {}
        details = "; ".join(d.get("detail", "") for d in e.get("diagnostics", []) or [])
        raise CliError(
            f"dreamina-canvas {' '.join(args[:2])} 失敗（exit {proc.returncode}, code {e.get('code')}）：{e.get('message')} {details}".strip(),
            proc.returncode,
            payload,
        )
    payload["_exit"] = proc.returncode
    return payload


# ---------------------------------------------------------------- state

def _load_state():
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, ValueError):
        return {}


def _save_entry(key, entry):
    os.makedirs(STATE_DIR, exist_ok=True)
    state = _load_state()
    state[key] = entry
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp, STATE_FILE)


DEFAULT_CANVAS_NAME = "ComfyUI 生成"


def _default_canvas():
    """Blank project_id -> a dedicated canvas named DEFAULT_CANVAS_NAME (found by exact name, else created).

    The CLI's "current canvas" selection is not shared with the ComfyUI process, so it is not used here.
    """
    cached = _load_state().get("_defaultCanvas")
    if cached:
        return cached
    for item in ((_run_cli(["canvas", "ls"]).get("data") or {}).get("items") or []):
        if item.get("name") == DEFAULT_CANVAS_NAME:
            _save_entry("_defaultCanvas", item["projectId"])
            return item["projectId"]
    created = _run_cli(["canvas", "create", DEFAULT_CANVAS_NAME, "--project-id", str(uuid.uuid4())])
    pid = ((created.get("data") or {}).get("project") or {}).get("projectId")
    if not pid:
        raise RuntimeError(f"無法建立預設畫布：{json.dumps(created, ensure_ascii=False)[:300]}")
    _save_entry("_defaultCanvas", pid)
    return pid


# ---------------------------------------------------------------- media helpers

MAX_SIDE = 2560  # large uploads can register without dimensions, which the service then rejects


def _image_to_png_bytes(image):
    """Encode the first image of the batch as a high-quality JPEG (name kept for compatibility)."""
    arr = image[0].detach().cpu().numpy()
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    im = Image.fromarray(arr).convert("RGB")
    if max(im.size) > MAX_SIDE:
        scale = MAX_SIDE / max(im.size)
        im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _upload_image(path, project_id, name):
    up = _run_cli(["resource", "upload", "--file", path, "--project-id", project_id, "--name", name])
    rid = up["data"]["resourceId"]
    for _ in range(10):
        got = _run_cli(["resource", "get", rid, "--project-id", project_id])
        img = (got.get("data") or {}).get("image") or {}
        if img.get("width") and img.get("height"):
            return rid
        time.sleep(2)
    raise RuntimeError(f"上傳的圖片沒有被辨識出尺寸（resource {rid}），請換一張較小的圖片再試。")


def _decode_video(path):
    import av

    frames = []
    fps = 24.0
    with av.open(path) as c:
        vs = c.streams.video[0]
        if vs.average_rate:
            fps = float(vs.average_rate)
        for fr in c.decode(video=0):
            frames.append(np.asarray(fr.to_image().convert("RGB"), dtype=np.float32) / 255.0)
    if not frames:
        raise RuntimeError(f"影片沒有可讀取的畫面：{path}")
    images = torch.from_numpy(np.stack(frames))

    audio = None
    with av.open(path) as c:
        if c.streams.audio:
            ast = c.streams.audio[0]
            rate = ast.codec_context.sample_rate or 44100
            resampler = av.AudioResampler(format="fltp", layout="stereo", rate=rate)
            chunks = []
            for fr in c.decode(audio=0):
                for rf in resampler.resample(fr):
                    chunks.append(rf.to_ndarray())
            for rf in resampler.resample(None):
                chunks.append(rf.to_ndarray())
            if chunks:
                wav = torch.from_numpy(np.concatenate(chunks, axis=1).astype(np.float32)).unsqueeze(0)
                audio = {"waveform": wav, "sample_rate": int(rate)}
    if audio is None:
        audio = {"waveform": torch.zeros((1, 2, 1)), "sample_rate": 44100}
    return images, audio, fps


REF_TOKEN = re.compile(r"\[圖(\d+)\]|@圖(\d+)")


def _bind_ref_tokens(prompt, rids):
    """Replace [圖1] / @圖1 with {{res:<id>}}; refs never mentioned are listed at the end."""
    used = set()

    def sub(m):
        n = int(m.group(1) or m.group(2))
        if not 1 <= n <= len(rids):
            raise ValueError(f"提示詞用了 圖{n}，但只接了 {len(rids)} 張參考圖")
        used.add(n)
        return "{{res:%s}}" % rids[n - 1]

    out = REF_TOKEN.sub(sub, prompt.replace("{{", "\\{{"))
    rest = [f"圖{i + 1} {{{{res:{rids[i]}}}}}" for i in range(len(rids)) if (i + 1) not in used]
    if rest:
        out += "\n參考圖：" + "，".join(rest)
    return out


# ---------------------------------------------------------------- node

class DreaminaVideoGenerate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "first_frame": ("IMAGE", {"tooltip": "首幀圖片（只取 batch 的第一張）"}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "model": (MODELS, {"default": "seedance_2.5_draft"}),
                "ratio": (RATIOS, {"default": "9:16"}),
                "resolution": (RESOLUTIONS, {"default": "480p", "tooltip": "草稿模型只支援 480p；實際可用值以 CLI 為準"}),
                "duration": ("INT", {"default": 5, "min": 4, "max": 30, "step": 1, "tooltip": "秒；各模型上限不同，由 CLI 驗證"}),
                "credit_ceiling": ("INT", {"default": 150, "min": 0, "max": 100000, "step": 1,
                                           "tooltip": "這一段最多願意花的點數；報價超過就不生成"}),
                "run_mode": (RUN_MODES, {"default": RUN_MODES[0],
                                         "tooltip": "只報價：存到畫布並估價，不扣點。生成：在上限內才會真的扣點生成"}),
            },
            "optional": {
                "last_frame": ("IMAGE", {"tooltip": "尾幀圖片（可不接）"}),
                "project_id": ("STRING", {"default": "", "tooltip": "Dreamina 畫布 ID；留空 = 目前選定的畫布"}),
                "title": ("STRING", {"default": "", "tooltip": "畫布上的節點名稱"}),
                "timeout_minutes": ("INT", {"default": 20, "min": 1, "max": 120}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT", "STRING", "STRING")
    RETURN_NAMES = ("images", "audio", "fps", "video_path", "info")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "Dreamina"

    def run(self, first_frame, prompt, model, ratio, resolution, duration, credit_ceiling, run_mode,
            last_frame=None, project_id="", title="", timeout_minutes=20):
        if not prompt.strip():
            raise ValueError("prompt 不能是空的")
        generate = run_mode.startswith("generate")
        res_ok, dmin, dmax = MODEL_LIMITS.get(model, (RESOLUTIONS, 4, 30))
        if resolution not in res_ok:
            raise ValueError(f"{model} 不支援 {resolution}，請改成：{' / '.join(res_ok)}")
        if not (dmin <= duration <= dmax):
            raise ValueError(f"{model} 的秒數範圍是 {dmin}–{dmax} 秒，目前設定 {duration} 秒")

        pngs = [_image_to_png_bytes(first_frame)]
        if last_frame is not None:
            pngs.append(_image_to_png_bytes(last_frame))
        return self._pipeline(pngs, "first_last_frame", prompt, model, ratio, resolution, duration,
                              credit_ceiling, generate, project_id, title, timeout_minutes)

    def _pipeline(self, pngs, mode, prompt, model, ratio, resolution, duration, credit_ceiling,
                  generate, project_id, title, timeout_minutes):
        project_id = project_id.strip() or _default_canvas()

        h = hashlib.sha256()
        parts = [project_id, model, ratio, resolution, str(duration), prompt]
        if mode != "first_last_frame":  # keep first/last-frame keys identical to earlier versions
            parts.insert(0, mode)
        for part in parts:
            h.update(part.encode("utf-8") + b"\0")
        for data in pngs:
            h.update(hashlib.sha256(data).digest())
        key = h.hexdigest()[:24]

        entry = _load_state().get(key, {})
        entry.update({"projectId": project_id, "model": model, "ratio": ratio,
                      "resolution": resolution, "duration": duration, "title": title})

        # 1) already downloaded -> reuse, no CLI calls, no credits
        if entry.get("videoPath") and os.path.isfile(entry["videoPath"]):
            images, audio, fps = _decode_video(entry["videoPath"])
            info = f"沿用先前生成的影片（未扣點）\n{entry['videoPath']}"
            return self._result(images, audio, fps, entry["videoPath"], info)

        # 2) create the canvas node once
        if not entry.get("nodeId"):
            names = ["first", "last"] if mode == "first_last_frame" else [f"ref{i + 1}" for i in range(len(pngs))]
            rids = []
            with tempfile.TemporaryDirectory() as td:
                for name, data in zip(names, pngs):
                    p = os.path.join(td, f"comfy_{key}_{name}.jpg")
                    with open(p, "wb") as f:
                        f.write(data)
                    rids.append(_upload_image(p, project_id, f"comfy_{key}_{name}"))
            refs = ["res:" + r for r in rids]
            final_prompt = prompt if mode == "first_last_frame" else _bind_ref_tokens(prompt, rids)
            args = ["node", "create", "video", "--project-id", project_id, "--model", model,
                    "--mode", mode, "--ratio", ratio, "--resolution", resolution,
                    "--duration", str(duration), "--prompt", final_prompt]
            for r in refs:
                args += ["--ref", r]
            if title.strip():
                args += ["--title", title.strip()]
            created = _run_cli(args)
            entry["nodeId"] = created["data"]["node"]["nodeId"]
            _save_entry(key, entry)

        node_id = entry["nodeId"]
        web = f"https://dreamina.capcut.com/ai-tool/ai-canvas/{project_id}"

        # 3) resume a submission that was already sent
        if entry.get("submitId"):
            return self._wait_and_fetch(key, entry, timeout_minutes, web)

        # 4) quote
        q = _run_cli(["node", "quote", "--project-id", project_id, "--node-id", node_id])
        items = (q.get("data") or {}).get("items") or []
        if items and items[0].get("error"):
            e = items[0]["error"]
            details = "; ".join(d.get("detail", "") for d in e.get("diagnostics", []) or [])
            entry.pop("nodeId", None)  # rebuild the canvas node next time
            _save_entry(key, entry)
            raise RuntimeError(f"Dreamina 無法報價（未扣點）：{e.get('message')} {details}")
        credits = items[0].get("maxCredits") if items else (q.get("data") or {}).get("totalMaxCredits")
        entry["quotedCredits"] = credits
        _save_entry(key, entry)
        quote_line = f"報價：最多 {credits} 點（上限設定 {credit_ceiling} 點）｜模型 {model} {resolution} {duration}s {ratio}"

        if not generate:
            info = f"只報價，未生成、未扣點。\n{quote_line}\n畫布節點：{node_id}\n{web}"
            print(f"[Dreamina] {info}")
            return self._blocked(info)

        if credits is None or int(credits) > int(credit_ceiling):
            raise RuntimeError(f"報價超過上限，已停止，未扣點。\n{quote_line}")

        # 5) approve within ceiling and run with a stable submit id
        conf = _run_cli(["node", "confirm", "--project-id", project_id, "--node-id", node_id,
                         "--credit-ceiling", str(int(credit_ceiling))])
        token = (conf.get("data") or {}).get("creditConfirmationToken")
        if not token:
            raise RuntimeError("沒有取得點數確認，已停止，未扣點。")
        entry["submitId"] = str(uuid.uuid4())
        _save_entry(key, entry)  # persist before sending so a retry never double-submits
        _run_cli(["node", "run", "--project-id", project_id, "--credit-token", token,
                  "--node-id", node_id, "--submit-id", entry["submitId"]])
        print(f"[Dreamina] 已送出生成：node {node_id} submit {entry['submitId']}（{quote_line}）")
        return self._wait_and_fetch(key, entry, timeout_minutes, web)

    # ------------------------------------------------------------ internals

    def _wait_and_fetch(self, key, entry, timeout_minutes, web):
        project_id, sid = entry["projectId"], entry["submitId"]
        deadline = time.time() + timeout_minutes * 60
        state, resources = None, []
        while True:
            mm.throw_exception_if_processing_interrupted()
            try:
                res = _run_cli(["operation", "wait", sid, "--project-id", project_id,
                                "--timeout", "30s", "--interval", "5s"], timeout=120)
                data = res.get("data") or {}
            except CliError as e:
                if e.code == 20:  # still running
                    data = ((e.payload or {}).get("data")) or {}
                else:
                    raise RuntimeError(f"查詢生成狀態失敗（submit {sid} 已保留，重新執行會接續等待）：{e}")
            state = (data.get("state") or "").lower()
            resources = data.get("resources") or []
            if state == "succeeded":
                break
            if any(s in state for s in ("fail", "cancel", "reject", "block")):
                entry.pop("submitId", None)
                entry["lastFailure"] = data
                _save_entry(key, entry)
                raise RuntimeError(f"Dreamina 生成失敗（state={state}）。細節：{json.dumps(data, ensure_ascii=False)[:800]}")
            if time.time() > deadline:
                raise RuntimeError(f"等待逾時，生成可能還在進行。submit {sid} 已保留，稍後重新執行會接續等待，不會重複扣點。\n{web}")

        rid = next((r.get("resourceId") for r in resources if (r.get("state") or "succeeded") == "succeeded"), None)
        if not rid:
            raise RuntimeError(f"生成成功但沒有拿到影片資源：{resources}")
        out_dir = os.path.join(folder_paths.get_output_directory(), "dreamina")
        os.makedirs(out_dir, exist_ok=True)
        safe_title = "".join(ch for ch in (entry.get("title") or "") if ch not in '\\/:*?"<>|').strip()
        fname = f"{safe_title + '_' if safe_title else ''}{rid[:8]}.mp4"
        path = os.path.join(out_dir, fname)
        _run_cli(["resource", "download", rid, "--project-id", project_id, "-o", path], timeout=600)
        entry.update({"resourceId": rid, "videoPath": path})
        _save_entry(key, entry)

        images, audio, fps = _decode_video(path)
        info = (f"生成完成：{images.shape[0]} 格 {images.shape[2]}x{images.shape[1]} @ {fps:.2f}fps"
                f"｜報價 {entry.get('quotedCredits')} 點\n{path}\n{web}")
        return self._result(images, audio, fps, path, info)

    @staticmethod
    def _result(images, audio, fps, path, info):
        return {"ui": {"text": [info]}, "result": (images, audio, float(fps), path, info)}

    @staticmethod
    def _blocked(info):
        if ExecutionBlocker is None:
            raise RuntimeError(info)
        b = ExecutionBlocker(None)
        return {"ui": {"text": [info]}, "result": (b, b, b, b, info)}


class DreaminaVideoGenerateRefs(DreaminaVideoGenerate):
    """Multi-reference (m2v): the images are references, not the first frame.
    In the prompt, write [圖1] / [圖2] ... (or @圖1) where each reference should be used."""

    @classmethod
    def INPUT_TYPES(cls):
        opt = {f"ref_{i}": ("IMAGE", {"tooltip": f"參考圖 {i}；提示詞裡寫 [圖{i}]"}) for i in range(2, MAX_REFS + 1)}
        opt.update({
            "project_id": ("STRING", {"default": "", "tooltip": "Dreamina 畫布 ID；留空 = 「ComfyUI 生成」畫布"}),
            "title": ("STRING", {"default": "", "tooltip": "畫布上的節點名稱"}),
            "timeout_minutes": ("INT", {"default": 20, "min": 1, "max": 120}),
        })
        return {
            "required": {
                "ref_1": ("IMAGE", {"tooltip": "參考圖 1；提示詞裡寫 [圖1]"}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "model": (MODELS, {"default": "seedance_2.5_draft"}),
                "ratio": (RATIOS, {"default": "9:16"}),
                "resolution": (RESOLUTIONS, {"default": "480p"}),
                "duration": ("INT", {"default": 5, "min": 4, "max": 30, "step": 1}),
                "credit_ceiling": ("INT", {"default": 150, "min": 0, "max": 100000, "step": 1,
                                           "tooltip": "這一段最多願意花的點數；報價超過就不生成"}),
                "run_mode": (RUN_MODES, {"default": RUN_MODES[0]}),
            },
            "optional": opt,
        }

    def run(self, ref_1, prompt, model, ratio, resolution, duration, credit_ceiling, run_mode,
            project_id="", title="", timeout_minutes=20, **refs):
        if not prompt.strip():
            raise ValueError("prompt 不能是空的")
        res_ok, dmin, dmax, max_img = M2V_LIMITS.get(model, (RESOLUTIONS, 4, 30, MAX_REFS))
        if resolution not in res_ok:
            raise ValueError(f"{model} 不支援 {resolution}，請改成：{' / '.join(res_ok)}")
        if not (dmin <= duration <= dmax):
            raise ValueError(f"{model} 的秒數範圍是 {dmin}–{dmax} 秒，目前設定 {duration} 秒")
        images = [ref_1] + [refs[f"ref_{i}"] for i in range(2, MAX_REFS + 1) if refs.get(f"ref_{i}") is not None]
        if len(images) > max_img:
            raise ValueError(f"{model} 最多 {max_img} 張參考圖，目前接了 {len(images)} 張")
        pngs = [_image_to_png_bytes(im) for im in images]
        return self._pipeline(pngs, "m2v", prompt, model, ratio, resolution, duration, credit_ceiling,
                              run_mode.startswith("generate"), project_id, title, timeout_minutes)


IMAGE_MODELS = ["seedream_5.5", "seedream_5.0_flash", "seedream_4.7", "seedream_4.5", "nano_banana_2.1", "gpt_image_2"]
IMAGE_RES = ["1K", "1.5K", "2K", "4K"]


class DreaminaImageGenerate:
    """Seedream (and other Dreamina image models): cast sheets and storyboard frames.
    Connect up to 6 reference images; in the prompt write [圖1] / [圖2] ... where each is used.
    With no reference image it runs text-to-image. `count` gives several candidates in one batch."""

    @classmethod
    def INPUT_TYPES(cls):
        opt = {f"ref_{i}": ("IMAGE", {"tooltip": f"參考圖 {i}；提示詞裡寫 [圖{i}]"}) for i in range(1, MAX_REFS + 1)}
        opt.update({
            "project_id": ("STRING", {"default": "", "tooltip": "Dreamina 畫布 ID；留空 = 「ComfyUI 生成」畫布"}),
            "title": ("STRING", {"default": "", "tooltip": "畫布上的節點名稱"}),
            "timeout_minutes": ("INT", {"default": 10, "min": 1, "max": 60}),
        })
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "model": (IMAGE_MODELS, {"default": "seedream_5.5"}),
                "ratio": (RATIOS, {"default": "4:3"}),
                "resolution": (IMAGE_RES, {"default": "2K", "tooltip": "各模型可用的解析度不同，由 CLI 驗證"}),
                "count": ("INT", {"default": 2, "min": 1, "max": 4, "tooltip": "一次出幾張候選"}),
                "credit_ceiling": ("INT", {"default": 30, "min": 0, "max": 100000, "step": 1,
                                           "tooltip": "這一次最多願意花的點數；報價超過就不生成"}),
                "run_mode": (RUN_MODES, {"default": RUN_MODES[0]}),
            },
            "optional": opt,
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "info")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "Dreamina"

    def run(self, prompt, model, ratio, resolution, count, credit_ceiling, run_mode,
            project_id="", title="", timeout_minutes=10, **refs):
        if not prompt.strip():
            raise ValueError("prompt 不能是空的")
        generate = run_mode.startswith("generate")
        images = [refs[f"ref_{i}"] for i in range(1, MAX_REFS + 1) if refs.get(f"ref_{i}") is not None]
        pngs = [_image_to_png_bytes(im) for im in images]
        mode = "i2i" if pngs else "t2i"
        project_id = project_id.strip() or _default_canvas()

        h = hashlib.sha256()
        for part in ["image", project_id, model, ratio, resolution, str(count), prompt]:
            h.update(part.encode("utf-8") + b"\0")
        for data in pngs:
            h.update(hashlib.sha256(data).digest())
        key = h.hexdigest()[:24]
        entry = _load_state().get(key, {})
        entry.update({"projectId": project_id, "model": model, "title": title, "kind": "image"})
        web = f"https://dreamina.capcut.com/ai-tool/ai-canvas/{project_id}"

        # 1) already downloaded -> reuse
        paths = entry.get("imagePaths") or []
        if paths and all(os.path.isfile(p) for p in paths):
            info = "沿用先前生成的圖片（未扣點）\n" + "\n".join(paths)
            return {"ui": {"text": [info]}, "result": (_load_images(paths), info)}

        # 2) create the canvas node once
        if not entry.get("nodeId"):
            rids = []
            with tempfile.TemporaryDirectory() as td:
                for i, data in enumerate(pngs):
                    p = os.path.join(td, f"comfy_{key}_ref{i + 1}.jpg")
                    with open(p, "wb") as f:
                        f.write(data)
                    rids.append(_upload_image(p, project_id, f"comfy_{key}_ref{i + 1}"))
            final_prompt = _bind_ref_tokens(prompt, rids) if rids else prompt
            args = ["node", "create", "image", "--project-id", project_id, "--model", model, "--mode", mode,
                    "--ratio", ratio, "--resolution", resolution, "--count", str(count), "--prompt", final_prompt,
                    "--title", title.strip() or "ComfyUI image"]
            for r in rids:
                args += ["--ref", "res:" + r]
            created = _run_cli(args)
            entry["nodeId"] = created["data"]["node"]["nodeId"]
            _save_entry(key, entry)
        node_id = entry["nodeId"]

        if not entry.get("submitId"):
            q = _run_cli(["node", "quote", "--project-id", project_id, "--node-id", node_id])
            items = (q.get("data") or {}).get("items") or []
            if items and items[0].get("error"):
                e = items[0]["error"]
                entry.pop("nodeId", None)
                _save_entry(key, entry)
                raise RuntimeError(f"Dreamina 無法報價（未扣點）：{e.get('message')}")
            credits = items[0].get("maxCredits") if items else (q.get("data") or {}).get("totalMaxCredits")
            entry["quotedCredits"] = credits
            _save_entry(key, entry)
            quote_line = f"報價：最多 {credits} 點（上限設定 {credit_ceiling} 點）｜{model} {mode} {resolution} {ratio} ×{count}"
            if not generate:
                info = f"只報價，未生成、未扣點。\n{quote_line}\n畫布節點：{node_id}\n{web}"
                print(f"[Dreamina] {info}")
                if ExecutionBlocker is None:
                    raise RuntimeError(info)
                b = ExecutionBlocker(None)
                return {"ui": {"text": [info]}, "result": (b, info)}
            if credits is None or int(credits) > int(credit_ceiling):
                raise RuntimeError(f"報價超過上限，已停止，未扣點。\n{quote_line}")
            conf = _run_cli(["node", "confirm", "--project-id", project_id, "--node-id", node_id,
                             "--credit-ceiling", str(int(credit_ceiling))])
            token = (conf.get("data") or {}).get("creditConfirmationToken")
            if not token:
                raise RuntimeError("沒有取得點數確認，已停止，未扣點。")
            entry["submitId"] = str(uuid.uuid4())
            _save_entry(key, entry)
            _run_cli(["node", "run", "--project-id", project_id, "--credit-token", token,
                      "--node-id", node_id, "--submit-id", entry["submitId"]])
            print(f"[Dreamina] 已送出圖片生成：node {node_id}（{quote_line}）")

        sid = entry["submitId"]
        deadline = time.time() + timeout_minutes * 60
        while True:
            mm.throw_exception_if_processing_interrupted()
            try:
                data = (_run_cli(["operation", "wait", sid, "--project-id", project_id,
                                  "--timeout", "30s", "--interval", "5s"], timeout=120).get("data") or {})
            except CliError as e:
                if e.code != 20:
                    raise RuntimeError(f"查詢生成狀態失敗（submit {sid} 已保留，重新執行會接續等待）：{e}")
                data = ((e.payload or {}).get("data")) or {}
            state = (data.get("state") or "").lower()
            if state == "succeeded":
                break
            if any(s in state for s in ("fail", "cancel", "reject", "block")):
                entry.pop("submitId", None)
                _save_entry(key, entry)
                raise RuntimeError(f"Dreamina 生成失敗（state={state}）：{json.dumps(data, ensure_ascii=False)[:600]}")
            if time.time() > deadline:
                raise RuntimeError(f"等待逾時，submit {sid} 已保留，稍後重新執行會接續等待，不會重複扣點。\n{web}")
        rids = [r["resourceId"] for r in data.get("resources") or [] if (r.get("state") or "succeeded") == "succeeded"]
        if not rids:
            raise RuntimeError("生成成功但沒有拿到圖片")
        out_dir = os.path.join(folder_paths.get_output_directory(), "dreamina")
        os.makedirs(out_dir, exist_ok=True)
        safe = "".join(ch for ch in (title or "") if ch not in '\\/:*?"<>|').strip()
        paths = []
        for i, rid in enumerate(rids, 1):
            p = os.path.join(out_dir, f"{safe + '_' if safe else ''}{rid[:8]}_{i}.png")
            _run_cli(["resource", "download", rid, "--project-id", project_id, "-o", p], timeout=300)
            paths.append(p)
        entry["imagePaths"] = paths
        _save_entry(key, entry)
        info = f"生成完成：{len(paths)} 張｜報價 {entry.get('quotedCredits')} 點\n" + "\n".join(paths)
        return {"ui": {"text": [info]}, "result": (_load_images(paths), info)}


def _load_images(paths):
    ims = [Image.open(p).convert("RGB") for p in paths]
    w, h = ims[0].size
    arr = [np.asarray(im.resize((w, h), Image.LANCZOS) if im.size != (w, h) else im, dtype=np.float32) / 255.0 for im in ims]
    return torch.from_numpy(np.stack(arr))


class VideoUpscaleChunked:
    """Upscale video frames with a local upscale model (e.g. RealESRGAN_x4), a few frames at a time,
    resizing each chunk straight to the target size so a long clip never needs a 4x-sized tensor."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "upscale_model": ("UPSCALE_MODEL",),
                "images": ("IMAGE",),
                "target_long_side": ("INT", {"default": 1920, "min": 256, "max": 7680, "step": 2,
                                             "tooltip": "輸出長邊像素；9:16 填 1920 = 1080x1920"}),
                "chunk_size": ("INT", {"default": 8, "min": 1, "max": 128,
                                       "tooltip": "每批處理幾格；記憶體不夠就調小"}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "run"
    CATEGORY = "Dreamina"

    def run(self, upscale_model, images, target_long_side, chunk_size):
        import comfy.utils
        import torch.nn.functional as F

        n, h, w, _ = images.shape
        scale = target_long_side / max(h, w)
        out_h = max(2, int(round(h * scale / 2)) * 2)
        out_w = max(2, int(round(w * scale / 2)) * 2)

        device = mm.get_torch_device()
        mm.free_memory(mm.module_size(upscale_model.model) + 2 * 1024 ** 3, device)
        upscale_model.to(device)
        pbar = comfy.utils.ProgressBar(n)
        tile, overlap = 512, 32
        outs = []
        try:
            for i in range(0, n, chunk_size):
                mm.throw_exception_if_processing_interrupted()
                chunk = images[i:i + chunk_size].movedim(-1, -3).to(device)
                while True:
                    try:
                        up = comfy.utils.tiled_scale(chunk, lambda a: upscale_model(a), tile_x=tile, tile_y=tile,
                                                     overlap=overlap, upscale_amount=upscale_model.scale,
                                                     output_device=device)
                        break
                    except mm.OOM_EXCEPTION:
                        tile //= 2
                        if tile < 128:
                            raise
                up = F.interpolate(up, size=(out_h, out_w), mode="bicubic", antialias=True)
                outs.append(torch.clamp(up, 0, 1).movedim(-3, -1).cpu())
                pbar.update(chunk.shape[0])
        finally:
            upscale_model.to("cpu")
        return (torch.cat(outs, dim=0),)


NODE_CLASS_MAPPINGS = {
    "DreaminaImageGenerate": DreaminaImageGenerate,
    "DreaminaVideoGenerate": DreaminaVideoGenerate,
    "DreaminaVideoGenerateRefs": DreaminaVideoGenerateRefs,
    "VideoUpscaleChunked": VideoUpscaleChunked,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "DreaminaImageGenerate": "Dreamina 生圖片・定裝／分鏡 (CLI)",
    "DreaminaVideoGenerate": "Dreamina 生影片 (CLI)",
    "DreaminaVideoGenerateRefs": "Dreamina 生影片・多參考圖 (CLI)",
    "VideoUpscaleChunked": "影片放大（本地模型・分批）",
}
