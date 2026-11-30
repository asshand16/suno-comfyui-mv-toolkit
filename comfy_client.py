#!/usr/bin/env python3
"""送工作給 ComfyUI 並監看（run_mv.py、upscale_clips.py 共用）。

  from comfy_client import Comfy
  c = Comfy("http://127.0.0.1:8000", log=print)
  ok = c.run_job(graph, "第 03 段")

看門狗規則：
  - 送出前先等佇列空下來（一次只跑一個工作，不疊工作）
  - 排隊等待的時間不算；從這個工作真的開始執行才計時
  - 第一步太久（載入模型）、步與步之間太久、總時間太久 → 判定卡住
  - 卡住時只處理自己的工作：從佇列刪掉；正在跑的是它才中斷；再等 ComfyUI 空下來才回傳
沒裝 websocket-client 時看不到每一步的進度，只用總時間判斷。
"""
import json, os, time, urllib.request, uuid

UPSCALE_PREFER = ("RealESRGAN_x2plus.pth", "RealESRGAN_x2.pth", "RealESRGAN_x4.pth", "RealESRGAN_x4plus.pth")


class Comfy:
    def __init__(self, api="http://127.0.0.1:8000", log=print, dry=False):
        self.api, self.log, self.dry = api.rstrip("/"), log, dry

    def call(self, path, data=None, timeout=30):
        req = urllib.request.Request(self.api + path, data=json.dumps(data).encode() if data is not None else None,
                                     headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=timeout).read() or b"{}")

    def queue(self):
        q = self.call("/queue")
        return [it[1] for it in q["queue_running"]], [it[1] for it in q["queue_pending"]]

    def wait_idle(self, max_min=None, every=60):
        """等佇列空下來；max_min 到了還沒空就回傳 False（None＝一直等）。"""
        t0, said = time.time(), False
        while max_min is None or time.time() - t0 < max_min * 60:
            try:
                running, pending = self.queue()
                if not running and not pending:
                    return True
                msg = "ComfyUI 還有工作在跑，等它跑完"
            except Exception:
                msg = "連不到 ComfyUI，等一下再試"
            if not said:
                self.log(msg); said = True
            time.sleep(every)
        return False

    def run_job(self, prompt, name, first_limit=1500, step_limit=600, job_limit=75 * 60, wait_before=True):
        """送一個工作並監看，成功回傳 True。"""
        if self.dry:
            self.log(f"[dry-run] {name}"); return True
        if wait_before and not self.wait_idle(max_min=180):
            self.log(f"{name}：ComfyUI 三小時都沒空下來，跳過"); return False
        try:
            import websocket
        except ImportError:
            websocket = None
        cid = "mv-" + uuid.uuid4().hex[:12]
        ws = None
        if websocket:
            try:
                ws = websocket.create_connection(self.api.replace("http", "ws", 1) + f"/ws?clientId={cid}", timeout=10)
            except Exception:
                ws = None
        pid = self.call("/prompt", {"prompt": prompt, "client_id": cid})["prompt_id"]
        sent = time.time(); started = None; last = time.time(); steps = 0
        while True:
            if ws:
                try:
                    m = ws.recv()
                    if isinstance(m, str):
                        d = json.loads(m)
                        if d.get("data", {}).get("prompt_id", pid) == pid and d["type"] in ("execution_start", "executing", "progress", "executed"):
                            last = time.time()
                            if d["type"] == "progress":
                                steps = d["data"]["value"]
                except Exception as e:
                    if not type(e).__name__.endswith("TimeoutException"):
                        ws = None
            else:
                time.sleep(10)
            h = self.call(f"/history/{pid}").get(pid)
            if h:
                ok = h["status"].get("status_str") == "success"
                self.log(f"{name}：{'完成' if ok else '失敗'}（{time.time() - (started or sent):.0f} 秒）")
                if ws: ws.close()
                return ok
            now = time.time()
            try:
                running, pending = self.queue()
            except Exception:
                continue
            if pid in pending or (pid not in running and started is None):
                if now - sent > 180 * 60:  # 排了三小時都沒輪到
                    self._abort(pid, name, steps, now - sent, ws); return False
                last = now; continue
            if started is None:
                started = last = now
            lim = first_limit if steps == 0 else step_limit
            if (ws is not None and now - last > lim) or now - started > job_limit:
                self._abort(pid, name, steps, now - started, ws); return False

    def _abort(self, pid, name, steps, secs, ws):
        self.log(f"{name}：卡住（{steps} 步、{secs:.0f} 秒）→ 中斷這個工作、跳過")
        try:
            self.call("/queue", {"delete": [pid]})
            running, _ = self.queue()
            if pid in running:
                self.call("/interrupt", {"prompt_id": pid})
        except Exception:
            pass
        if ws: ws.close()
        if not self.wait_idle(max_min=120):
            self.log("ComfyUI 兩小時都沒空下來，可能需要重開")

    # ---------- 放大 ----------
    def upscale_models(self):
        try:
            info = self.call("/object_info/UpscaleModelLoader")
            spec = info["UpscaleModelLoader"]["input"]["required"]["model_name"]
            return list(spec[1]["options"]) if spec[0] == "COMBO" else list(spec[0])  # 新版是 ["COMBO", {options}]
        except Exception:
            return []

    def pick_upscale_model(self, want="auto"):
        """auto：有 2 倍模型就用 2 倍（1056×608 → 1920×1088 只需約 1.8 倍，4 倍模型多算很多），否則用 4 倍。"""
        if want != "auto":
            return want
        have = self.upscale_models()
        return next((m for m in UPSCALE_PREFER if m in have), "RealESRGAN_x4.pth")


def upscale_graph(video_file, prefix, model="RealESRGAN_x4.pth", width=1920, height=1088, fps=24.0):
    """LoadVideo → 拆畫面 → 模型放大 → lanczos 縮到指定尺寸（置中裁切）→ 接回聲音 → 存檔。"""
    return {"1": {"class_type": "LoadVideo", "inputs": {"file": video_file}},
            "2": {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}},
            "3": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": model}},
            "4": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["3", 0], "image": ["2", 0]}},
            "5": {"class_type": "ImageScale", "inputs": {"image": ["4", 0], "upscale_method": "lanczos",
                                                         "width": width, "height": height, "crop": "center"}},
            "6": {"class_type": "CreateVideo", "inputs": {"images": ["5", 0], "fps": fps}},  # 剪輯時用整首歌的音軌
            "7": {"class_type": "SaveVideo", "inputs": {"video": ["6", 0], "filename_prefix": prefix,
                                                        "format": "auto", "format.codec": "auto", "codec": "auto"}}}
