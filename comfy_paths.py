"""找 ComfyUI 的 input / output 資料夾。
順序：環境變數 COMFYUI_OUTPUT / COMFYUI_INPUT → Comfy Desktop 設定（installations.json 的 outputDir / inputDir）
→ ~/Documents/ComfyUI/output（舊版預設）。輸出資料夾搬到別的磁碟也不用改程式。
"""
import json, os


def _desktop(key):
    f = os.path.join(os.environ.get("APPDATA", ""), "Comfy Desktop", "installations.json")
    try:
        for inst in json.load(open(f, encoding="utf-8")):
            if inst.get(key) and inst.get("sourceId") != "cloud":
                return inst[key]
    except Exception:
        pass
    return None


def comfy_output():
    return os.environ.get("COMFYUI_OUTPUT") or _desktop("outputDir") or \
        os.path.expanduser(os.path.join("~", "Documents", "ComfyUI", "output"))


def comfy_input():
    return os.environ.get("COMFYUI_INPUT") or _desktop("inputDir") or \
        os.path.expanduser(os.path.join("~", "Documents", "ComfyUI", "input"))
