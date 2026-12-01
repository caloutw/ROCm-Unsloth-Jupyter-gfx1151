#!/usr/bin/env python3
"""
Unsloth Trainer Web 介面 (FastAPI)。
  1. 配置：上傳 / 編輯 / 存檔 datas/<名稱>/ 底下的 config.json、train.jsonl、chat_template.jinja、token_decoder.json
  2. 訓練：選配置 -> 啟動 train.py，即時看進度、loss、grad norm、學習率、記憶體；保留歷史紀錄
  3. 刪除配置
  4. 下載 Hugging Face 模型 (download.py)
同時間只允許一個訓練 (GPU 只有一張) 與一個下載。
"""
import os
import re
import sys
import json
import time
import shutil
import signal
import secrets
import threading
import subprocess
from datetime import datetime

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

APP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP_DIR)
from trainer_common import (ROOT, MODELS_DIR, DATAS_DIR, RUNS_DIR, SCHEDULERS, NAME_RE,  # noqa: E402
                           validate_config, model_path, open_permissions, open_parents)

TRAIN_SCRIPT = os.environ.get("TRAIN_SCRIPT") or os.path.join(APP_DIR, "train.py")
DOWNLOAD_SCRIPT = os.path.join(APP_DIR, "download.py")
PASSWORD = os.environ.get("password") or ""
PREVIEW_LINES = 30

for d in (MODELS_DIR, DATAS_DIR, RUNS_DIR):
    os.makedirs(d, exist_ok=True)

app = FastAPI(title="Unsloth Trainer")
LOCK = threading.Lock()
STATE = {"train": None, "download": None}   # 目前執行中的 Popen 與資訊


# ==========================================
# 選用的密碼保護 (docker run -e password=...)
# ==========================================
@app.middleware("http")
async def basic_auth(request: Request, call_next):
    if PASSWORD:
        import base64
        ok = False
        header = request.headers.get("authorization", "")
        if header.lower().startswith("basic "):
            try:
                _, _, pw = base64.b64decode(header[6:]).decode("utf-8").partition(":")
                ok = secrets.compare_digest(pw, PASSWORD)
            except Exception:
                ok = False
        if not ok:
            return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="Unsloth Trainer"'})
    return await call_next(request)


def err(status, msg, **extra):
    raise HTTPException(status_code=status, detail={"message": msg, **extra})


def check_name(name):
    if not name or not re.fullmatch(NAME_RE, name) or name in (".", ".."):
        err(400, "名稱只能用英數字、點、底線、減號")
    return name


def read_text(path):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def jsonl_stats(path, preview=PREVIEW_LINES):
    """數行數、檢查格式、取前幾筆預覽 (串流讀，不整份載入)。"""
    count, problems, items = 0, [], []
    roles = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            count += 1
            try:
                obj = json.loads(line)
                msgs = obj.get("messages") if isinstance(obj, dict) else None
                if not isinstance(msgs, list) or not msgs:
                    raise ValueError("缺少 messages 陣列")
                for m in msgs:
                    if not isinstance(m, dict) or not isinstance(m.get("role"), str):
                        raise ValueError("messages 裡有項目缺少 role")
                    if not isinstance(m.get("content"), str):
                        raise ValueError(f"role={m.get('role')} 的 content 不是字串 ({type(m.get('content')).__name__})")
                    roles[m["role"]] = roles.get(m["role"], 0) + 1
                if msgs[-1]["role"] != "assistant":
                    raise ValueError("最後一則不是 assistant (這筆會整段都被學習)")
                if len(items) < preview:
                    items.append({"line": lineno, "messages": msgs})
            except Exception as e:
                if len(problems) < 50:
                    problems.append({"line": lineno, "message": str(e)})
                if len(items) < preview:
                    items.append({"line": lineno, "raw": line[:2000], "error": str(e)})
    return {"count": count, "size": os.path.getsize(path), "roles": roles,
            "problems": problems, "preview": items}


TRAINED_RE = re.compile(r"^[A-Za-z0-9._-]+_\d{11}$")   # train.py 的輸出：<name>_<11 位亂數>
TEMP_RE = re.compile(r"^_temp_[A-Za-z0-9._-]+_\d{11}$")   # 訓練失敗時留下的暫存 adapter


def _folder_size(path):
    total = 0
    for cur, dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(cur, f))
            except OSError:
                pass
    return total


def _run_outputs():
    """訓練輸出資料夾名稱 -> 那次訓練的紀錄 (配置、底模、時間、狀態)。"""
    out = {}
    for r in list_runs():
        if r.get("output"):
            out[os.path.basename(r["output"])] = r
    return out


def list_models():
    """
    models/ 底下的模型，分成三類：
      base    下載的底模        models/<作者>/<模型>/
      trained 訓練好的模型      models/<name>_<11 位亂數>/
      temp    失敗留下的暫存    models/_temp_<name>_<11 位亂數>/
    """
    out = []
    if not os.path.isdir(MODELS_DIR):
        return out
    runs = _run_outputs()
    for cur, dirs, files in os.walk(MODELS_DIR):
        rel = os.path.relpath(cur, MODELS_DIR).replace(os.sep, "/")
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        if rel == ".":
            continue
        top = rel.split("/")[0]
        if "/" not in rel and TEMP_RE.match(rel):
            size = _folder_size(cur)
            out.append({"path": rel, "kind": "temp", "size": size, "size_gb": round(size / 1024 ** 3, 2),
                        "mtime": os.path.getmtime(cur), "complete": False})
            dirs[:] = []
            continue
        if "config.json" in files:
            kind = "trained" if "/" not in rel and TRAINED_RE.match(rel) else "base"
            size = _folder_size(cur)
            item = {"path": rel, "kind": kind, "size": size, "size_gb": round(size / 1024 ** 3, 2),
                    "complete": any(f.endswith(".safetensors") for f in files),
                    "mtime": os.path.getmtime(cur)}
            run = runs.get(rel)
            if run:
                item.update(run_id=run["id"], config=run.get("config"), base=run.get("model"),
                            finished=run.get("ended"))
            out.append(item)
            dirs[:] = []
        elif "/" not in rel and top.startswith("_temp_"):
            dirs[:] = []
    return sorted(out, key=lambda m: (m["kind"] != "base", m["path"].lower()))


def configs_using(model):
    users = []
    for name in list_configs():
        try:
            with open(os.path.join(DATAS_DIR, name, "config.json"), encoding="utf-8") as f:
                if json.load(f).get("model") == model:
                    users.append(name)
        except Exception:
            pass
    return users


def list_configs():
    if not os.path.isdir(DATAS_DIR):
        return []
    return sorted(d for d in os.listdir(DATAS_DIR)
                  if os.path.isfile(os.path.join(DATAS_DIR, d, "config.json")))


def running(kind):
    info = STATE.get(kind)
    return info if info and info["proc"].poll() is None else None


# ==========================================
# 狀態
# ==========================================
@app.get("/api/status")
def status():
    import importlib.util
    import importlib.metadata as md

    def ver(pkg):
        try:
            return md.version(pkg)
        except md.PackageNotFoundError:
            return None
    t, d = running("train"), running("download")
    return {
        "root": ROOT,
        "packages": {p: ver(p) for p in ("unsloth", "unsloth_zoo", "torch", "transformers", "trl",
                                         "peft", "bitsandbytes", "huggingface_hub")},
        "unsloth_installed": importlib.util.find_spec("unsloth") is not None,
        "training": t["run_id"] if t else None,
        "training_config": t["config"] if t else None,
        "downloading": d["repo"] if d else None,
        "schedulers": list(SCHEDULERS),
        "password": bool(PASSWORD),
    }


@app.get("/api/models")
def api_models():
    models = list_models()
    for m in models:
        m["used_by"] = configs_using(m["path"])
    return models


@app.delete("/api/models")
def delete_model(path: str):
    match = next((m for m in list_models() if m["path"] == path), None)
    if not match:
        err(404, f"找不到模型 {path}")
    target = model_path(path)
    if os.path.commonpath([os.path.abspath(target), MODELS_DIR]) != MODELS_DIR or os.path.abspath(target) == MODELS_DIR:
        err(400, "路徑不合法")
    t = running("train")
    if t:
        events = read_events(os.path.join(RUNS_DIR, t["run_id"], "metrics.jsonl"))
        busy = {t["meta"].get("model")} | {os.path.basename(e.get("path", "")) for e in events if e.get("event") == "output"}
        busy |= {"_temp_" + b for b in list(busy) if b}
        if path in busy:
            err(409, "訓練中正在使用這個模型，不能刪除")
    d = running("download")
    if d and d["repo"] == path:
        err(409, "這個模型正在下載中，請先停止下載")
    shutil.rmtree(target)
    # 刪掉變成空的上層資料夾 (例如 models/Qwen/)
    parent = os.path.dirname(target)
    while parent != MODELS_DIR and parent.startswith(MODELS_DIR + os.sep):
        try:
            os.rmdir(parent)
        except OSError:
            break
        parent = os.path.dirname(parent)
    return {"ok": True, "path": path, "freed": match["size"]}


# ==========================================
# 配置
# ==========================================
@app.get("/api/configs")
def api_configs():
    return list_configs()


@app.get("/api/configs/{name}")
def get_config(name: str):
    check_name(name)
    folder = os.path.join(DATAS_DIR, name)
    cfg_path = os.path.join(folder, "config.json")
    if not os.path.isfile(cfg_path):
        err(404, f"找不到配置 {name}")
    raw = read_text(cfg_path)
    try:
        cfg = json.loads(raw)
        errors = validate_config(cfg, name)
    except json.JSONDecodeError as e:
        cfg, errors = None, [f"config.json 不是合法 JSON：第 {e.lineno} 行第 {e.colno} 欄，{e.msg}"]
    if cfg and not errors and not os.path.isdir(model_path(cfg["model"])):
        errors.append(f"找不到底模 models/{cfg['model']}，請到「下載模型」頁下載")
    train = os.path.join(folder, "train.jsonl")
    return {
        "name": name,
        "config": cfg,
        "config_raw": raw,
        "errors": errors,
        "template": read_text(os.path.join(folder, "chat_template.jinja")),
        "token_decoder": read_text(os.path.join(folder, "token_decoder.json")),
        "train": jsonl_stats(train) if os.path.isfile(train) else None,
    }


@app.post("/api/validate")
async def api_validate(request: Request):
    body = await request.json()
    name, cfg = body.get("name") or "", body.get("config")
    errors = validate_config(cfg, name) if isinstance(cfg, dict) else ["config 必須是 JSON 物件"]
    if not errors and not os.path.isdir(model_path(cfg["model"])):
        errors.append(f"找不到底模 models/{cfg['model']}，請到「下載模型」頁下載")
    return {"errors": errors}


async def _save_upload(upload, dest):
    tmp = dest + ".uploading"
    with open(tmp, "wb") as f:
        while True:
            chunk = await upload.read(4 * 1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    return tmp


@app.post("/api/configs")
async def save_config(
    name: str = Form(...),
    config: str = Form(...),
    mode: str = Form(...),                       # "new" | "update"
    remove_template: bool = Form(False),
    remove_token_decoder: bool = Form(False),
    train: UploadFile | None = File(None),
    template: UploadFile | None = File(None),
    token_decoder: UploadFile | None = File(None),
):
    check_name(name)
    folder = os.path.join(DATAS_DIR, name)
    exists = os.path.isdir(folder)
    if mode == "new" and exists:
        err(409, f"配置 {name} 已存在，請換一個名稱，或從上方下拉選單選它來編輯")
    if mode == "update" and not exists:
        err(404, f"找不到配置 {name}")
    t = running("train")
    if t and t["config"] == name:
        err(409, f"{name} 正在訓練中，訓練結束後才能修改")

    try:
        cfg = json.loads(config)
    except json.JSONDecodeError as e:
        err(400, f"config 不是合法 JSON：第 {e.lineno} 行第 {e.colno} 欄，{e.msg}")
    errors = validate_config(cfg, name) if isinstance(cfg, dict) else ["config 必須是 JSON 物件"]
    if errors:
        err(400, "config 有錯誤", errors=errors)
    warnings = []
    if not os.path.isdir(model_path(cfg["model"])):
        warnings.append(f"找不到底模 models/{cfg['model']}，訓練前要先下載")

    has_train = train is not None and train.filename
    if mode == "new" and not has_train:
        err(400, "新配置必須上傳 train.jsonl")

    os.makedirs(folder, exist_ok=True)
    pending = []   # (暫存檔, 目的地)
    try:
        if has_train:
            dest = os.path.join(folder, "train.jsonl")
            tmp = await _save_upload(train, dest)
            stats = jsonl_stats(tmp, preview=0)
            if stats["count"] == 0:
                err(400, "train.jsonl 是空的")
            bad = [p for p in stats["problems"] if "最後一則不是 assistant" not in p["message"]]
            if bad:
                err(400, "train.jsonl 格式有誤", errors=[f"第 {p['line']} 行：{p['message']}" for p in bad[:20]])
            pending.append((tmp, dest))
        if template is not None and template.filename:
            dest = os.path.join(folder, "chat_template.jinja")
            pending.append((await _save_upload(template, dest), dest))
        if token_decoder is not None and token_decoder.filename:
            dest = os.path.join(folder, "token_decoder.json")
            tmp = await _save_upload(token_decoder, dest)
            try:
                with open(tmp, encoding="utf-8") as f:
                    if not isinstance(json.load(f), dict):
                        raise ValueError("最外層必須是物件 {\"id\": ...}")
            except Exception as e:
                err(400, f"token_decoder.json 不合法：{e}")
            pending.append((tmp, dest))
    except HTTPException:
        for tmp, _ in pending:
            if os.path.exists(tmp):
                os.remove(tmp)
        for f in os.listdir(folder):
            if f.endswith(".uploading"):
                os.remove(os.path.join(folder, f))
        if mode == "new" and not os.listdir(folder):
            os.rmdir(folder)
        raise

    for tmp, dest in pending:
        os.replace(tmp, dest)
    if remove_template and not (template is not None and template.filename):
        p = os.path.join(folder, "chat_template.jinja")
        if os.path.exists(p):
            os.remove(p)
    if remove_token_decoder and not (token_decoder is not None and token_decoder.filename):
        p = os.path.join(folder, "token_decoder.json")
        if os.path.exists(p):
            os.remove(p)
    with open(os.path.join(folder, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=4)
        f.write("\n")
    open_permissions(folder)
    return {"ok": True, "name": name, "warnings": warnings}


@app.delete("/api/configs/{name}")
def delete_config(name: str, runs: bool = False):
    check_name(name)
    folder = os.path.join(DATAS_DIR, name)
    if not os.path.isdir(folder):
        err(404, f"找不到配置 {name}")
    t = running("train")
    if t and t["config"] == name:
        err(409, f"{name} 正在訓練中，不能刪除")
    shutil.rmtree(folder)
    removed_runs = 0
    if runs:
        for r in list_runs():
            if r.get("config") == name:
                shutil.rmtree(os.path.join(RUNS_DIR, r["id"]), ignore_errors=True)
                removed_runs += 1
    return {"ok": True, "removed_runs": removed_runs}


# ==========================================
# 訓練
# ==========================================
def run_dir(run_id):
    if not re.fullmatch(r"[0-9A-Za-z._-]+", run_id):
        err(400, "run id 不合法")
    return os.path.join(RUNS_DIR, run_id)


def load_meta(run_id):
    path = os.path.join(RUNS_DIR, run_id, "meta.json")
    try:
        with open(path, encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        return None
    t = running("train")
    if meta.get("status") == "running" and not (t and t["run_id"] == run_id):
        meta["status"] = "lost"   # 伺服器重啟前還在跑的紀錄
    return meta


def save_meta(meta):
    path = os.path.join(RUNS_DIR, meta["id"], "meta.json")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    os.replace(path + ".tmp", path)


def list_runs():
    out = []
    if os.path.isdir(RUNS_DIR):
        for d in os.listdir(RUNS_DIR):
            m = load_meta(d)
            if m:
                out.append(m)
    return sorted(out, key=lambda m: m.get("started", 0), reverse=True)


def read_events(path):
    events = []
    if os.path.isfile(path):
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    events.append(json.loads(line))
                except Exception:
                    pass
    return events


def log_tail(path, max_lines=400, max_bytes=256 * 1024):
    """取 log 最後幾行；tqdm 用 \\r 覆寫的行只留最後一段。"""
    if not os.path.isfile(path):
        return ""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        f.seek(max(0, size - max_bytes))
        data = f.read().decode("utf-8", errors="replace")
    lines = [ln.rstrip("\r").split("\r")[-1] for ln in data.split("\n")]
    return "\n".join(lines[-max_lines:])


def _watch_train(info):
    proc, meta = info["proc"], info["meta"]
    code = proc.wait()
    info["log"].close()
    events = read_events(os.path.join(RUNS_DIR, meta["id"], "metrics.jsonl"))
    output = next((e.get("path") for e in events if e.get("event") == "output"), None)
    meta.update(ended=time.time(), returncode=code, output=output)
    if info.get("stopped"):
        meta["status"] = "stopped"
    elif code == 0 and any(e.get("event") == "stage" and e.get("name") == "done" for e in events):
        meta["status"] = "done"
    else:
        meta["status"] = "failed"
    save_meta(meta)
    for p in (os.path.join(RUNS_DIR, meta["id"]), output):
        open_permissions(p)


@app.post("/api/train")
async def start_train(request: Request):
    body = await request.json()
    name = check_name(body.get("name") or "")
    with LOCK:
        t = running("train")
        if t:
            err(409, f"已經有訓練在跑 ({t['config']})，同時只能跑一個")
        cfg_path = os.path.join(DATAS_DIR, name, "config.json")
        if not os.path.isfile(cfg_path):
            err(404, f"找不到配置 {name}")
        # 先用 train.py --check 驗證 (不會載入 Unsloth)，訊息跟命令列完全一致
        chk = subprocess.run([sys.executable, TRAIN_SCRIPT, name, "--check"], capture_output=True,
                             text=True, env={**os.environ, "WORKSPACE_ROOT": ROOT}, timeout=60)
        if chk.returncode != 0:
            err(400, "設定檢查沒通過", errors=[ln.strip(" -") for ln in chk.stdout.splitlines()
                                            if ln.strip() and "設定錯誤" not in ln])
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + f"_{name}"
        rdir = run_dir(run_id)
        os.makedirs(rdir, exist_ok=True)
        shutil.copy(cfg_path, os.path.join(rdir, "config.json"))
        meta = {"id": run_id, "config": name, "status": "running", "started": time.time()}
        with open(cfg_path, encoding="utf-8") as f:
            meta["model"] = json.load(f).get("model")
        save_meta(meta)
        log = open(os.path.join(rdir, "log.txt"), "ab", buffering=0)
        env = {**os.environ, "WORKSPACE_ROOT": ROOT, "PYTHONUNBUFFERED": "1",
               "TRAIN_METRICS_FILE": os.path.join(rdir, "metrics.jsonl")}
        proc = subprocess.Popen([sys.executable, "-u", TRAIN_SCRIPT, name], cwd=ROOT, env=env,
                                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
        meta["pid"] = proc.pid
        save_meta(meta)
        info = {"proc": proc, "run_id": run_id, "config": name, "meta": meta, "log": log}
        STATE["train"] = info
        threading.Thread(target=_watch_train, args=(info,), daemon=True).start()
    return {"ok": True, "run_id": run_id}


@app.get("/api/runs")
def api_runs(config: str | None = None):
    runs = list_runs()
    if config:
        runs = [r for r in runs if r.get("config") == config]
    for r in runs:   # 列表只附摘要
        ev = read_events(os.path.join(RUNS_DIR, r["id"], "metrics.jsonl"))
        logs = [e for e in ev if e.get("event") == "log" and e.get("loss") is not None]
        r["last_loss"] = logs[-1]["loss"] if logs else None
        steps = [e for e in ev if e.get("event") in ("step", "log")]
        r["step"] = steps[-1].get("step") if steps else None
        r["max_steps"] = steps[-1].get("max_steps") if steps else None
    return runs


@app.get("/api/runs/{run_id}")
def api_run(run_id: str, log_lines: int = 400):
    rdir = run_dir(run_id)
    meta = load_meta(run_id)
    if not meta:
        err(404, "找不到這次訓練紀錄")
    events = read_events(os.path.join(rdir, "metrics.jsonl"))
    return {"meta": meta, "events": [e for e in events if e.get("event") != "step"],
            "last_step": next((e for e in reversed(events) if e.get("event") in ("step", "log", "begin")), None),
            "log": log_tail(os.path.join(rdir, "log.txt"), max_lines=min(max(log_lines, 50), 5000))}


@app.get("/api/runs/{run_id}/log")
def api_run_log(run_id: str):
    path = os.path.join(run_dir(run_id), "log.txt")
    if not os.path.isfile(path):
        err(404, "沒有 log")
    return FileResponse(path, media_type="text/plain; charset=utf-8", filename=f"{run_id}.log")


@app.post("/api/runs/{run_id}/stop")
def stop_run(run_id: str):
    t = running("train")
    if not t or t["run_id"] != run_id:
        err(409, "這次訓練沒有在執行")
    t["stopped"] = True
    # SIGINT = Ctrl+C：train.py 會走 KeyboardInterrupt 清理流程；60 秒內沒停才強制結束
    os.killpg(t["proc"].pid, signal.SIGINT)

    def _force():
        try:
            t["proc"].wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(t["proc"].pid, signal.SIGKILL)
    threading.Thread(target=_force, daemon=True).start()
    return {"ok": True}


@app.delete("/api/runs/{run_id}")
def delete_run(run_id: str):
    rdir = run_dir(run_id)
    t = running("train")
    if t and t["run_id"] == run_id:
        err(409, "訓練中，不能刪除紀錄")
    if not os.path.isdir(rdir):
        err(404, "找不到紀錄")
    shutil.rmtree(rdir)
    return {"ok": True}


# ==========================================
# 下載模型
# ==========================================
DL = {"log": [], "repo": None, "total": 0, "target": None, "status": "idle", "started": None, "code": None}


def _dir_size(path):
    total = 0
    for cur, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(cur, f))
            except OSError:
                pass
    return total


def _watch_download(proc):
    for line in proc.stdout:
        line = line.rstrip("\n")
        if line.startswith("PROGRESS_TOTAL "):
            try:
                DL["total"] = int(line.split()[1])
            except ValueError:
                pass
            continue
        for part in line.split("\r"):
            if part.strip():
                DL["log"].append(part)
        DL["log"] = DL["log"][-300:]
    DL["code"] = proc.wait()
    DL["status"] = "done" if DL["code"] == 0 else ("stopped" if DL.get("stopped") else "failed")
    open_permissions(DL["target"])
    if DL["target"]:
        open_parents(DL["target"], MODELS_DIR)


@app.post("/api/download")
async def start_download(request: Request):
    body = await request.json()
    repo = (body.get("repo") or "").strip()
    token = (body.get("token") or "").strip()
    resume = bool(body.get("resume"))
    if not repo:
        err(400, "請輸入模型名稱，例如 Qwen/Qwen3-14B-Base")
    m = re.match(r"^https?://(?:www\.)?huggingface\.co/([^/]+/[^/?#]+)", repo)
    if m:
        repo = m.group(1)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*", repo) or ".." in repo:
        err(400, "格式應該像 Qwen/Qwen3-14B-Base")
    with LOCK:
        if running("download"):
            err(409, f"正在下載 {DL['repo']}，請等它結束")
        env = {**os.environ, "WORKSPACE_ROOT": ROOT, "PYTHONUNBUFFERED": "1",
               "HF_HUB_ENABLE_HF_TRANSFER": os.environ.get("HF_HUB_ENABLE_HF_TRANSFER", "0")}
        env.pop("HF_TOKEN", None)
        if token:
            env["HF_TOKEN"] = token   # 只傳給這次下載的子程序，不存檔、不寫 log
        cmd = [sys.executable, "-u", DOWNLOAD_SCRIPT, repo] + (["--resume"] if resume else [])
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, text=True, bufsize=1, start_new_session=True)
        DL.update(log=[], repo=repo, total=0, target=model_path(repo), status="running",
                  started=time.time(), code=None, stopped=False)
        STATE["download"] = {"proc": proc, "repo": repo}
        threading.Thread(target=_watch_download, args=(proc,), daemon=True).start()
    return {"ok": True, "repo": repo}


@app.get("/api/download")
def download_status():
    done = _dir_size(DL["target"]) if DL["target"] and os.path.isdir(DL["target"]) else 0
    return {"repo": DL["repo"], "status": DL["status"], "total": DL["total"], "done": done,
            "started": DL["started"], "code": DL["code"], "log": "\n".join(DL["log"][-200:])}


@app.post("/api/download/stop")
def stop_download():
    d = running("download")
    if not d:
        err(409, "沒有下載在執行")
    DL["stopped"] = True
    os.killpg(d["proc"].pid, signal.SIGINT)
    return {"ok": True}


@app.exception_handler(HTTPException)
async def http_error(request, exc):
    detail = exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail)}
    return JSONResponse(status_code=exc.status_code, content=detail, headers=getattr(exc, "headers", None))


app.mount("/", StaticFiles(directory=os.path.join(APP_DIR, "web"), html=True), name="web")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("host", "0.0.0.0"), port=int(os.environ.get("port", "7870")))
