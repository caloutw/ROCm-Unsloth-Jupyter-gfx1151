#!/usr/bin/env python3
"""
下載 Hugging Face 模型到 models/<repo>，例如 models/Qwen/Qwen3-14B-Base。

用法：
    python download.py Qwen/Qwen3-14B-Base
    python download.py Qwen/Qwen3-14B-Base --resume      # 目標資料夾已存在時繼續補完
私人或需要同意條款的模型：把 token 放在環境變數 HF_TOKEN (不要寫在命令列，會留在 ps / 歷史紀錄裡)。
"""
import os
import re
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minthe_common import MODELS_DIR, open_permissions, open_parents  # noqa: E402

REPO_RE = r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*"

# 不需要的檔案：GGUF / 舊格式 / Mistral 的 consolidated 重複權重 / Meta 的 original 資料夾
IGNORE = ["*.gguf", "*.pth", "*.pt", "*.ckpt", "*.h5", "*.msgpack", "*.onnx", "*.tflite",
          "original/*", "consolidated*", "*.mlmodel", "coreml/*", "onnx/*"]

QUANT_HINTS = ("gptq", "awq", "bnb", "4bit", "8bit", "int4", "int8", "fp8", "gguf", "exl2", "mlx", "nf4")
INSTRUCT_HINTS = ("instruct", "-it", "chat", "-sft", "-dpo", "-rl")


def fail(msg):
    print(f"❌ {msg}", flush=True)
    sys.exit(1)


def name_warnings(repo):
    low = repo.lower()
    warns = []
    if any(h in low for h in QUANT_HINTS):
        warns.append("名稱看起來是量化版 (GPTQ/AWQ/4bit/FP8...)，訓練需要 BF16/FP16 原始權重。")
    if any(h in low for h in INSTRUCT_HINTS):
        warns.append("名稱看起來是 Instruct / Chat 版，Minthe 原則是只用 Base 模型。")
    elif "base" not in low:
        warns.append("名稱沒有 Base 字樣；有些系列 (例如 Qwen3) 不帶 -Base 的就是 Instruct/思考版，請確認。")
    return warns


def check_result(target):
    """下載後驗證：config.json、safetensors、權重精度。回傳 (錯誤, 警告)。"""
    errors, warns = [], []
    cfg_path = os.path.join(target, "config.json")
    if not os.path.isfile(cfg_path):
        errors.append("缺少 config.json")
    st = [f for f in os.listdir(target) if f.endswith(".safetensors")]
    if not st:
        errors.append("沒有 .safetensors 權重檔")
    idx = os.path.join(target, "model.safetensors.index.json")
    if os.path.isfile(idx):
        with open(idx, encoding="utf-8") as f:
            shards = set(json.load(f).get("weight_map", {}).values())
        missing = [s for s in shards if not os.path.isfile(os.path.join(target, s))]
        if missing:
            errors.append(f"index 列出的分片缺少 {len(missing)} 個，例如 {missing[0]}")
    if os.path.isfile(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
        if cfg.get("quantization_config") or (cfg.get("text_config") or {}).get("quantization_config"):
            q = cfg.get("quantization_config") or cfg["text_config"]["quantization_config"]
            warns.append(f"config.json 有 quantization_config ({q.get('quant_method', '?')})，這是量化版，不適合訓練！")
        dtype = cfg.get("torch_dtype") or cfg.get("dtype") or (cfg.get("text_config") or {}).get("torch_dtype")
        if dtype and str(dtype) not in ("bfloat16", "float16", "float32"):
            warns.append(f"權重精度是 {dtype}，預期是 bfloat16。")
        elif dtype:
            print(f" -> 權重精度：{dtype}")
        archs = cfg.get("architectures") or []
        if archs:
            print(f" -> 架構：{', '.join(archs)}")
        if cfg.get("vision_config") is not None:
            print(" -> 偵測到 vision_config：這是圖文模型，config 的 'vision' 要設 true")
    return errors, warns


def main():
    parser = argparse.ArgumentParser(description="下載 Hugging Face 模型到 models/<repo>")
    parser.add_argument("repo", help="例如 Qwen/Qwen3-14B-Base")
    parser.add_argument("--revision", default=None, help="分支 / tag / commit (選用)")
    parser.add_argument("--resume", action="store_true", help="目標資料夾已存在時繼續下載補完")
    args = parser.parse_args()

    repo = args.repo.strip()
    m = re.match(r"^https?://(?:www\.)?huggingface\.co/([^/]+/[^/?#]+)", repo)
    if m:
        repo = m.group(1)
    if not re.fullmatch(REPO_RE, repo) or ".." in repo:
        fail(f"repo 格式錯誤：{args.repo!r} (應該像 Qwen/Qwen3-14B-Base)")

    target = os.path.join(MODELS_DIR, *repo.split("/"))
    print(f"系統訊息：{repo} -> {target}", flush=True)
    for w in name_warnings(repo):
        print(f"⚠️ 警告：{w}", flush=True)

    if os.path.exists(target) and not args.resume:
        fail(f"目標資料夾已存在：{target}\n   要補完未完成的下載請勾選「繼續下載」(--resume)；要重新下載請先刪除該資料夾。")

    from huggingface_hub import HfApi, snapshot_download
    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    try:
        info = api.model_info(repo, revision=args.revision, files_metadata=True)
    except Exception as e:
        fail(f"查不到模型資訊 ({type(e).__name__}: {e})\n   可能原因：repo 名稱打錯、需要 token、需要先到網頁上同意授權條款，或容器連不到 huggingface.co。")

    import fnmatch
    files = [(s.rfilename, s.size or 0) for s in (info.siblings or [])
             if not any(fnmatch.fnmatch(s.rfilename, p) for p in IGNORE)]
    has_st = any(f.endswith(".safetensors") for f, _ in files)
    ignore = list(IGNORE)
    if has_st:  # 有 safetensors 就不要 .bin，省一半空間
        ignore.append("*.bin")
        files = [(f, s) for f, s in files if not f.endswith(".bin")]
    else:
        print("⚠️ 警告：這個 repo 沒有 safetensors，train.py 的 embedding 寫回需要 safetensors。", flush=True)
    total = sum(s for _, s in files)
    print(f"PROGRESS_TOTAL {total}", flush=True)
    print(f"系統訊息：共 {len(files)} 個檔案，約 {total / 1024 ** 3:.2f} GB", flush=True)

    os.makedirs(target, exist_ok=True)
    try:
        snapshot_download(repo_id=repo, revision=args.revision, local_dir=target,
                          token=token, ignore_patterns=ignore, max_workers=8)
    except KeyboardInterrupt:
        open_permissions(target)
        fail("使用者中斷下載。下次勾選「繼續下載」可以接著補完。")
    except Exception as e:
        open_permissions(target)
        fail(f"下載失敗 ({type(e).__name__}: {e})")

    errors, warns = check_result(target)
    open_permissions(target)
    open_parents(target, MODELS_DIR)
    for w in warns:
        print(f"⚠️ 警告：{w}", flush=True)
    if errors:
        fail("下載完成但檢查不通過：" + "；".join(errors))
    rel = "/".join(repo.split("/"))
    print(f"✅ 下載完成：{target}", flush=True)
    print(f"   config.json 的 model 欄位填：{rel}", flush=True)


if __name__ == "__main__":
    main()
