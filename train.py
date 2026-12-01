#!/usr/bin/env python3
"""
通用 Unsloth LoRA 微調腳本。

用法：
    python train.py <資料集名稱>
    例：python train.py Minthe-Arcana

資料夾結構 (以 train.py 所在位置為根)：
    models/<model>/                  底模，例如 models/Qwen/Qwen3-14B-Base
    datas/<資料集名稱>/config.json   訓練設定 (所有欄位都必填，缺少或多出都會直接報錯)
    datas/<資料集名稱>/train.jsonl   訓練資料 ({"messages": [...]} 每行一筆)
    datas/<資料集名稱>/chat_template.jinja   選用：客製化對話模板，沒有就用底模內建的
    datas/<資料集名稱>/token_decoder.json    選用：要加入 tokenizer 的新 token
    models/<name>_<亂數>/            輸出 (合併後的完整 16-bit 模型)

config.json 的 name 必須等於資料集資料夾名稱。
max_token 不再需要設定：腳本會先量出最長資料 (+16) 當上限，超過模型原生長度就停下來。
"""
import os
import re
import math
import inspect
import random
import argparse
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import sys
import json
import shutil
from datetime import datetime

# ==========================================
# 設定讀取 (沒有任何預設值：缺少、多出、型別或數值不合法一律直接報錯)
# 放在重量級套件之前，設定有問題時馬上就會看到，不用等 Unsloth 載入。
# ==========================================
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minthe_common import (ROOT, MODELS_DIR, DATAS_DIR, SCHEDULERS, CONFIG_SCHEMA,  # noqa: E402
                           validate_schema as _validate_schema, validate_values as _validate_values,
                           open_permissions)

PAD_TO_MULTIPLE = 8  # embedding resize 對齊倍數 (固定)
LENGTH_BUFFER = 16   # 自動量測長度時的緩衝 (BOS、結尾符等細微差異)
SEED = 3407

# Web 介面用：訓練進度以 JSON Lines 寫到這個檔案 (沒設定就不寫，命令列用法不受影響)
METRICS_FILE = os.environ.get("MINTHE_METRICS_FILE") or None


def emit(event, **data):
    """寫一筆進度事件給 Web 介面。寫失敗絕不影響訓練。"""
    if not METRICS_FILE:
        return
    try:
        import time
        data.update(event=event, t=time.time())
        with open(METRICS_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(data, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _config_exit(errors):
    print("❌ 設定錯誤：")
    for e in errors:
        print(f"   - {e}")
    sys.exit(1)


def load_config():
    parser = argparse.ArgumentParser(description="Unsloth LoRA 微調 (設定來自 datas/<資料集>/config.json)")
    parser.add_argument("dataset", nargs="?", help="datas/ 底下的資料集資料夾名稱，例如 Minthe-Arcana")
    parser.add_argument("--check", action="store_true", help="只檢查設定與檔案，不載入 Unsloth、不訓練")
    args = parser.parse_args()

    available = []
    if os.path.isdir(DATAS_DIR):
        available = sorted(d for d in os.listdir(DATAS_DIR)
                           if os.path.isfile(os.path.join(DATAS_DIR, d, "config.json")))
    if not args.dataset:
        print("❌ 請指定資料集名稱，例如：python train.py Minthe-Arcana")
        print(f"   目前 datas/ 裡可用的資料集：{available if available else '(沒有)'}")
        sys.exit(1)
    if os.path.basename(args.dataset) != args.dataset or args.dataset in (".", ".."):
        _config_exit([f"資料集名稱 {args.dataset!r} 不能包含路徑"])

    dataset_dir = os.path.join(DATAS_DIR, args.dataset)
    config_path = os.path.join(dataset_dir, "config.json")
    if not os.path.isdir(dataset_dir):
        _config_exit([f"找不到資料夾 {dataset_dir}", f"可用的資料集：{available if available else '(沒有)'}"])
    if not os.path.isfile(config_path):
        _config_exit([f"找不到設定檔 {config_path}"])

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except json.JSONDecodeError as e:
        _config_exit([f"{config_path} 不是合法的 JSON：第 {e.lineno} 行第 {e.colno} 欄，{e.msg} "
                      "(常見原因：最後一項後面多了逗號)"])

    errors = []
    _validate_schema(cfg, CONFIG_SCHEMA, "", errors)
    if not errors:
        _validate_values(cfg, args.dataset, errors)

    train_file = os.path.join(dataset_dir, "train.jsonl")
    if not os.path.isfile(train_file):
        hint = "，但找到了 train.json，請改名成 train.jsonl" if os.path.isfile(
            os.path.join(dataset_dir, "train.json")) else ""
        errors.append(f"找不到訓練資料 {train_file}{hint}")

    base_model = None
    if not errors:
        base_model = os.path.join(MODELS_DIR, *cfg["model"].replace("\\", "/").split("/"))
        if not os.path.isdir(base_model):
            errors.append(f"找不到底模 {base_model}，請先用 download.py 下載 {cfg['model']}")
    if errors:
        _config_exit(errors)
    if args.check:
        print("✅ 設定檢查通過")
        sys.exit(0)
    return cfg, dataset_dir, train_file, base_model


CFG, DATASET_DIR, TRAIN_FILE, BASE_MODEL = load_config()
PARAM = CFG["parameter"]
LORA = PARAM["lora"]
MODEL_NAME = CFG["name"]

JINJA_TEMPLATE_PATH = os.path.join(DATASET_DIR, "chat_template.jinja")
TOKEN_DECODER_PATH = os.path.join(DATASET_DIR, "token_decoder.json")

# 輸出：models/<name>_<亂數>，確認不會撞到既有資料夾
_rng = random.SystemRandom()
while True:
    RUN_ID = _rng.randrange(10 ** 10, 10 ** 11)
    FINAL_SAVE_PATH = os.path.join(MODELS_DIR, f"{MODEL_NAME}_{RUN_ID}")
    if not os.path.exists(FINAL_SAVE_PATH):
        break
TEMP_ADAPTER_PATH = os.path.join(MODELS_DIR, f"_temp_{MODEL_NAME}_{RUN_ID}")
emit("output", path=FINAL_SAVE_PATH, run_id=RUN_ID)
emit("stage", name="import", label="載入 Unsloth")


# ⚠️ Unsloth 必須在 transformers 等套件之前載入以套用優化補丁
from unsloth import FastLanguageModel, UnslothTrainer, UnslothTrainingArguments
try:
    from unsloth import FastModel  # 多模態模型 (Gemma3、Ministral 3 等) 用的通用載入器
except ImportError:
    FastModel = None
import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoTokenizer, DataCollatorForSeq2Seq, TrainerCallback


print("==========================================")
print(f"資料集: {MODEL_NAME}")
print(f"底模: {BASE_MODEL}")
print(f"資料來源: {DATASET_DIR}")
print(f"輸出位置: {FINAL_SAVE_PATH}")
print("==========================================\n")


# ==========================================
# 工具函式
# ==========================================
def get_declared_token_ids(token_decoder: dict):
    """從 token_decoder.json 取得所有『應該存在』的 token ID 集合。"""
    ids = set()
    for key in token_decoder.keys():
        try:
            ids.add(int(key))
        except (TypeError, ValueError):
            pass
    return ids


def normalize_id_list(value):
    """把 eos_token_id (None / int / list) 統一成 list。"""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    return [int(value)]


def render_sample(tokenizer):
    """用目前的 chat template 渲染一段最小對話，供偵測/檢查用。失敗回傳 None。"""
    sample = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    try:
        return tokenizer.apply_chat_template(sample, tokenize=False)
    except Exception as e:
        print(f"⚠️ 警告：無法渲染範例對話以偵測結尾符 ({e})")
        return None


def detect_eot_token(tokenizer):
    """
    自動偵測「回合結尾符」：
    1. 渲染範例對話，找出結尾處的 special token
       (例：Mistral -> </s>、Qwen -> <|im_end|>、Gemma -> <end_of_turn>、Llama3 -> <|eot_id|>)。
    2. 都找不到就退回 tokenizer.eos_token。
    """
    text = render_sample(tokenizer)
    if text:
        text = text.rstrip()
        vocab = tokenizer.get_vocab()
        candidates = set(tokenizer.all_special_tokens)
        candidates |= {t for t in getattr(tokenizer, "added_tokens_decoder", {}).values()
                       for t in [str(t)]}
        candidates = sorted((c for c in candidates if c in vocab), key=len, reverse=True)
        for tok in candidates:
            if text.endswith(tok):
                return tok
    return tokenizer.eos_token


def verify_and_fix_embedding_size(model_dir: str):
    """
    存檔後的最後保險：直接在 safetensors 層級檢查 embedding / lm_head 的行數，
    若比 config / tokenizer_config 宣告的詞表小，就只在尾端補行 (均值 + 小雜訊)，
    絕不動原本已訓練好的權重，也不經過 AutoModel 載入 (避免 size mismatch 被整顆重新初始化)。
    只在「實際需要」時才補，不會為了對齊倍數而額外擴張。
    """
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.exists(config_path):
        return

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    candidate_sizes = []
    has_top_vocab = "vocab_size" in cfg
    if cfg.get("vocab_size"):
        candidate_sizes.append(("config.vocab_size", cfg["vocab_size"]))

    has_nested_vocab = isinstance(cfg.get("text_config"), dict) and "vocab_size" in cfg["text_config"]
    if has_nested_vocab:
        candidate_sizes.append(("config.text_config.vocab_size", cfg["text_config"]["vocab_size"]))

    tokenizer_config_path = os.path.join(model_dir, "tokenizer_config.json")
    if os.path.exists(tokenizer_config_path):
        with open(tokenizer_config_path, "r", encoding="utf-8") as f:
            tc = json.load(f)
        added = tc.get("added_tokens_decoder", {})
        if added:
            candidate_sizes.append(("tokenizer_config.added_tokens_decoder",
                                    max(int(k) for k in added.keys()) + 1))

    if not candidate_sizes:
        print("系統訊息：找不到任何詞表宣告來源，跳過保險檢查。")
        return

    print("系統訊息：正在進行最終保險檢查 (embedding/lm_head 大小 vs 各宣告來源)...")
    for label, size in candidate_sizes:
        print(f" -> 宣告來源 [{label}]: {size}")
    target_size = max(size for _, size in candidate_sizes)
    print(f" -> 目標大小: {target_size}")

    try:
        from safetensors.torch import load_file, save_file
    except ImportError:
        print("⚠️ 警告：找不到 safetensors 套件，跳過保險檢查。")
        return

    modified_count = 0
    try:
        for file in sorted(os.listdir(model_dir)):
            if not file.endswith(".safetensors"):
                continue
            filepath = os.path.join(model_dir, file)
            tensors = load_file(filepath)
            modified_this_file = False

            for key in list(tensors.keys()):
                if "embed_tokens.weight" in key or "lm_head.weight" in key or key.endswith("wte.weight"):
                    old_tensor = tensors[key]
                    current_size = old_tensor.shape[0]
                    if current_size >= target_size:
                        continue

                    pad_rows = target_size - current_size
                    print(f" -> [{file}] 張量 [{key}]: {current_size} -> {target_size} (+{pad_rows} 行)")

                    mean = old_tensor.float().mean(dim=0)
                    std = old_tensor.float().std(dim=0).clamp(min=1e-6)
                    gen = torch.Generator().manual_seed(3407)
                    noise = torch.randn(pad_rows, old_tensor.shape[1], generator=gen) * std.unsqueeze(0) * 0.02
                    new_rows = (mean.unsqueeze(0) + noise).to(old_tensor.dtype)

                    tensors[key] = torch.cat([old_tensor, new_rows], dim=0)
                    modified_this_file = True
                    modified_count += 1

            if modified_this_file:
                save_file(tensors, filepath, metadata={"format": "pt"})
                print(f"   已寫回: {file}")
    except Exception as e:
        print(f"⚠️ 警告：修補 safetensors 時發生錯誤 ({e})。請改用獨立腳本手動處理。")
        return

    if modified_count == 0:
        print("系統訊息：檢查通過，所有相關張量大小已足夠，無需修正。")
        return

    if has_top_vocab:
        cfg["vocab_size"] = target_size
    if has_nested_vocab:
        cfg["text_config"]["vocab_size"] = target_size
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    print(f"✅ 修正完成！共修補 {modified_count} 個張量，config.json 的 vocab_size 已同步更新為 {target_size}。")
    print("⚠️  新增的行是未經訓練的權重；若訓練資料有用到這些 token ID，建議再做短暫微調。")


def patch_trained_rows(model_dir: str, target_ids, embed_rows, head_rows=None):
    """
    Unsloth 的 merged_16bit 會「複製原始 safetensors 再只合併 LoRA」，
    手動訓練的 embedding / lm_head 行不在 LoRA 裡，可能不會被存進去。
    這裡直接把訓練後的那幾行寫回存檔的 safetensors，並印出驗證結果。
    """
    try:
        from safetensors.torch import load_file, save_file
    except ImportError:
        print("⚠️ 警告：找不到 safetensors 套件，無法寫回訓練後的 embedding 行。")
        return
    patched = 0
    for file in sorted(os.listdir(model_dir)):
        if not file.endswith(".safetensors"):
            continue
        path = os.path.join(model_dir, file)
        tensors = load_file(path)
        changed = False
        for key in list(tensors.keys()):
            rows = None
            if "embed_tokens.weight" in key:
                rows = embed_rows
            elif "lm_head.weight" in key and head_rows is not None:
                rows = head_rows
            if rows is None:
                continue
            t = tensors[key]
            if max(target_ids) >= t.shape[0]:
                continue
            new = rows.to(t.dtype)
            old = t[target_ids]
            diff = (old.float() - new.float()).abs().max().item()
            if diff > 0:
                t[target_ids] = new
                tensors[key] = t
                changed = True
                print(f" -> [{file}] {key}: 已寫回 {len(target_ids)} 行 (與存檔差異 {diff:.4e})")
            else:
                print(f" -> [{file}] {key}: 存檔內容已是訓練後的值，無需寫回")
            patched += 1
        if changed:
            save_file(tensors, path, metadata={"format": "pt"})
    if patched == 0:
        print("⚠️ 警告：存檔裡找不到 embed_tokens / lm_head，無法寫回。")


def setup_tokenizer(tokenizer, processor=None):
    """
    套用客製化 chat template 並加入 token_decoder.json 的新 token (只動 tokenizer，不動模型)。
    「量測長度」和「正式訓練」共用這一段，確保兩邊切出來的 token 完全一致。
    回傳 (tokens_to_add, declared_ids)，正式訓練時用來決定是否 resize embedding。
    """
    if os.path.exists(JINJA_TEMPLATE_PATH):
        with open(JINJA_TEMPLATE_PATH, "r", encoding="utf-8") as f:
            template = f.read()
        tokenizer.chat_template = template
        if processor is not None and processor is not tokenizer and hasattr(processor, "chat_template"):
            processor.chat_template = template
    elif not getattr(tokenizer, "chat_template", None):
        print("❌ 錯誤：基底模型沒有內建 chat_template，也找不到 chat_template.jinja。")
        sys.exit(1)

    tokens_to_add, declared_ids = [], set()
    if os.path.exists(TOKEN_DECODER_PATH):
        with open(TOKEN_DECODER_PATH, "r", encoding="utf-8") as f:
            token_decoder = json.load(f)
        new_tokens = []
        for val in token_decoder.values():
            if isinstance(val, dict) and "content" in val:
                new_tokens.append(val["content"])
            elif isinstance(val, str):
                new_tokens.append(val)
        declared_ids = get_declared_token_ids(token_decoder)
        existing_tokens = set(tokenizer.get_vocab().keys())
        tokens_to_add = [tok for tok in new_tokens if tok not in existing_tokens]
        if tokens_to_add:
            tokenizer.add_special_tokens({"additional_special_tokens": tokens_to_add})
    return tokens_to_add, declared_ids


def render_full_text(tokenizer, messages, eot_token):
    """渲染一筆訓練資料的完整文字 (量測與訓練共用)。"""
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    # 去掉結尾符後面多餘的空白/換行 (例如 Qwen 的 <|im_end|>\n)，避免拿來當訓練目標
    if messages and messages[-1]["role"] == "assistant" and eot_token and text.rstrip().endswith(eot_token):
        text = text.rstrip()
    return text


def encode_text(tokenizer, text):
    """不截斷的編碼 (量測與訓練共用)。超長資料由長度檢查處理，不再偷偷切掉。"""
    bos = tokenizer.bos_token
    # chat template 通常已經包含 BOS；若已包含就不要讓 tokenizer 再加一次 (Llama/Gemma 會重複)
    add_special = not (bos and text.startswith(bos))
    return tokenizer(text, truncation=False, padding=False, add_special_tokens=add_special)


def get_native_ctx(cfg):
    """從模型設定讀原生上下文長度；多模態模型放在 text_config 底下。"""
    text_cfg = None
    if hasattr(cfg, "get_text_config"):
        try:
            text_cfg = cfg.get_text_config()
        except Exception:
            text_cfg = None
    if text_cfg is None:
        text_cfg = getattr(cfg, "text_config", None) or cfg
    return getattr(text_cfg, "max_position_embeddings", None) or getattr(cfg, "max_position_embeddings", None)


def measure_dataset(train_file, native_ctx):
    """
    載入模型「之前」只用 tokenizer 量出最長資料，回傳 max_seq_length (= 最長 + LENGTH_BUFFER)。
    超過模型原生長度就列出是哪幾行並停止，避免 Unsloth 偷偷拉長 RoPE。
    """
    print("系統訊息：正在量測資料長度 (只載入 tokenizer)...")
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if hasattr(tok, "tokenizer"):
        tok = tok.tokenizer
    setup_tokenizer(tok)
    eot = detect_eot_token(tok)

    raw = load_dataset("json", data_files=train_file, split="train")
    lengths = []
    for ex in raw:
        text = render_full_text(tok, ex["messages"], eot)
        lengths.append(len(encode_text(tok, text)["input_ids"]))
    del tok

    if not lengths:
        print("❌ 錯誤：訓練資料是空的。")
        sys.exit(1)

    longest = max(lengths)
    max_seq_length = longest + LENGTH_BUFFER
    top = sorted(range(len(lengths)), key=lambda i: lengths[i], reverse=True)[:5]
    print(f" -> 資料筆數：{len(lengths)}，平均長度：{sum(lengths) / len(lengths):.0f} tokens")
    print(" -> 最長的 5 筆 (train.jsonl 行號: 長度)：" + ", ".join(f"{i + 1}: {lengths[i]}" for i in top))

    if native_ctx and max_seq_length > native_ctx:
        over = [i for i, n in enumerate(lengths) if n + LENGTH_BUFFER > native_ctx]
        print(f"❌ 錯誤：最長資料 {longest} (+{LENGTH_BUFFER} 緩衝) 超過模型原生長度 {native_ctx}。")
        print(f"   共 {len(over)} 筆超長，請拆短或移除 (train.jsonl 行號: 長度)：")
        for i in over[:20]:
            print(f"   - {i + 1}: {lengths[i]}")
        if len(over) > 20:
            print(f"   ... 另有 {len(over) - 20} 筆")
        sys.exit(1)

    print(f" -> max_seq_length 設為 {max_seq_length} (最長 {longest} + {LENGTH_BUFFER})"
          + (f"，模型原生長度 {native_ctx}" if native_ctx else ""))
    return max_seq_length


def filter_kwargs(fn, kwargs):
    """只把函式真的支援的參數傳進去 (不同 Unsloth 版本的參數名可能不同)。"""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    dropped = [k for k in kwargs if k not in params]
    if dropped:
        print(f"⚠️ 警告：目前的 Unsloth 版本不支援這些參數，已略過：{dropped}")
    return {k: v for k, v in kwargs.items() if k in params}


def build_optimizer(model, main_lr, embedding_lr, weight_decay, emb_params):
    """
    自建分組 optimizer：
      - 一般參數 (LoRA)：主學習率 + weight decay
      - 標籤 token 的 embedding / lm_head：獨立學習率，weight decay = 0
    weight decay 不看梯度、每一步對整張表都會執行；設 0 + 梯度遮罩，沒解凍的行才會真的完全不動。
    優先用 bitsandbytes 的 8-bit AdamW (省記憶體)，不能用時退回一般 AdamW。
    """
    emb_ids = {id(p) for p in emb_params}
    others = [p for p in model.parameters() if p.requires_grad and id(p) not in emb_ids]
    groups = [{"params": others, "lr": main_lr, "weight_decay": weight_decay}]
    if emb_params:
        groups.append({"params": list(emb_params), "lr": embedding_lr, "weight_decay": 0.0})
    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(groups, lr=main_lr, betas=(0.9, 0.999), eps=1e-8)
        name = "AdamW8bit (bitsandbytes)"
    except Exception as e:
        print(f"⚠️ 警告：無法使用 bitsandbytes 8-bit AdamW ({e})，改用一般 AdamW (較吃記憶體)。")
        optimizer = torch.optim.AdamW(groups, lr=main_lr, betas=(0.9, 0.999), eps=1e-8)
        name = "AdamW (torch)"
    n_main = sum(p.numel() for p in others)
    msg = f"系統訊息：Optimizer = {name} | 一般參數 {n_main:,} 個 (lr {main_lr:.2e}, wd {weight_decay})"
    if emb_params:
        msg += f" | Embedding 組 {len(emb_params)} 張表 (lr {embedding_lr:.2e}, wd 0)"
    print(msg)
    return optimizer


def execute_pipeline():
    if not os.path.exists(DATASET_DIR):
        print(f"錯誤訊息：找不到資料集資料夾 {DATASET_DIR}，請先建立並放入訓練資料。")
        sys.exit(1)

    train_file = os.path.join(DATASET_DIR, "train.jsonl")
    if not os.path.exists(train_file):
        print(f"錯誤訊息：找不到訓練資料 {train_file}")
        sys.exit(1)

    # ==========================================
    # 0. 讀模型設定：原生長度、是否為多模態
    # ==========================================
    base_cfg = AutoConfig.from_pretrained(BASE_MODEL)
    native_ctx = get_native_ctx(base_cfg)
    detected_vision = getattr(base_cfg, "vision_config", None) is not None
    is_multimodal = CFG["vision"]
    if detected_vision and not is_multimodal:
        print("❌ 設定錯誤：這個模型有視覺編碼器 (vision_config)，但 config 的 'vision' 是 false。")
        print("   純文字載入器處理圖文模型容易出問題，請把 'vision' 改成 true。")
        sys.exit(1)
    if is_multimodal and not detected_vision:
        print("⚠️ 警告：config 的 'vision' 是 true，但模型設定裡找不到 vision_config，仍依設定使用 FastModel。")
    if is_multimodal and FastModel is None:
        print("❌ 錯誤：config 的 'vision' 是 true，但目前的 Unsloth 版本沒有 FastModel。")
        sys.exit(1)
    use_fast_model = is_multimodal
    Loader = FastModel if use_fast_model else FastLanguageModel
    print(f"系統訊息：模型類型 = {'多模態 (FastModel，只訓練語言層)' if use_fast_model else '純文字 (FastLanguageModel)'}")

    # ==========================================
    # 0.5 載入模型前先量資料長度
    # ==========================================
    emit("stage", name="measure", label="量測資料長度")
    max_seq_length = measure_dataset(train_file, native_ctx)
    emit("info", max_seq_length=max_seq_length)

    # ==========================================
    # 1. 載入模型與 Tokenizer
    # ==========================================
    print("系統訊息：正在載入 Unsloth 模型與 Tokenizer...")
    emit("stage", name="load", label="載入模型")
    use_qlora = LORA["quant"]

    model, tokenizer = Loader.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=use_qlora,
    )

    # 多模態模型 (如 Gemma3、Qwen-VL) 會回傳 Processor，取出內部 tokenizer。
    # Processor 本身留著，存檔時要連影像前處理設定一起存，不然多模態模型會缺檔。
    processor = tokenizer
    if hasattr(tokenizer, "tokenizer"):
        tokenizer = tokenizer.tokenizer

    # ==========================================
    # 2. 客製化 Template 與 Tokens (皆為選用；與量測共用同一段邏輯)
    # ==========================================
    tokens_to_add, declared_ids = setup_tokenizer(tokenizer, processor)
    if os.path.exists(JINJA_TEMPLATE_PATH):
        print("系統訊息：已載入客製化 chat_template.jinja")
    else:
        print("系統訊息：使用基底模型內建的 chat_template。")

    if os.path.exists(TOKEN_DECODER_PATH):
        if tokens_to_add:
            print(f"系統訊息：已加入 {len(tokens_to_add)} 個新 Tokens 到 Tokenizer。")
        current_rows = model.get_input_embeddings().weight.shape[0]
        target_len = max(len(tokenizer), (max(declared_ids) + 1) if declared_ids else 0)
        if (declared_ids or tokens_to_add) and target_len <= current_rows:
            # 例如 Qwen 的 embedding 本來就有預留空行，新 token 放得下；只會變大、絕不縮小 (縮小會砍掉預留行)
            print(f"系統訊息：Token ID 已落在既有 Embedding 範圍內 ({target_len} <= {current_rows})，無需 resize。")
        elif target_len > current_rows:
            print(f"系統訊息：正在調整 Embedding 大小至 {target_len} (pad_to_multiple_of={PAD_TO_MULTIPLE})...")
            model.resize_token_embeddings(
                target_len,
                pad_to_multiple_of=PAD_TO_MULTIPLE,
                mean_resizing=False,  # 關閉平均值計算，繞過 4-bit 解碼崩潰
            )
            print(f"系統訊息：Embedding 調整後大小: {model.get_input_embeddings().weight.shape[0]}")
        else:
            print("系統訊息：token_decoder.json 的 Token ID 已被目前 Embedding 涵蓋，無需 resize。")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ==========================================
    # 2.5 EOS 綁定 (自動偵測或由 config 指定 EOT_TOKEN)
    #     原有的 EOS id 會保留在 generation_config 的清單裡，
    #     所以像 Llama3 / Gemma 這類「有多個停止 token」的模型不會被破壞。
    # ==========================================
    EOT_TOKEN = detect_eot_token(tokenizer)
    eot_id = tokenizer.convert_tokens_to_ids(EOT_TOKEN) if EOT_TOKEN else None
    unk_id = tokenizer.unk_token_id
    eot_valid = eot_id is not None and (unk_id is None or eot_id != unk_id)

    if eot_valid:
        original_eos_ids = normalize_id_list(getattr(model.generation_config, "eos_token_id", None))
        merged_eos_ids = [eot_id] + [i for i in original_eos_ids if i != eot_id]

        tokenizer.eos_token = EOT_TOKEN
        model.config.eos_token_id = eot_id
        if hasattr(model.config, "text_config") and model.config.text_config is not None:
            model.config.text_config.eos_token_id = eot_id
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.eos_token_id = merged_eos_ids
        print(f"系統訊息：回合結尾符 = {EOT_TOKEN} (真實 ID: {eot_id})，停止 ID 清單: {merged_eos_ids}")
    else:
        print(f"⚠️ 警告：結尾符 '{EOT_TOKEN}' 不在詞表中！EOS 維持原設定。")
        print("⚠️        請檢查 chat_template 是否以特殊結尾符收尾。")
        EOT_TOKEN = tokenizer.eos_token

    # 檢查範例渲染結果是否真的以結尾符收尾，避免模型學不會停
    sample_text = render_sample(tokenizer)
    if sample_text is not None and EOT_TOKEN and not sample_text.rstrip().endswith(EOT_TOKEN):
        print(f"⚠️ 警告：chat_template 渲染結果不是以 {EOT_TOKEN} 結尾，模型可能學不會正確停止！")
        print(f"   渲染結尾: ...{sample_text.rstrip()[-40:]!r}")

    # ==========================================
    # 3. LoRA 設定
    # ==========================================
    print("系統訊息：正在套用 LoRA/QLoRA 設定...")
    emit("stage", name="lora", label="套用 LoRA")
    rank = LORA["rank"]
    scale = LORA["scale"]
    lora_alpha = int(round(rank * scale))
    peft_kwargs = dict(
        r=rank,
        lora_alpha=lora_alpha,
        lora_dropout=PARAM["dropout"],  # 0 才會走 Unsloth 的快速 LoRA kernel
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
        use_rslora=False,
        loftq_config=None,
    )

    if LORA["decomposed"]:
        # DoRA：不支援就直接報錯，不會悄悄退回一般 LoRA (否則比較不同設定時會被誤導)
        try:
            _sig = inspect.signature(Loader.get_peft_model).parameters
        except (TypeError, ValueError):
            _sig = {}
        if not ("use_dora" in _sig or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in _sig.values())):
            print("❌ 錯誤：config 的 'decomposed' 是 true (DoRA)，但目前的 Unsloth 版本不接受 use_dora 參數。")
            sys.exit(1)
        peft_kwargs["use_dora"] = True
        print("系統訊息：已要求 DoRA (decomposed: true)")

    if use_fast_model:
        # 多模態：交給 Unsloth 只挑語言層 (attention + MLP)，不碰視覺編碼器
        peft_kwargs.update(
            finetune_vision_layers=False,
            finetune_language_layers=True,
            finetune_attention_modules=True,
            finetune_mlp_modules=True,
        )
        print("系統訊息：LoRA 目標層 = 語言層的 attention + MLP (視覺層不訓練)")
    else:
        # 自動偵測：標準 7 個投影層中實際存在於模型的；若一個都沒有，改用所有 Linear 層 (排除 lm_head)
        standard = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        linear_names = {n.split(".")[-1] for n, m in model.named_modules()
                        if "Linear" in type(m).__name__}
        target_modules = [t for t in standard if t in linear_names]
        if not target_modules:
            target_modules = sorted(n for n in linear_names if n != "lm_head")
        peft_kwargs["target_modules"] = target_modules
        print(f"系統訊息：LoRA 目標層 (自動偵測): {target_modules}")

    try:
        model = Loader.get_peft_model(model, **filter_kwargs(Loader.get_peft_model, peft_kwargs))
    except Exception as e:
        if LORA["decomposed"]:
            print(f"❌ DoRA 建立失敗 (decomposed: true)：{e}")
            sys.exit(1)
        raise

    if LORA["decomposed"]:
        if not any("lora_magnitude_vector" in n for n, _ in model.named_parameters()):
            print("❌ 錯誤：config 的 'decomposed' 是 true，但模型裡找不到 DoRA 的幅度向量，DoRA 沒有真的啟用。")
            sys.exit(1)
        print("系統訊息：已確認 DoRA 啟用 (找到幅度向量)。")

    if is_multimodal:
        vision_keys = ("vision", "visual", "siglip", "patch_embed", "multi_modal_projector", "mm_projector")
        vision_lora = [n for n, _ in model.named_modules()
                       if "lora_A" in n and any(k in n.lower() for k in vision_keys)]
        if vision_lora:
            print(f"⚠️ 警告：有 {len(vision_lora)} 個 LoRA 掛到了視覺相關模組上，例如 {vision_lora[0]}")
            print("   純文字訓練不會更新它們，但會多佔記憶體；請確認 Unsloth 版本是否支援 finetune_vision_layers。")
        else:
            print("系統訊息：已確認視覺層沒有掛上 LoRA。")

    # ==========================================
    # 4. 處理資料集 (只學習最後一輪 Assistant 回覆)
    # ==========================================
    print("系統訊息：正在處理資料集 (僅學習最後一輪 Assistant 回覆)...")
    emit("stage", name="dataset", label="處理資料集")
    dataset = load_dataset("json", data_files=train_file, split="train")

    def encode(text):
        return encode_text(tokenizer, text)

    def process_dataset(example):
        messages = example["messages"]
        full_text = render_full_text(tokenizer, messages, EOT_TOKEN)

        if len(messages) == 0 or messages[-1]["role"] != "assistant":
            encoded = encode(full_text)
            return {"input_ids": encoded["input_ids"],
                    "attention_mask": encoded["attention_mask"],
                    "labels": list(encoded["input_ids"])}

        encoded_full = encode(full_text)
        input_ids = encoded_full["input_ids"]
        labels = list(input_ids)

        # 遮罩範圍：優先用「最後一段助理內容的起點」切開，不依賴 template 是否支援 add_generation_prompt。
        # 找不到 (例如 template 會改寫內容) 才退回 add_generation_prompt 的做法。
        last_content = messages[-1].get("content")
        idx = full_text.rfind(last_content) if isinstance(last_content, str) and last_content else -1
        if idx > 0:
            context_text = full_text[:idx]
        else:
            context_text = tokenizer.apply_chat_template(messages[:-1], tokenize=False,
                                                         add_generation_prompt=True)
        context_len = len(encode(context_text)["input_ids"])

        for i in range(min(context_len, len(labels))):
            labels[i] = -100

        return {"input_ids": input_ids,
                "attention_mask": encoded_full["attention_mask"],
                "labels": labels}

    dataset = dataset.map(process_dataset, remove_columns=dataset.column_names, num_proc=1)

    # 最後保險：labels 全部是 -100 (batch=1 時 loss 會變 NaN) 或仍超過上限的資料直接丟掉
    before_filter = len(dataset)
    dataset = dataset.filter(
        lambda x: len(x["input_ids"]) <= max_seq_length and any(l != -100 for l in x["labels"])
    )
    dropped = before_filter - len(dataset)
    if dropped:
        print(f"⚠️ 警告：已過濾 {dropped} 筆資料 (沒有可學習的內容，或超過長度上限 {max_seq_length})。")
    data_count = len(dataset)
    if data_count == 0:
        print("❌ 錯誤：過濾後沒有任何可訓練的資料。")
        sys.exit(1)

    # ==========================================
    # 4.5 處理「資料裡用到的單一 token 標籤」(例如 Qwen 的 <think>)
    #     這類 token 若基底模型沒訓練過，LoRA 改不到它的 embedding / lm_head 那一行，
    #     模型就會在該位置輸出亂碼。做法：
    #       (1) 名單 = 資料裡用到的 added token + token-placeholder.json 宣告的字串
    #           (宣告的字串在這個模型上若會被拆成多個一般 token，就不用處理)
    #       (2) 名單內的行一律解凍訓練；相似度判斷只決定「起點」：
    #           沒訓練過 -> 用拆字的一般 token 平均值初始化；訓練過 -> 保留原值
    #       (3) 梯度遮罩 + 該組 weight decay = 0，其餘詞表完全不動
    # ==========================================
    added_tokens = getattr(tokenizer, "added_tokens_decoder", {}) or {}
    used_ids = set()
    for ids in dataset["input_ids"]:
        used_ids.update(ids)

    forced = {}  # token id -> 字串 (來自 config 的 placeholder)
    placeholders = CFG["placeholder"]
    if placeholders:
        print(f"系統訊息：config.placeholder 共 {len(placeholders)} 個：")
        for s in placeholders:
            ids = tokenizer.encode(s, add_special_tokens=False)
            if len(ids) != 1:
                print(f" -> {s!r}: 會拆成 {len(ids)} 個一般 token，無需處理")
            elif ids[0] not in used_ids:
                print(f" -> {s!r}: 是單一 token (id {ids[0]})，但訓練資料裡沒出現，無法訓練這一行 ⚠️")
            else:
                forced[ids[0]] = s
                print(f" -> {s!r}: 是單一 token (id {ids[0]})，強制解凍訓練")
    else:
        print("系統訊息：config.placeholder 是空的，只處理資料中自動偵測到的特殊 token。")

    target_ids = sorted({i for i in used_ids if i in added_tokens} | set(forced))
    before_rows = None
    embed_w = head_w = None
    emb_params = []
    integrity_ids = integrity_before = None

    if target_ids:
        embed_w = model.get_input_embeddings().weight
        out_emb = model.get_output_embeddings()
        head_w = out_emb.weight if out_emb is not None else embed_w
        target_ids = [i for i in target_ids if i < embed_w.shape[0]]
        print(f"系統訊息：共 {len(target_ids)} 個單一 token 標籤，將只訓練這些行：")

        with torch.no_grad():
            # 對照組：詞表範圍之外、肯定沒訓練過的那一行。與它相同的行就是「沒訓練過」。
            ref_row = embed_w[len(tokenizer)].detach().clone() if len(tokenizer) < embed_w.shape[0] else None
            for tid in target_ids:
                tok_obj = added_tokens.get(tid)
                content = forced.get(tid) or (getattr(tok_obj, "content", str(tok_obj)) if tok_obj is not None
                                              else tokenizer.convert_ids_to_tokens(tid))
                is_special = bool(getattr(tok_obj, "special", False)) if tok_obj is not None else False
                stats = ""
                if ref_row is not None:
                    row_f = embed_w[tid].float()
                    ref_f = ref_row.float()
                    same_vec = torch.allclose(row_f, ref_f, rtol=1e-3, atol=1e-5)
                    # 長度與對照行差在 5% 以內也視為沒訓練過 (訓練過的一般 token 長度差很多)
                    close_norm = abs(row_f.norm().item() - ref_f.norm().item()) <= 0.05 * ref_f.norm().item()
                    untrained = same_vec or close_norm
                    stats = f" [長度 {row_f.norm().item():.4f} / 對照行 {ref_f.norm().item():.4f}]"
                else:
                    untrained = not is_special   # 沒有對照行時，退回原本的判斷
                note = "判定訓練過，保留原值當起點"
                if untrained:
                    note = "判定沒訓練過，但拆不出一般 token，維持原值"
                    pieces = re.findall(r"[A-Za-z]+|\d+|[^A-Za-z\d]", content)
                    piece_ids = []
                    for pc in pieces:
                        piece_ids += tokenizer.encode(pc, add_special_tokens=False)
                    if piece_ids:
                        idx = torch.tensor(piece_ids, device=embed_w.device)
                        embed_w[tid] = embed_w[idx].float().mean(dim=0).to(embed_w.dtype)
                        if head_w.data_ptr() != embed_w.data_ptr():
                            idx_h = idx.to(head_w.device)
                            head_w[tid] = head_w[idx_h].float().mean(dim=0).to(head_w.dtype)
                        note = f"判定沒訓練過，以 {len(piece_ids)} 個一般 token 的平均值初始化"
                tag = "宣告" if tid in forced else "自動"
                print(f" -> id {tid} {content!r} ({tag}): {note}{stats}")

        seen = set()
        for w in (embed_w, head_w):
            if id(w) in seen or not torch.is_floating_point(w):
                continue
            seen.add(id(w))
            mask = torch.zeros(w.shape[0], 1, device=w.device, dtype=w.dtype)
            mask[target_ids] = 1
            w.requires_grad_(True)
            w.register_hook(lambda g, m=mask: g * m)
            emb_params.append(w)
        before_rows = embed_w[target_ids].detach().float().cpu().clone()

    # 完整性檢查用：隨機抽 256 行「沒解凍」的行，訓練後確認它們完全沒變
    if emb_params:
        target_set = set(target_ids)
        pool = [i for i in range(min(len(tokenizer), embed_w.shape[0])) if i not in target_set]
        integrity_ids = random.Random(3407).sample(pool, min(256, len(pool)))
        integrity_before = [w[integrity_ids].detach().float().cpu().clone() for w in emb_params]

    # ==========================================
    # 5. 訓練參數
    # ==========================================
    batch_size = PARAM["batch"]
    accumulate = PARAM["accumulate"]
    counts = CFG["data_multiple"]
    scheduler = PARAM["learn_type"]
    report_times = PARAM["report_time"]

    steps_per_epoch = math.ceil(data_count / (batch_size * accumulate))
    total_iters = steps_per_epoch * counts
    warmup_steps = 0
    if scheduler != "constant":
        warmup_steps = int(total_iters * PARAM["warmup"])

    print("系統訊息：數據集分析完畢")
    print(f" -> 訓練數據數量：{data_count} 筆")
    print(f" -> 預定訓練輪數 (data_multiple)：{counts} 輪")
    print(f" -> 批次大小 (batch)：{batch_size} | 梯度累積 (accumulate)：{accumulate}")
    print(f" -> 總 Iters 計算結果：ceil({data_count} / ({batch_size} x {accumulate})) x {counts} = {total_iters} 步")
    print(f" -> 學習率排程：{scheduler}" + (f"，warmup {warmup_steps} 步" if warmup_steps else "") + "\n")
    emit("info", data_count=data_count, epochs=counts, total_steps=total_iters, warmup_steps=warmup_steps)

    main_lr = PARAM["learn_rate"]
    # 只訓練少數幾行 embedding 時用主學習率的 5 倍；太低的話 bf16 精度會讓更新被四捨五入掉
    embedding_lr = main_lr * 5 if target_ids else main_lr / 10.0
    print(f"系統訊息：主學習率 {main_lr:.2e} | Embedding 學習率 {embedding_lr:.2e}")

    args = UnslothTrainingArguments(
        output_dir=TEMP_ADAPTER_PATH,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=accumulate,
        learning_rate=main_lr,
        embedding_learning_rate=embedding_lr,
        num_train_epochs=counts,
        logging_steps=report_times,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type=scheduler,
        warmup_steps=warmup_steps,
        seed=SEED,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        report_to="none",
        disable_tqdm=False,
        remove_unused_columns=False,
    )

    class PrintMetricsCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs is not None and "loss" in logs:
                print(f"\r[Step {state.global_step}] Loss: {logs.get('loss', 0.0):.4f} | "
                      f"Grad Norm: {logs.get('grad_norm', 0.0):.4f} | "
                      f"LR: {logs.get('learning_rate', 0.0):.2e}", flush=True)

    def _memory():
        """統一記憶體：整張卡的已用量 (含其他程式) 與本程式的峰值，單位 GB。"""
        try:
            free, total = torch.cuda.mem_get_info()
            return {"mem_used_gb": round((total - free) / 1024 ** 3, 2),
                    "mem_total_gb": round(total / 1024 ** 3, 2),
                    "mem_peak_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)}
        except Exception:
            return {}

    class MetricsFileCallback(TrainerCallback):
        """把進度寫給 Web 介面畫圖。"""
        def on_train_begin(self, args, state, control, **kwargs):
            emit("begin", max_steps=state.max_steps, epochs=args.num_train_epochs, **_memory())

        def on_step_end(self, args, state, control, **kwargs):
            emit("step", step=state.global_step, max_steps=state.max_steps, epoch=state.epoch)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                emit("log", step=state.global_step, max_steps=state.max_steps, epoch=state.epoch,
                     loss=logs.get("loss"), grad_norm=logs.get("grad_norm"),
                     lr=logs.get("learning_rate"), **_memory())

        def on_train_end(self, args, state, control, **kwargs):
            emit("train_end", step=state.global_step, **_memory())

    class GroupedLRTrainer(UnslothTrainer):
        """改用自建的分組 optimizer：標籤 token 那幾行有自己的學習率，且 weight decay = 0。"""
        def create_optimizer(self):
            if self.optimizer is None:
                self.optimizer = build_optimizer(self.model, main_lr, embedding_lr,
                                                 self.args.weight_decay, emb_params)
            return self.optimizer

    trainer = GroupedLRTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=args,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
        callbacks=[PrintMetricsCallback(), MetricsFileCallback()],
    )

    # ==========================================
    # 6. 訓練與熔接 (強制 16-bit 輸出)
    # ==========================================
    try:
        print("系統訊息：啟動微調程序 (Unsloth LoRA/QLoRA Fine-tuning)...")
        emit("stage", name="train", label="訓練中")
        trainer.train()
        print("\n系統訊息：微調程序順利完成。")

        trained_embed_rows = trained_head_rows = None
        if before_rows is not None:
            trained_embed_rows = embed_w[target_ids].detach().cpu().clone()
            if head_w is not None and head_w.data_ptr() != embed_w.data_ptr():
                trained_head_rows = head_w[target_ids].detach().cpu().clone()
            after_rows = embed_w[target_ids].detach().float().cpu()
            change = (after_rows - before_rows).abs().max().item()
            if change > 0:
                print(f"系統訊息：標籤 token 的 embedding 已更新 (最大變化 {change:.4e})。")
            else:
                print("⚠️ 警告：標籤 token 的 embedding 完全沒有變化！梯度可能被 Unsloth 擋掉，")
                print("   這種情況下 <think> 這類 token 仍可能輸出亂碼。")

        if integrity_before is not None:
            drift = max((w[integrity_ids].detach().float().cpu() - b).abs().max().item()
                        for w, b in zip(emb_params, integrity_before))
            if drift == 0:
                print(f"系統訊息：未解凍行完整性檢查通過 (抽查 {len(integrity_ids)} 行，完全沒變)。")
            else:
                print(f"⚠️ 警告：未解凍的行有變動 (抽查 {len(integrity_ids)} 行，最大變化 {drift:.4e})，"
                      "詞表可能被 weight decay 或 optimizer 影響。")

        print("系統訊息：啟動權重熔接程序 (merged_16bit)...")
        emit("stage", name="merge", label="合併存檔")
        # 多模態模型存 processor (含影像前處理設定)；純文字模型 processor 就是 tokenizer
        model.save_pretrained_merged(FINAL_SAVE_PATH, processor,
                                     save_method="merged_16bit", maximum_memory_usage=0.9)
        print(f"\n系統訊息：熔接成功！完整 16-bit 模型已直接寫入：{FINAL_SAVE_PATH}")

        if trained_embed_rows is not None:
            print("系統訊息：正在確認訓練後的標籤 token embedding 已存入模型檔...")
            patch_trained_rows(FINAL_SAVE_PATH, target_ids, trained_embed_rows, trained_head_rows)

        # ==========================================
        # 7. 寫入配置檔 (不覆寫 max_position_embeddings / rope；
        #    推論時用 llama.cpp 的 -c 控制上下文即可)
        # ==========================================
        print("系統訊息：正在寫入各種配置檔 (Tokenizer, Chat Template)...")

        tokenizer_config_path = os.path.join(FINAL_SAVE_PATH, "tokenizer_config.json")
        if os.path.exists(tokenizer_config_path):
            with open(tokenizer_config_path, "r", encoding="utf-8") as f:
                tokenizer_config = json.load(f)

            if os.path.exists(JINJA_TEMPLATE_PATH):
                with open(JINJA_TEMPLATE_PATH, "r", encoding="utf-8") as f:
                    tokenizer_config["chat_template"] = f.read()
                shutil.copy(JINJA_TEMPLATE_PATH, os.path.join(FINAL_SAVE_PATH, "chat_template.jinja"))

            # token_decoder.json 為選用。存在時以 tokenizer 真實 ID 重建，
            # 並「合併」進既有的 added_tokens_decoder，避免洗掉基底模型原有的特殊 token。
            if os.path.exists(TOKEN_DECODER_PATH):
                with open(TOKEN_DECODER_PATH, "r", encoding="utf-8") as f:
                    token_decoder = json.load(f)

                merged_decoder = dict(tokenizer_config.get("added_tokens_decoder", {}))
                for val in token_decoder.values():
                    content = val["content"] if isinstance(val, dict) else val
                    real_id = tokenizer.convert_tokens_to_ids(content)
                    if real_id is None or (tokenizer.unk_token_id is not None and real_id == tokenizer.unk_token_id):
                        print(f"⚠️ 警告：token '{content}' 查不到真實 ID，已略過！")
                        continue
                    entry = dict(val) if isinstance(val, dict) else {
                        "lstrip": False, "normalized": False, "rstrip": False,
                        "single_word": False, "special": True,
                    }
                    entry["content"] = content
                    merged_decoder[str(real_id)] = entry
                    print(f"系統訊息：token '{content}' -> 真實 ID {real_id}")

                tokenizer_config["added_tokens_decoder"] = merged_decoder
                shutil.copy(TOKEN_DECODER_PATH, os.path.join(FINAL_SAVE_PATH, "token_decoder.json"))

            tokenizer_config["eos_token"] = tokenizer.eos_token

            with open(tokenizer_config_path, "w", encoding="utf-8") as f:
                json.dump(tokenizer_config, f, ensure_ascii=False, indent=2)
            print("系統訊息：chat_template 與 tokenizer 設定已成功寫入。")

        # ==========================================
        # 7.5 同步 generation_config.json (優先權高於 config.json)
        #     保留原本的停止 ID，並把 EOT 放在最前面。
        # ==========================================
        gen_config_path = os.path.join(FINAL_SAVE_PATH, "generation_config.json")
        if os.path.exists(gen_config_path) and eot_valid:
            with open(gen_config_path, "r", encoding="utf-8") as f:
                gen_config = json.load(f)
            old_ids = normalize_id_list(gen_config.get("eos_token_id"))
            gen_config["eos_token_id"] = [eot_id] + [i for i in old_ids if i != eot_id]
            with open(gen_config_path, "w", encoding="utf-8") as f:
                json.dump(gen_config, f, ensure_ascii=False, indent=2)
            print(f"系統訊息：generation_config.json 的 eos_token_id 已同步為 {gen_config['eos_token_id']}")

        # ==========================================
        # 8. 最終保險檢查
        # ==========================================
        verify_and_fix_embedding_size(FINAL_SAVE_PATH)
        emit("stage", name="done", label="完成")
        exit_code = 0

    except KeyboardInterrupt:
        print("\n使用者中斷系統執行。")
        emit("stage", name="interrupted", label="已中斷")
        exit_code = 130
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\n發生非預期系統錯誤：{e}")
        emit("error", message=str(e))
        exit_code = 1
    finally:
        print("\n系統訊息：正在清理暫存檔案與 Adapter 回頭檔...")
        if os.path.exists(FINAL_SAVE_PATH) and os.path.exists(TEMP_ADAPTER_PATH):
            shutil.rmtree(TEMP_ADAPTER_PATH)
            print("系統訊息：清理完成！所有任務結束。")
        elif os.path.exists(TEMP_ADAPTER_PATH):
            print(f"⚠️ 警告：沒有偵測到最終模型資料夾！已保留暫存的 Adapter 於 {TEMP_ADAPTER_PATH}。")
        # Docker 裡是 root 寫檔，開放權限讓外面的普通使用者也能讀寫 (取代手動 chmod 777)
        for p in (FINAL_SAVE_PATH, TEMP_ADAPTER_PATH):
            open_permissions(p)
        if os.path.exists(FINAL_SAVE_PATH):
            print(f"系統訊息：已開放 {FINAL_SAVE_PATH} 的讀寫權限。")
    return exit_code


if __name__ == "__main__":
    sys.exit(execute_pipeline())