"""
train.py / server.py / download.py 共用的部分：
  - 工作區路徑 (WORKSPACE_ROOT，預設為本檔所在位置)
  - config.json 的欄位定義與驗證 (沒有任何預設值)
  - 輸出檔案權限 (讓 Docker 外的普通使用者也能讀寫)
這個檔案不能 import 任何重量級套件，Web 端與設定驗證都要能瞬間載入。
"""
import os
import re

ROOT = os.path.abspath(os.environ.get("WORKSPACE_ROOT") or os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")
DATAS_DIR = os.path.join(ROOT, "datas")
RUNS_DIR = os.path.join(ROOT, "runs")

SCHEDULERS = ("constant", "constant_with_warmup", "linear", "cosine",
              "cosine_with_restarts", "polynomial")

CONFIG_SCHEMA = {
    "model": "str",            # 相對於 models/ 的底模路徑，例如 "Qwen/Qwen3-14B-Base"
    "name": "str",             # 必須等於 datas/ 底下的資料夾名稱
    "data_multiple": "int",    # 訓練輪數
    "parameter": {
        "learn_rate": "num",
        "learn_type": "str",   # 學習率排程：constant / linear / cosine ...
        "lora": {
            "enable": "bool",      # 目前只支援 LoRA，必須是 true
            "decomposed": "bool",  # true = DoRA；不支援時直接報錯，不會悄悄退回一般 LoRA
            "quant": "bool",       # true = 4-bit (QLoRA)；false = 16-bit
            "rank": "int",
            "scale": "num",        # alpha = rank x scale
        },
        "batch": "int",
        "accumulate": "int",   # 梯度累積步數
        "dropout": "num",
        "warmup": "num",       # warmup 佔總步數的比例，只在 learn_type 不是 constant 時生效
        "report_time": "int",  # 每幾步印一次 log
    },
    "vision": "bool",          # true = 多模態模型 (FastModel，只訓練語言層)
    "placeholder": "str_list", # 需要確認 / 解凍 embedding 的字串，例如 ["<think>", "</think>"]；沒有就寫 []
}

KIND_NAME = {"str": "非空字串", "int": "整數", "num": "數字", "bool": "true / false",
             "str_list": "字串陣列"}

NAME_RE = r"[A-Za-z0-9._-]+"


def _type_ok(value, kind):
    if kind == "str":
        return isinstance(value, str) and value != ""
    if kind == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "num":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "bool":
        return isinstance(value, bool)
    if kind == "str_list":
        return isinstance(value, list) and all(isinstance(x, str) and x for x in value)
    return False


def validate_schema(cfg, schema=CONFIG_SCHEMA, path="", errors=None):
    errors = [] if errors is None else errors
    if not isinstance(cfg, dict):
        errors.append(f"'{path or '(根)'}' 必須是物件")
        return errors
    for key, kind in schema.items():
        where = f"{path}.{key}" if path else key
        if key not in cfg:
            errors.append(f"缺少必要欄位 '{where}'")
        elif isinstance(kind, dict):
            validate_schema(cfg[key], kind, where, errors)
        elif not _type_ok(cfg[key], kind):
            errors.append(f"'{where}' 必須是{KIND_NAME[kind]}，目前是 {cfg[key]!r}")
    for key in cfg:
        if key not in schema:
            where = f"{path}.{key}" if path else key
            errors.append(f"不認得的欄位 '{where}' (拼錯了嗎？)")
    return errors


def validate_values(cfg, folder, errors=None):
    errors = [] if errors is None else errors
    param, lora = cfg["parameter"], cfg["parameter"]["lora"]
    if cfg["name"] != folder:
        errors.append(f"'name' ({cfg['name']!r}) 必須等於資料夾名稱 ({folder!r})")
    if not re.fullmatch(NAME_RE, cfg["name"]):
        errors.append("'name' 只能用英數字、點、底線、減號")
    parts = cfg["model"].replace("\\", "/").split("/")
    if os.path.isabs(cfg["model"]) or ".." in parts:
        errors.append("'model' 必須是 models/ 底下的相對路徑，例如 Qwen/Qwen3-14B-Base")
    if cfg["data_multiple"] < 1:
        errors.append("'data_multiple' 必須 >= 1")
    if param["learn_rate"] <= 0:
        errors.append("'parameter.learn_rate' 必須 > 0")
    if param["learn_type"] not in SCHEDULERS:
        errors.append(f"'parameter.learn_type' 必須是 {list(SCHEDULERS)} 其中之一，目前是 {param['learn_type']!r}")
    if lora["enable"] is not True:
        errors.append("'parameter.lora.enable' 必須是 true (目前只支援 LoRA，沒有全參數模式)")
    if lora["rank"] < 1:
        errors.append("'parameter.lora.rank' 必須 >= 1")
    if lora["scale"] <= 0:
        errors.append("'parameter.lora.scale' 必須 > 0")
    elif lora["rank"] >= 1 and abs(lora["rank"] * lora["scale"] - round(lora["rank"] * lora["scale"])) > 1e-6:
        errors.append(f"rank x scale = {lora['rank'] * lora['scale']} 不是整數 (alpha 必須是整數)")
    if param["batch"] < 1:
        errors.append("'parameter.batch' 必須 >= 1")
    if param["accumulate"] < 1:
        errors.append("'parameter.accumulate' 必須 >= 1")
    if not 0 <= param["dropout"] < 1:
        errors.append("'parameter.dropout' 必須在 0 到 1 之間 (不含 1)")
    if not 0 <= param["warmup"] < 1:
        errors.append("'parameter.warmup' 必須在 0 到 1 之間 (不含 1)")
    if param["report_time"] < 1:
        errors.append("'parameter.report_time' 必須 >= 1")
    return errors


def validate_config(cfg, folder):
    """回傳錯誤清單 (空 = 合法)。不檢查底模是否存在。"""
    errors = validate_schema(cfg)
    if not errors:
        validate_values(cfg, folder, errors)
    return errors


def model_path(model):
    return os.path.join(MODELS_DIR, *model.replace("\\", "/").split("/"))


# ==========================================
# 權限：Docker 裡都是 root 寫檔，外面的普通使用者打不開。
#   - 預設：資料夾 777、檔案 666 (等同以前在外面手動 chmod 777)
#   - 有設 PUID / PGID 環境變數時，另外 chown 給那個使用者
# ==========================================
def _owner():
    try:
        uid = int(os.environ["PUID"]) if os.environ.get("PUID") else None
        gid = int(os.environ["PGID"]) if os.environ.get("PGID") else None
    except ValueError:
        return None, None
    return uid, gid


def _fix_one(path, is_dir, uid, gid):
    try:
        if os.path.islink(path):
            return
        mode = os.stat(path).st_mode & 0o7777
        want = mode | (0o777 if is_dir else 0o666)
        if want != mode:
            os.chmod(path, want)
        if uid is not None or gid is not None:
            os.chown(path, -1 if uid is None else uid, -1 if gid is None else gid)
    except OSError:
        pass


def open_permissions(path):
    """把 path (檔案或整個資料夾) 開放給所有人讀寫。失敗的項目直接略過。"""
    if not path or not os.path.exists(path):
        return
    uid, gid = _owner()
    if os.path.isfile(path):
        _fix_one(path, False, uid, gid)
        return
    _fix_one(path, True, uid, gid)
    for cur, dirs, files in os.walk(path):
        for d in dirs:
            _fix_one(os.path.join(cur, d), True, uid, gid)
        for f in files:
            _fix_one(os.path.join(cur, f), False, uid, gid)


def open_parents(path, stop):
    """只處理 path 到 stop 之間的上層資料夾本身 (不遞迴)，例如下載時自動建立的 models/Qwen/。"""
    uid, gid = _owner()
    stop = os.path.abspath(stop)
    cur = os.path.dirname(os.path.abspath(path))
    while cur.startswith(stop + os.sep):
        _fix_one(cur, True, uid, gid)
        cur = os.path.dirname(cur)
