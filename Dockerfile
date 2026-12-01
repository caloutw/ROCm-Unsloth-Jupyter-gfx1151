# ==========================================
# ROCm-Unsloth-gfx1151：Unsloth LoRA 微調 + Unsloth Trainer Web 介面 (AMD Strix Halo gfx1151)
#
# 唯一的建置引數 BASE_IMAGE：底層的 ROCm PyTorch 映像。
#   預設 = ROCm 10.2.0 + PyTorch 2.14.0 (Ubuntu 24.04 / Python 3.12)
#   不用 PyTorch 2.15：Unsloth 2026.11.13 要求 torch < 2.15.0
#   換成其他映像：docker build --build-arg BASE_IMAGE=<映像> -t rocm-unsloth-gfx1151 .
# ==========================================
ARG BASE_IMAGE=rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.14.0
FROM ${BASE_IMAGE}

LABEL maintainer="caloutw"
LABEL org.opencontainers.image.title="ROCm-Unsloth-gfx1151"
LABEL org.opencontainers.image.version="2.0.0"
LABEL org.opencontainers.image.authors="calou code platform"
LABEL org.opencontainers.image.description="[CCP] Unsloth fine-tuning web UI for gfx1151 (ROCm 10.2)."

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV HSA_OVERRIDE_GFX_VERSION=11.5.1
# Xet 下載會先寫到快取再一次搬過去，進度條看不出進度；改回一般 HTTP 下載
ENV HF_HUB_DISABLE_XET=1
ENV PYTHONWARNINGS="ignore::FutureWarning:transformers.utils.import_utils"
ENV SHELL=/bin/bash

ENV WORKSPACE_ROOT=/root/workspace
ENV port=7870
ENV password=""
ENV PUID=""
ENV PGID=""

USER root
WORKDIR /spc

RUN apt-get update -y && \
    apt-get install -y --no-install-recommends \
        curl git ca-certificates build-essential ffmpeg libgl1 libglib2.0-0 && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# ------------------------------------------
# Unsloth：底層映像已經有 ROCm 版 torch / triton。
# 直接 pip install unsloth 會因為 xformers / triton 依賴把 ROCm torch 換成 CUDA 版，
# 所以 unsloth 本體用 --no-deps 安裝，其餘依賴手動列出，並用 constraints 鎖死 torch 系列。
# 版本範圍取自 unsloth 2026.11.13 的 requires_dist。
# ------------------------------------------
RUN pip freeze | grep -iE '^(torch|torchvision|torchaudio|pytorch-triton-rocm|triton)==' > /spc/constraints.txt && \
    echo "== locked ROCm torch versions ==" && cat /spc/constraints.txt && \
    pip install --no-cache-dir --no-deps "unsloth==2026.11.13" "unsloth_zoo==2026.11.13" cut_cross_entropy && \
    pip install --no-cache-dir -c /spc/constraints.txt \
        "transformers>=4.52.4,<=5.17.0,!=4.53.0,!=4.54.0,!=4.55.0,!=4.55.1,!=4.57.0,!=4.57.4,!=4.57.5,!=5.0.0,!=5.1.0" \
        "trl>=0.18.2,<=1.15.0,!=0.19.0" \
        "peft>=0.18.0,!=0.11.0" \
        "accelerate>=0.34.1" \
        "datasets>=3.4.1,<5.0.0,!=4.0.*,!=4.1.0,!=4.4.*,!=4.5.0" \
        "bitsandbytes>=0.50.0" \
        "huggingface_hub>=0.34.0" hf_transfer \
        "sentencepiece>=0.2.0" protobuf safetensors \
        torchao einops tyro msgspec regex pillow psutil packaging wheel numpy tqdm \
        diffusers "typer>=0.19.0,<0.29" rich pydantic pyyaml "json5>=0.9.25" nest-asyncio "structlog>=24.1.0" click requests certifi \
        "fastapi>=0.115" "uvicorn>=0.30" "python-multipart>=0.0.9" && \
    python3 -c "import torch; assert torch.version.hip, 'torch 被換成非 ROCm 版了！'; print('torch', torch.__version__, 'HIP', torch.version.hip)"

# ------------------------------------------
# ROCm SDK (pip 版) 只附帶 libxxx.so.N，Triton 的 AMD 後端會用 dlopen("libamdhip64.so") 找不帶版本號的檔名。
# 補上 symlink 到系統的函式庫路徑。
# ------------------------------------------
RUN set -eux; \
    ROCM_LIB="$(python3 -c 'import _rocm_sdk_core, os; print(os.path.join(os.path.dirname(_rocm_sdk_core.__file__), "lib"))')"; \
    for f in "${ROCM_LIB}"/*.so.*; do \
        base="$(basename "$f")"; \
        [ -e "${ROCM_LIB}/${base%%.so.*}.so" ] || ln -sf "$f" "/usr/local/lib/${base%%.so.*}.so"; \
    done; \
    ldconfig

# ------------------------------------------
# 不裝 flash-attention：ROCm 的 main_perf 分支 (aiter Triton 核心) 只相容 triton 3.5.1，
# 在 torch 2.14 自帶的 ROCm triton 3.9 上 import 就會失敗；降版 triton 又會弄壞 torch / Unsloth。
# Unsloth 會改用 PyTorch 內建的 SDPA。
# ------------------------------------------

# ------------------------------------------
# 程式本體 (放在 /opt/unsloth-web，資料放在掛載的 /root/workspace)
# ------------------------------------------
WORKDIR /opt/unsloth-web
COPY trainer_common.py train.py download.py server.py run.sh /opt/unsloth-web/
COPY web /opt/unsloth-web/web
RUN chmod +x /opt/unsloth-web/run.sh && mkdir -p /root/workspace

WORKDIR /root/workspace
EXPOSE 7870
CMD ["/opt/unsloth-web/run.sh"]
