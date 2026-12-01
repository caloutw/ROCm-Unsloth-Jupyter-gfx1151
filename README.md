# ROCm-Unsloth-gfx1151

Unsloth LoRA fine-tuning with a web UI for AMD Strix Halo (`gfx1151`), built on the official ROCm 10.2 PyTorch image.

| | Version |
|---|---|
| ROCm | 10.2.0 |
| PyTorch | 2.14.0 |
| Unsloth | 2026.11.13 |
| Transformers | 5.17.0 |

## Prerequisites

* **GPU:** AMD Strix Halo (`gfx1151`)
* **Kernel:** Tested on `7.0.0-44-generic` (Ubuntu 24.04)
* **Docker:** Docker Engine (`docker-ce`) is required

Docker Desktop runs containers inside a virtual machine and cannot directly access the host's `/dev/kfd` and `/dev/dri` GPU devices. As a result, ROCm GPU passthrough will not work correctly with Docker Desktop.

## Setup

Create a directory in your home folder for persistent storage:

```bash
mkdir -p ~/finetune
```

## Run

```bash
docker run -d \
    --name rocm-unsloth-gfx1151 \
    --restart unless-stopped \
    --device=/dev/kfd \
    --device=/dev/dri \
    --security-opt seccomp=unconfined \
    --group-add $(stat -c %g /dev/kfd) \
    --group-add $(stat -c %g /dev/dri/renderD128) \
    -e PUID=$(id -u) -e PGID=$(id -g) \
    -p 7870:7870 \
    -v ~/finetune:/root/workspace \
    ghcr.io/caloutw/rocm-unsloth-jupyter-gfx1151:latest
```

`--group-add` takes numeric GIDs: on some hosts `/dev/kfd` belongs to a `render` group that does not exist inside the container, and `--group-add render` fails to start.

## Use

Open the following URL in your browser:

```text
http://localhost:7870
```

| Page | What it does |
|---|---|
| 配置 (Config) | Upload `config.json`, `train.jsonl`, optional `chat_template.jinja` and `token_decoder.json`; save under a name, reload and edit later, preview the template and data |
| 訓練 (Train) | Start a run; live stage, progress, ETA, loss / grad norm / learning rate / memory charts and log; stop; browse and compare past runs |
| 刪除配置 (Delete config) | Delete a saved config (optionally its run history) |
| 下載模型 (Download) | Download a Hugging Face model (optional token) into `models/<owner>/<model>` and check it |
| 模型管理 (Models) | Downloaded base models and trained models, each deletable |

## Environment variables

| Variable | Description | Default |
|---|---|---|
| `port` | Web UI port | `7870` |
| `password` | Ask for this password when opening the page (any username) | *None* |
| `PUID` / `PGID` | Give output files to this user | *None* |
| `fix_permissions` | Make the whole workspace readable and writable on startup | `1` |

## File permissions

Everything inside the container runs as root, so outputs used to need `chmod 777` on the host. That is now automatic:

* The entrypoint sets `umask 000`, so new files are 666 and new folders 777.
* After each training run (including failed or stopped ones) and each download, the output folder is opened up again, and chowned to `PUID`/`PGID` when set.
* Files already in the mounted folder are opened up when the container starts.

## Workspace layout (`/root/workspace`)

```text
models/<owner>/<model>/        downloaded base models
models/<name>_<11 digits>/     trained models (merged 16-bit)
datas/<name>/                  configs and training data
runs/<time>_<name>/            log.txt, metrics.jsonl, meta.json and a config snapshot per run
```

## Command line

The web UI calls the same scripts, which also work on their own:

```bash
docker exec -it rocm-unsloth-gfx1151 python3 /opt/unsloth-web/train.py My-Dataset
```

```bash
docker exec -it rocm-unsloth-gfx1151 python3 /opt/unsloth-web/train.py My-Dataset --check
```

```bash
docker exec -it -e HF_TOKEN=hf_xxx rocm-unsloth-gfx1151 python3 /opt/unsloth-web/download.py Qwen/Qwen3-14B-Base
```

## Build

```bash
docker build -t rocm-unsloth-gfx1151 .
```

The only build argument is `BASE_IMAGE`. PyTorch 2.15 is not used because Unsloth 2026.11.13 requires `torch<2.15.0`.

```bash
docker build --build-arg BASE_IMAGE=<image> -t rocm-unsloth-gfx1151 .
```

## Result

Smoke test on a Radeon 8060S (96 GB assigned to the GPU):

* **Model:** Qwen3-0.6B-Base
* **Method:** 16-bit LoRA, rank 16, with `<think>` / `</think>` embedding rows trained
* **Dataset size:** 40 samples × 2 epochs (40 steps)
* **Training time:** About 20 seconds (41 seconds including load and merge), peak memory 2.7 GB

Actual training time may vary depending on the training parameters and system configuration.

## Thanks

Special thanks to the following project for its AMD Strix Halo LLM fine-tuning research and implementation:

* [amd-strix-halo-llm-finetuning](https://github.com/kyuz0/amd-strix-halo-llm-finetuning)
