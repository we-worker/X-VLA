#!/usr/bin/env bash
# Source this file from any directory. All new caches stay inside this project.
export XVLA_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$XVLA_ROOT/.venv/bin:$PATH"
export PYTHONPATH="$XVLA_ROOT:$XVLA_ROOT/LIBERO${PYTHONPATH:+:$PYTHONPATH}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="$XVLA_ROOT/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_MODULES_CACHE="$HF_HOME/modules"
export HF_HUB_DISABLE_TELEMETRY=1
export UV_CACHE_DIR="$XVLA_ROOT/.cache/uv"
export XDG_CACHE_HOME="$XVLA_ROOT/.cache"
export TORCH_HOME="$XVLA_ROOT/.cache/torch"
export TRITON_CACHE_DIR="$XVLA_ROOT/.cache/triton"
export MPLCONFIGDIR="$XVLA_ROOT/.cache/matplotlib"
export TMPDIR="$XVLA_ROOT/tmp"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH="$XVLA_ROOT/configs/libero"
