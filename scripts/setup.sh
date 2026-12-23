#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p .cache/uv tmp logs models robot_data outputs reports configs/libero
if [[ ! -d LIBERO ]]; then
    checkout="$(mktemp -d "$ROOT/tmp/libero.XXXXXXXX")"
    git -C "$checkout" init -q
    git -C "$checkout" fetch --depth=1 https://github.com/Lifelong-Robot-Learning/LIBERO.git 8f1084e3132a39270c3a13ebe37270a43ece2a01
    git -C "$checkout" checkout -q --detach FETCH_HEAD
    mv -T "$checkout" LIBERO
fi
if ! grep -q 'torch.load(init_states_path, weights_only=False)' LIBERO/libero/libero/benchmark/__init__.py; then
    patch -d LIBERO --batch --forward -p1 < patches/libero-pytorch.patch
fi
if [[ ! -e configs/libero/config.yaml ]]; then
    python3 - <<'PY'
import json
from pathlib import Path
root = Path.cwd()
base = root / 'LIBERO/libero/libero'
paths = dict(benchmark_root=base, assets=base/'assets', bddl_files=base/'bddl_files',
             init_states=base/'init_files', datasets=root/'robot_data')
Path('configs/libero/config.yaml').write_text(json.dumps(paths, default=str, indent=2))
PY
fi
export UV_CACHE_DIR="$ROOT/.cache/uv"
export TMPDIR="$ROOT/tmp"
uv venv --python /usr/bin/python3 .venv --allow-existing
source env.sh
uv pip install --python .venv/bin/python --index-url https://pypi.tuna.tsinghua.edu.cn/simple/ -r requirements.lock.txt
echo 'Environment installed. Run: source env.sh'
