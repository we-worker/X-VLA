#!/usr/bin/env bash
# Continue the ten-task stage after the separately running download is verified.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source env.sh
python -u - <<'PY'
import hashlib,json,time
from pathlib import Path
rows=json.loads(Path('reports/download_manifest_data.json').read_text())['data']['files']
assert len({Path(r['path']).parent.name for r in rows})==10
deadline=time.monotonic()+3600
cache={}
last=None
while time.monotonic()<deadline:
    verified=0
    for row in rows:
        path=Path('robot_data')/row['path']
        if not path.exists() or path.stat().st_size!=row['size']:
            continue
        st=path.stat()
        key=(st.st_size,st.st_mtime_ns)
        if cache.get(str(path),{}).get('key')!=key:
            with path.open('rb') as stream:
                digest=hashlib.file_digest(stream,'sha256').hexdigest()
            cache[str(path)]={'key':key,'sha256':digest}
        if cache[str(path)]['sha256']==row['lfs']['oid']:
            verified+=1
    if verified!=last:
        print(f'Verified ten-task data: {verified}/{len(rows)}',flush=True)
        last=verified
    if verified==len(rows):
        Path('reports/data_verification.json').write_text(json.dumps({
            'verified':True,'files':verified,'bytes':sum(r['size'] for r in rows),
            'manifest':'reports/download_manifest_data.json','algorithm':'SHA256'
        },indent=2)+'\n')
        break
    time.sleep(20)
else:
    raise RuntimeError('Data did not finish within one hour; partial files preserved.')
PY
python scripts/prepare_data.py --all-tasks
python -u scripts/train_lora.py --experiment all --steps 5000 --batch-size 8 \
  --output outputs/all_lora
python scripts/plot_results.py outputs/all_lora
python -u scripts/evaluate_offline.py --experiment all \
  --output reports/base_all_offline.json
python -u scripts/evaluate_offline.py --experiment all --adapter outputs/all_lora/best \
  --output reports/all_offline.json
python -u scripts/evaluate_offline.py --experiment all --adapter outputs/all_lora/latest \
  --output reports/all_final_offline.json
python -u scripts/verify_run.py outputs/all_lora
python -u scripts/evaluate_sim.py --adapter outputs/all_lora/best --tasks all \
  --episodes 10 --output reports/all_sim
python scripts/check_storage.py --prune-checked-run outputs/all_lora --report-json reports/storage.json
python scripts/write_report.py
echo 'Ten-task training, checkpoint verification and simulation completed.'
