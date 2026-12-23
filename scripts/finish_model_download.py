"""Install a complete Xet download only after verifying the fixed model SHA256."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from filelock import FileLock

ROOT=Path(__file__).resolve().parents[1]


def valid(path, row):
    if not path.exists() or path.stat().st_size!=row['size']:
        return False
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
    return h.hexdigest()==row['lfs']['oid']


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--wait-seconds',type=int,default=0)
    args=p.parse_args()
    row=next(r for r in json.loads((ROOT/'reports/download_manifest_both.json').read_text())['model']['files'] if r['path']=='model.safetensors')
    target=ROOT/'models/X-VLA-Pt/model.safetensors'
    source=ROOT/'tmp/xet-model/model.safetensors'
    deadline=time.monotonic()+args.wait_seconds
    while True:
        with FileLock(str(ROOT/'tmp/model_install.lock')):
            if valid(target,row):
                break
            if valid(source,row):
                source.replace(target)
                target.with_name(target.name+'.aria2').unlink(missing_ok=True)
                break
        if time.monotonic()>=deadline:
            raise RuntimeError('Model download incomplete; never train on a partial model')
        print('Waiting for verified pretrained model...',flush=True)
        time.sleep(30)
    (ROOT/'reports/model_verification.json').write_text(json.dumps({'file':str(target.relative_to(ROOT)),
        'size':row['size'],'sha256':row['lfs']['oid'],'verified':True},indent=2))
    print('Pretrained model SHA256 verified and installed.',flush=True)


if __name__=='__main__':main()
