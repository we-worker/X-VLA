"""Report usage; prune only completed runs' redundant checkpoints on request."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--prune-checked-run',type=Path)
    p.add_argument('--report-json',type=Path)
    args=p.parse_args()
    if args.prune_checked_run:
        run=args.prune_checked_run.resolve()
        if ROOT/'outputs' not in run.parents:
            raise ValueError('Only output runs inside this project can be pruned')
        if not (run/'summary.json').exists() or not (run/'best/adapter_model.safetensors').exists():
            raise ValueError('Training must be complete with a best adapter before pruning')
        # Validation reload must have completed before removing interval checkpoints.
        if not (run/'verification.json').exists():
            raise ValueError('Create verification.json after reloading and evaluating best and final adapters')
        verification=json.loads((run/'verification.json').read_text())
        if verification.get('verified') is not True:
            raise ValueError('Model verification did not pass')
        for label in ('best','latest'):
            with (run/label/'adapter_model.safetensors').open('rb') as stream:
                sha=hashlib.file_digest(stream,'sha256').hexdigest()
            if sha!=verification['checks'][label]['adapter_sha256']:
                raise ValueError('Adapters changed since verification; verify them again before pruning')
        for ckpt in run.glob('ckpt-*'):
            if ckpt.is_dir():
                shutil.rmtree(ckpt)
        print('Retained best/, latest/ and logs:',run)
    global_seen=set();total=0;usage={}
    for folder in ['.venv','.cache','models','robot_data','outputs','tmp','X-VLA','LIBERO']:
        p=ROOT/folder
        if p.exists():
            # Count hardlinked files once inside each subtree.
            seen=set();size=0
            for f in p.rglob('*'):
                if f.is_file():
                    st=f.stat();key=(st.st_dev,st.st_ino)
                    if key not in seen:size+=st.st_size;seen.add(key)
                    if key not in global_seen:total+=st.st_size;global_seen.add(key)
            print(f'{folder:16s} {size/1e9:.3f} GB')
            usage[folder]=size
    print(f'Unique files across these folders: {total/1e9:.3f} GB (hardlinks counted once)')
    disk=shutil.disk_usage(ROOT)
    print(f'Disk available: {disk.free/1e9:.1f} GB')
    if args.report_json:
        args.report_json.write_text(json.dumps({'folder_bytes':usage,'unique_bytes':total,
             'disk_free_bytes':disk.free,'note':'Hardlinked files counted once across folders; decimal GB.'},indent=2)+'\n')


if __name__=='__main__':main()
