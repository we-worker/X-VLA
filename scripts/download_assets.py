"""Enumerate mirror assets, download with retries, and verify upstream hashes."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import requests
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
ENDPOINT = os.environ.get('HF_ENDPOINT', 'https://hf-mirror.com').rstrip('/')
TASKS = ['milk', 'tomato_sauce', 'butter']
REQUEST_LOCK = threading.Lock()
NEXT_REQUEST = 0.
MIRROR_COOLDOWN = 0.


def wait_for_mirror():
    """Space new requests and share HTTP 429 backoff across workers."""
    global NEXT_REQUEST
    while True:
        with REQUEST_LOCK:
            delay = max(NEXT_REQUEST, MIRROR_COOLDOWN) - time.monotonic()
            if delay <= 0:
                NEXT_REQUEST = time.monotonic() + .5
                return
        time.sleep(min(delay, 1.))


def api(path):
    for attempt in range(6):
        try:
            r = requests.get(f'{ENDPOINT}/api/{path}', timeout=(15, 180))
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            if attempt == 5:
                raise
            time.sleep(min(2 ** attempt, 20))


def digest(path, size, lfs):
    h = hashlib.sha256() if lfs else hashlib.sha1()
    if not lfs:
        h.update(f'blob {size}\0'.encode())
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def download(row, repo, revision, destination, dataset=False):
    target = destination / row['path']
    target.parent.mkdir(parents=True, exist_ok=True)
    size = row['size']
    lfs = row.get('lfs')
    expected = lfs['oid'] if lfs else row['oid']
    if target.exists() and target.stat().st_size == size and digest(target, size, lfs) == expected:
        target.with_name(target.name + '.aria2').unlink(missing_ok=True)
        return str(target)
    if size > 50_000_000 and not row.get('download_action'):
        # Xet bypasses the slow cas-bridge full-file stream on this connection.
        # Endpoint/revision still come from the mirror's upstream metadata.
        os.environ.setdefault('HF_XET_CLIENT_AC_MIN_DOWNLOAD_CONCURRENCY', '16')
        for attempt in range(3):
            try:
                result = Path(hf_hub_download(repo, row['path'], revision=revision,
                    repo_type='dataset' if dataset else 'model', local_dir=destination, endpoint=ENDPOINT))
                if result.stat().st_size == size and digest(result, size, lfs) == expected:
                    print(f'verified {row["path"]} ({size / 1e6:.1f} MB)', flush=True)
                    return str(result)
            except Exception as exc:
                print(f'Xet retry {attempt + 1}: {type(exc).__name__}', flush=True)
                if attempt == 2:
                    raise
                time.sleep(10)
        raise RuntimeError(f'Invalid hash: {target}')
    prefix = 'datasets/' if dataset else ''
    action = row.get('download_action', {})
    url = action.get('href', f'{ENDPOINT}/{prefix}{repo}/resolve/{revision}/{row["path"]}')
    for attempt in range(5):
        if target.exists() and target.stat().st_size > size:
            # A broken resumed response can append duplicate bytes. Appending
            # further cannot repair an oversized file; restart only this asset.
            target.unlink()
            target.with_name(target.name + '.aria2').unlink(missing_ok=True)
        wait_for_mirror()
        command = [
            'aria2c', '--console-log-level=warn', '--summary-interval=0',
            '--file-allocation=none', '--allow-overwrite=true', '--auto-file-renaming=false',
            '--continue=true', '--max-tries=5', '--retry-wait=3', '--connect-timeout=20',
            '--timeout=90', '-x', '8', '-s', '8', '-k', '4M',
            '--check-certificate=true', '-d', str(target.parent), '-o', target.name, url,
        ]
        for key,value in action.get('header',{}).items():
            command.append(f'--header={key}: {value}')
        if size < 50_000_000:
            # A single stream is faster for the small episode files.
            if target.with_name(target.name + '.aria2').exists():
                # Existing segmented downloads must finish with aria2 to fill holes.
                pass
            else:
                command = ['curl', '-f', '-sS', '-L', '--connect-timeout', '15', '--max-time', '180',
                           '-C', '-', '-o', str(target), url]
                for key,value in action.get('header',{}).items():
                    command.extend(['-H', f'{key}: {value}'])
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if result.returncode == 0 and target.stat().st_size == size and digest(target, size, lfs) == expected:
            target.with_name(target.name + '.aria2').unlink(missing_ok=True)
            print(f'verified {row["path"]} ({size / 1e6:.1f} MB)', flush=True)
            return str(target)
        if result.returncode == 0 and target.exists() and target.stat().st_size == size:
            # Correct length but invalid hash cannot be recovered by appending.
            target.unlink()
        actual_size = target.stat().st_size if target.exists() else 0
        if '429' in result.stdout:
            global MIRROR_COOLDOWN
            with REQUEST_LOCK:
                MIRROR_COOLDOWN = max(MIRROR_COOLDOWN, time.monotonic() + 60)
        message=result.stdout.replace(url,'<asset URL>')[-600:]
        print(f'retry {attempt + 1}: {row["path"]}: exit={result.returncode}, '
              f'bytes={actual_size}/{size}; {message}', flush=True)
        time.sleep(3)
    raise RuntimeError(f'Could not download/verify {target}')


def lfs_actions(repo, rows):
    """Use upstream's signed LFS CDN actions without persisting signed URLs."""
    actions={}
    endpoint=f'{ENDPOINT}/datasets/{repo}.git/info/lfs/objects/batch'
    for start in range(0,len(rows),100):
        chunk=rows[start:start+100]
        response=requests.post(endpoint,json={'operation':'download','transfers':['basic'],
            'objects':[{'oid':r['lfs']['oid'],'size':r['size']} for r in chunk]},
            headers={'Accept':'application/vnd.git-lfs+json','Content-Type':'application/vnd.git-lfs+json'},
            timeout=(15,60))
        response.raise_for_status()
        for obj in response.json()['objects']:
            if 'error' in obj:
                raise RuntimeError(f'LFS lookup failed for {obj["oid"]}: {obj["error"]}')
            actions[obj['oid']]=obj['actions']['download']
    return actions


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--all-tasks', action='store_true')
    p.add_argument('--only', choices=['model', 'data', 'both'], default='both')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--transport',choices=['resolve','lfs'],default='resolve')
    args = p.parse_args()
    if args.workers<1:
        p.error('workers must be positive')
    manifest = {}
    jobs = []
    if args.only in ('model', 'both'):
        repo = '2toINF/X-VLA-Pt'
        pinned = ROOT/'reports/download_manifest_both.json'
        previous = json.loads(pinned.read_text()).get('model') if pinned.exists() else None
        rev = previous['revision'] if previous else api(f'models/{repo}')['sha']
        rows = api(f'models/{repo}/tree/{rev}?recursive=true')
        manifest['model'] = {'repo': repo, 'revision': rev, 'files': rows}
        jobs.extend((r, repo, rev, ROOT / 'models/X-VLA-Pt', False) for r in rows
                    if r['type'] == 'file' and not r['path'].startswith('.'))
    if args.only in ('data', 'both'):
        repo = '2toINF/Libero-XVLA-format'
        # revision endpoint gives a small response when blobs are omitted
        cached = ROOT / 'reports/download_manifest_both.json'
        previous = json.loads(cached.read_text()).get('data') if cached.exists() else None
        info = previous or api(f'datasets/{repo}/revision/main')
        rev = info.get('revision', info.get('sha'))
        rows = api(f'datasets/{repo}/tree/{rev}/libero_object?recursive=true&limit=1000')
        rows = [r for r in rows if r['type'] == 'file' and r['path'].endswith('.hdf5')]
        if not args.all_tasks:
            dirs = {f'pick_up_the_{t}_and_place_it_in_the_basket_demo' for t in TASKS}
            rows = [r for r in rows if r['path'].split('/')[1] in dirs]
        if not rows:
            raise RuntimeError('No matching HDF5 trajectories')
        manifest['data'] = {'repo': repo, 'revision': rev, 'files': rows}
        if args.transport=='lfs':
            missing=[]
            for row in rows:
                path=ROOT/'robot_data'/row['path']
                if not path.exists() or path.stat().st_size!=row['size'] or digest(path,row['size'],row['lfs'])!=row['lfs']['oid']:
                    missing.append(row)
            actions=lfs_actions(repo,missing)
            print(f'LFS CDN: {len(missing)} remaining files; verified existing files retained.',flush=True)
            jobs.extend(({**r,'download_action':actions[r['lfs']['oid']]},repo,rev,ROOT/'robot_data',True) for r in missing)
        else:
            jobs.extend((r, repo, rev, ROOT / 'robot_data', True) for r in rows)
    out = ROOT / 'reports' / f'download_manifest_{args.only}.json'
    out.write_text(json.dumps(manifest, indent=2))
    print(f'Download {len(jobs)} files, {sum(j[0]["size"] for j in jobs) / 1e9:.2f} GB from {ENDPOINT}', flush=True)
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(download, *job) for job in jobs]
        for f in concurrent.futures.as_completed(futures):
            f.result()
    print('All files verified.', flush=True)


if __name__ == '__main__':
    main()
