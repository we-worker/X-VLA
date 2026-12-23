"""Audit every episode and split complete trajectories, never neighboring frames."""
import hashlib
import json
from pathlib import Path
import random
from collections import defaultdict
import cv2
import h5py
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
KEYS = ['observation/third_image', 'observation/wrist_image']
TASKS = ['milk', 'tomato_sauce', 'butter']


def main():
    grouped = defaultdict(list)
    audit = []
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--all-tasks', action='store_true')
    args = p.parse_args()
    files = sorted((ROOT / 'robot_data/libero_object').rglob('*.hdf5'))
    selected = {f'pick_up_the_{t}_and_place_it_in_the_basket_demo' for t in TASKS}
    if not args.all_tasks:
        files = [p for p in files if p.parent.name in selected]
    if not files:
        raise RuntimeError('Download trajectories first')
    manifests = [ROOT / 'reports/download_manifest_data.json', ROOT / 'reports/download_manifest_both.json'] if args.all_tasks else [ROOT / 'reports/download_manifest_both.json']
    manifest = next((p for p in manifests if p.exists()), None)
    expected = {}
    if manifest:
        expected = {str(ROOT / 'robot_data' / r['path']): r['size']
                    for r in json.loads(manifest.read_text())['data']['files']
                    if args.all_tasks or r['path'].split('/')[1] in selected}
        for path, size in expected.items():
            if not Path(path).exists() or Path(path).stat().st_size != size:
                raise RuntimeError(f'Download is not complete: {path}')
    for path in files:
        # aria2 may still be downloading a file: require absence of its control file.
        if path.with_name(path.name + '.aria2').exists():
            raise RuntimeError(f'Incomplete download: {path}')
        with h5py.File(path) as f:
            for k in ['language_instruction', 'abs_action_6d', *KEYS]:
                assert k in f, (path, k)
            a = f['abs_action_6d'][()]
            assert a.ndim == 2 and a.shape[1] == 10 and len(a) > 11, path
            assert np.isfinite(a).all(), path
            # LIBERO uses concatenated columns, not interleaved matrix entries.
            c1, c2 = a[:, 3:6], a[:, 6:9]
            assert np.allclose(np.linalg.norm(c1, axis=1), 1, atol=1e-3), path
            assert np.allclose(np.linalg.norm(c2, axis=1), 1, atol=1e-3), path
            assert np.max(np.abs((c1 * c2).sum(1))) < 1e-3, path
            lengths = [len(f[k]) for k in KEYS]
            assert min(lengths) >= len(a) - 8, path
            for key in KEYS:
                for idx in [1, len(a) // 2, len(a) - 2]:
                    assert cv2.imdecode(f[key][idx], cv2.IMREAD_COLOR) is not None, (path, key, idx)
            instruction = f['language_instruction'][()].decode()
            audit.append({'path': str(path.relative_to(ROOT)), 'frames': len(a),
                          'image_frames': lengths, 'instruction': instruction})
        grouped[path.parent.name].append(path.resolve())
    splits = {}
    for name, paths in sorted(grouped.items()):
        seed = 42 + int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
        random.Random(seed).shuffle(paths)
        n = max(1, round(len(paths) * 0.2))
        splits[name] = {'train': paths[n:], 'val': paths[:n]}
    report = {'seed': 42, 'split_unit': 'complete trajectory', 'episodes': audit, 'tasks': {}}
    for name, split in splits.items():
        report['tasks'][name] = {k: len(v) for k, v in split.items()}
    configs = {'milk': ['milk'], 'three': TASKS}
    if len(splits) == 10:
        configs['all'] = None
    for label, names in configs.items():
        include = set(splits) if names is None else {f'pick_up_the_{t}_and_place_it_in_the_basket_demo' for t in names}
        if not include <= set(splits):
            continue
        for part in ['train', 'val']:
            paths = [str(p.relative_to(ROOT)) for task in sorted(include) for p in splits[task][part]]
            meta = {'dataset_name': 'libero', 'language_instruction_key': 'language_instruction',
                    'observation_key': KEYS, 'datalist': paths}
            (ROOT / f'configs/{label}_{part}.json').write_text(json.dumps(meta, indent=2))
    name = 'data_audit_all.json' if args.all_tasks else 'data_audit.json'
    (ROOT / 'reports' / name).write_text(json.dumps(report, indent=2))
    # A contact sheet uses exactly the official decoder's channel convention.
    imgs = []
    for name in sorted(splits):
        p = splits[name]['train'][0]
        with h5py.File(p) as f:
            views = [cv2.imdecode(f[k][1], cv2.IMREAD_COLOR) for k in KEYS]
        imgs.append(np.concatenate(views, axis=1))
    name = 'data_views_all.png' if args.all_tasks else 'data_views.png'
    Image.fromarray(np.concatenate(imgs, axis=0)).save(ROOT / 'reports' / name)
    print(json.dumps(report['tasks'], indent=2))


if __name__ == '__main__':
    main()
