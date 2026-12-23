"""Fixed held-out trajectories: stochastic training loss and generated actions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from peft import PeftModel
import torch
from torch.utils.data import DataLoader

from models.modeling_xvla import XVLA
from models.processing_xvla import XVLAProcessor
from project_data import LiberoDataset
from train_lora import amp, inputs, seed_all, validate

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--adapter')
    p.add_argument('--experiment', default='three')
    p.add_argument('--frames', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    seed_all(1234)
    torch.set_num_threads(8)
    model = XVLA.from_pretrained(ROOT / 'models/X-VLA-Pt', local_files_only=True)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.cuda().eval()
    processor = XVLAProcessor.from_pretrained(ROOT / 'models/X-VLA-Pt', local_files_only=True)
    dataset = LiberoDataset(ROOT / f'configs/{args.experiment}_val.json', False, frames_per_episode=args.frames)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    result = {'adapter': args.adapter, 'validation_trajectories': len(dataset.meta['datalist']),
              'frames_per_trajectory': args.frames, 'training_objective': validate(model,loader,processor),
              'action_generation_seed':2026,'denoise_steps':10,
              'xyz_metric':'Mean per-window component RMSE, then macro average across tasks (meters).'}
    per_task = defaultdict(lambda: defaultdict(list))
    pred_all, gt_all = [], []
    # Adapter initialization consumes RNG values; reseed after loading so base,
    # best and final predictions use the same generated-action noise.
    seed_all(2026)
    with torch.no_grad():
        for batch in loader:
            langs = batch['language_instruction']
            x = inputs(batch, processor)
            gt = x.pop('action')
            with amp():
                pred = model.generate_actions(**x, steps=10)
            gt, pred = gt.float().cpu().numpy(), pred.float().cpu().numpy()
            if not np.isfinite(gt).all() or not np.isfinite(pred).all():
                raise RuntimeError('Nonfinite action in offline evaluation')
            pred_all.append(pred[:, :, :10]); gt_all.append(gt[:, :, :10])
            for i, lang in enumerate(langs):
                per_task[lang]['xyz_rmse_m'].append(float(np.sqrt(np.mean((gt[i,:,:3]-pred[i,:,:3])**2))))
                per_task[lang]['rotation6d_rmse'].append(float(np.sqrt(np.mean((gt[i,:,3:9]-pred[i,:,3:9])**2))))
                per_task[lang]['gripper_accuracy'].append(float(np.mean((pred[i,:,9]>.5)==(gt[i,:,9]>.5))))
    result['per_task_generated_action'] = {task:{k:float(np.mean(v)) for k,v in metrics.items()} for task,metrics in per_task.items()}
    result['macro_generated_action'] = {k:float(np.mean([m[k] for m in result['per_task_generated_action'].values()]))
                                        for k in ['xyz_rmse_m','rotation6d_rmse','gripper_accuracy']}
    result['note'] = 'Offline generated-action errors on held-out expert observations; not task success rates.'
    path = Path(args.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2))
    np.savez_compressed(path.with_suffix('.npz'),predictions=np.concatenate(pred_all),targets=np.concatenate(gt_all))
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    main()
