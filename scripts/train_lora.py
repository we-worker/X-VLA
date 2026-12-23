"""Single GPU X-VLA LoRA SFT, held-out validation and resumable checkpoints."""
import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
from peft import LoraConfig, PeftModel, get_peft_model
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from models.modeling_xvla import XVLA
from models.processing_xvla import XVLAProcessor
from project_data import LiberoDataset

ROOT = Path(__file__).resolve().parents[1]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def inputs(batch, processor):
    text = batch.pop('language_instruction')
    batch.update(processor.encode_language(text))
    return {k: v.cuda(non_blocking=True) for k, v in batch.items()}


def amp():
    return torch.autocast('cuda', dtype=torch.bfloat16)


def build_model(base, rank=8, alpha=16, adapter=None, trainable=True):
    model = XVLA.from_pretrained(str(base), local_files_only=True)
    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=trainable)
    else:
        model = get_peft_model(model, LoraConfig(
            r=rank, lora_alpha=alpha, bias='none', target_modules='all-linear',
            modules_to_save=['transformer.soft_prompt_hub', 'transformer.action_encoder', 'transformer.action_decoder']))
    return model.cuda()


@torch.no_grad()
def validate(model, loader, processor, seed=1234):
    was_training = model.training
    model.eval()
    totals, count = {}, 0
    # Same t and noise at every evaluation; preserve the training RNG state.
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        for batch in loader:
            x = inputs(batch, processor)
            with amp():
                losses = model(**x)
            n = len(x['input_ids'])
            for k, v in losses.items():
                totals[k] = totals.get(k, 0.) + v.float().item() * n
            count += n
    model.train(was_training)
    result = {k: v / count for k, v in totals.items()}
    result['loss_total'] = sum(result.values())
    result['samples'] = count
    if not math.isfinite(result['loss_total']):
        raise RuntimeError('Validation produced a nonfinite loss')
    return result


def save(model, optimizer, out, step, best, args, resume_state=False):
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    (out / 'state.json').write_text(json.dumps({'global_step': step, 'best_val_loss': best}, indent=2))
    (out / 'training_args.json').write_text(json.dumps(vars(args), indent=2))
    if resume_state:
        state = {'step': step, 'best': best, 'optimizer': optimizer.state_dict(),
                 'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                 'python_rng': random.getstate(), 'numpy_rng': np.random.get_state()}
        tmp = out / 'trainer_state.tmp'
        torch.save(state, tmp)
        tmp.replace(out / 'trainer_state.pt')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--experiment', choices=['milk', 'three', 'all'], default='three')
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--warmup', type=int, default=100)
    p.add_argument('--eval-interval', type=int, default=250)
    p.add_argument('--val-frames', type=int, default=8)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--alpha', type=int, default=16)
    p.add_argument('--resume', type=str)
    p.add_argument('--output', type=str, required=True)
    args = p.parse_args()
    if min(args.steps, args.batch_size, args.eval_interval, args.val_frames, args.rank) < 1 or args.workers < 0:
        p.error('steps, batch-size, eval-interval, val-frames and rank must be positive; workers cannot be negative')
    out = Path(args.output).resolve()
    if not args.resume and (out / 'metrics.jsonl').exists():
        p.error('This run already has training records; use --resume or a new output directory')
    if args.resume:
        saved = json.loads((Path(args.resume) / 'state.json').read_text())
        if saved['global_step'] >= args.steps:
            print(f"Already reached step {saved['global_step']}; preserved existing results.", flush=True)
            return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable: cannot start real fine-tuning')
    seed_all(args.seed)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    base = ROOT / 'models/X-VLA-Pt'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'args.json').write_text(json.dumps(vars(args), indent=2))
    print('Loading model...', flush=True)
    model = build_model(base, args.rank, args.alpha, args.resume)
    processor = XVLAProcessor.from_pretrained(base, local_files_only=True)
    ntrain = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ntotal = sum(p.numel() for p in model.parameters())
    config = {'trainable_parameters': ntrain, 'total_parameters': ntotal,
              'trainable_percent': 100 * ntrain / ntotal, 'gpu': torch.cuda.get_device_name(),
              'torch': torch.__version__, 'cuda': torch.version.cuda,
              'rank': args.rank, 'alpha': args.alpha, 'precision': 'bf16 autocast, fp32 optimizer weights'}
    print(json.dumps(config), flush=True)
    (out / 'model_info.json').write_text(json.dumps(config, indent=2))
    train = LiberoDataset(ROOT / f'configs/{args.experiment}_train.json', True)
    val = LiberoDataset(ROOT / f'configs/{args.experiment}_val.json', False, frames_per_episode=args.val_frames)
    print(f'{len(train)} training frames, {len(val)} validation frames', flush=True)
    train_paths = set(train.meta['datalist'])
    assert not train_paths.intersection(val.meta['datalist']), 'Trajectory leakage'
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, betas=(.9,.95))
    start, best = 0, float('inf')
    if args.resume:
        state = torch.load(Path(args.resume) / 'trainer_state.pt', map_location='cpu', weights_only=False)
        optim.load_state_dict(state['optimizer'])
        start, best = state['step'], state['best']
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
    g = torch.Generator().manual_seed(args.seed)
    draws = torch.multinomial(train.sample_weights(), args.steps * args.batch_size, replacement=True, generator=g)
    loader = DataLoader(train, batch_size=args.batch_size, sampler=draws[start * args.batch_size:].tolist(),
                        num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0,
                        generator=torch.Generator().manual_seed(args.seed))
    vloader = DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=0)
    writer = SummaryWriter(out / 'tensorboard')
    metrics_path = out / 'metrics.jsonl'

    def emit(kind, step, metrics):
        row = {'kind': kind, 'step': step, **metrics}
        with metrics_path.open('a') as f:
            f.write(json.dumps(row) + '\n')
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                writer.add_scalar(f'{kind}/{key}', value, step)
        writer.flush()
        print(json.dumps(row), flush=True)

    if start == 0:
        baseline = validate(model, vloader, processor)
        best = baseline['loss_total']
        emit('val', 0, baseline)
        (out / 'baseline.json').write_text(json.dumps(baseline, indent=2))
        save(model, optim, out / 'best', 0, best, args)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    tstart = time.perf_counter()
    interval = tstart
    buffer = {}
    buffered_steps = 0
    train_seconds = 0.
    for step, batch in enumerate(loader, start + 1):
        iter_start = time.perf_counter()
        x = inputs(batch, processor)
        ratio = min(1., step / max(1, args.warmup))
        progress = max(0., (step - args.warmup) / max(1, args.steps - args.warmup))
        lr = args.lr * ratio * (.1 + .9 * .5 * (1 + math.cos(math.pi * progress)))
        for group in optim.param_groups:
            group['lr'] = lr
        optim.zero_grad(set_to_none=True)
        with amp():
            losses = model(**x)
            loss = sum(losses.values())
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite loss at {step}: {losses}')
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
        if not torch.isfinite(grad):
            raise RuntimeError(f'Nonfinite gradient at {step}')
        optim.step()
        torch.cuda.synchronize()
        train_seconds += time.perf_counter() - iter_start
        for k, v in {**losses, 'loss_total': loss}.items():
            buffer[k] = buffer.get(k, 0.) + float(v.detach())
        buffered_steps += 1
        if step % 10 == 0 or step == args.steps:
            n = buffered_steps
            emit('train', step, {**{k: v / n for k, v in buffer.items()}, 'lr': lr,
                                'seconds_per_step': (time.perf_counter() - interval) / n,
                                'peak_memory_gb': torch.cuda.max_memory_allocated() / 1e9,
                                'grad_norm': float(grad)})
            buffer.clear()
            buffered_steps = 0
            interval = time.perf_counter()
        if step % args.eval_interval == 0 or step == args.steps:
            metrics = validate(model, vloader, processor)
            emit('val', step, metrics)
            if metrics['loss_total'] < best:
                best = metrics['loss_total']
                save(model, optim, out / 'best', step, best, args)
            save(model, optim, out / 'latest', step, best, args, resume_state=True)
            save(model, optim, out / f'ckpt-{step}', step, best, args)
            interval = time.perf_counter()
    summary = {'completed_steps': args.steps, 'best_val_loss': best,
               'wall_seconds': time.perf_counter() - tstart, 'train_compute_seconds': train_seconds,
               'peak_memory_gb': torch.cuda.max_memory_allocated() / 1e9, **config}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    writer.close()
    print('TRAINING COMPLETE ' + json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
