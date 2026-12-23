"""Reload best/final adapters, reproduce held-out loss, then permit pruning."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models.processing_xvla import XVLAProcessor
from project_data import LiberoDataset
from train_lora import ROOT, build_model, seed_all, validate


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    run=args.run.resolve()
    summary=json.loads((run/'summary.json').read_text())
    config=json.loads((run/'args.json').read_text())
    records=[json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines()]
    val=LiberoDataset(ROOT/f"configs/{config['experiment']}_val.json",False,
                      frames_per_episode=config['val_frames'])
    loader=DataLoader(val,batch_size=config['batch_size'],shuffle=False,num_workers=0)
    processor=XVLAProcessor.from_pretrained(ROOT/'models/X-VLA-Pt',local_files_only=True)
    checks={}
    for label in ('best','latest'):
        seed_all(1234)
        adapter=run/label
        state=json.loads((adapter/'state.json').read_text())
        step=state['global_step']
        reference=next(r for r in records if r['kind']=='val' and r['step']==step)
        model=build_model(ROOT/'models/X-VLA-Pt',adapter=adapter,trainable=False)
        actual=validate(model,loader,processor)
        if abs(actual['loss_total']-reference['loss_total'])>1e-4:
            raise RuntimeError(f'{label}: reloaded validation differs: {actual} != {reference}')
        with (adapter/'adapter_model.safetensors').open('rb') as stream:
            sha=hashlib.file_digest(stream,'sha256').hexdigest()
        checks[label]={'global_step':step,'loss_total':actual['loss_total'],
                       'samples':actual['samples'],'adapter_sha256':sha,'reload':'passed'}
        del model
        torch.cuda.empty_cache()
    trainer=torch.load(run/'latest/trainer_state.pt',map_location='cpu',weights_only=False)
    assert trainer['step']==summary['completed_steps']==checks['latest']['global_step']
    assert trainer['optimizer']['state'], 'Missing optimizer state for continuation'
    report={'verified':True,'checks':checks,'optimizer_state':'present',
            'note':'Best and final adapters reloaded against local base; fixed held-out loss reproduced within 1e-4.'}
    (run/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
