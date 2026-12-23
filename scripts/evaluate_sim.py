"""Direct local LIBERO rollout, matching upstream image and absolute action logic."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import time

import imageio.v2 as imageio
import numpy as np
from peft import PeftModel
import torch
from scipy.spatial.transform import Rotation

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from models.modeling_xvla import XVLA
from models.processing_xvla import XVLAProcessor
from train_lora import amp, seed_all

ROOT = Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--adapter',help='Omit to evaluate the pretrained base model')
    p.add_argument('--tasks',nargs='+',default=['milk','tomato_sauce','butter'])
    p.add_argument('--episodes',type=int,default=10)
    p.add_argument('--horizon',type=int,default=800)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    if args.episodes < 1 or args.horizon < 1:
        p.error('episodes and horizon must be positive')
    seed_all(42);torch.set_num_threads(8)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    adapter_file=Path(args.adapter)/'adapter_model.safetensors' if args.adapter else ROOT/'models/X-VLA-Pt/model.safetensors'
    with adapter_file.open('rb') as stream:
        weight_hash=hashlib.file_digest(stream,'sha256').hexdigest()
    adapter_path=Path(args.adapter).resolve() if args.adapter else None
    if adapter_path and adapter_path.is_relative_to(ROOT):
        adapter_path=adapter_path.relative_to(ROOT)
    protocol={'adapter':str(adapter_path) if adapter_path else None,
              'weight_sha256':weight_hash,'tasks':args.tasks,'horizon':args.horizon,
              'action_chunk':30,'denoise_steps':10,'warmup_steps':10,
              'seed':'42 + 1000 * task_id + episode','initial_states':'benchmark indices 0 .. episodes-1',
              'mujoco':__import__('mujoco').__version__,'robosuite':__import__('robosuite').__version__}
    protocol_path=out/'protocol.json'
    previous=out/'episodes.jsonl'
    if protocol_path.exists():
        if json.loads(protocol_path.read_text())!=protocol:
            raise ValueError('Output contains a different evaluation protocol or model; choose a new output directory')
    elif previous.exists():
        raise ValueError('Existing episodes have no verifiable protocol; choose a new output directory')
    protocol_path.write_text(json.dumps(protocol,indent=2)+'\n')
    model=XVLA.from_pretrained(ROOT/'models/X-VLA-Pt',local_files_only=True)
    if args.adapter:
        model=PeftModel.from_pretrained(model,args.adapter)
    model.cuda().eval()
    processor=XVLAProcessor.from_pretrained(ROOT/'models/X-VLA-Pt',local_files_only=True)
    suite=benchmark.get_benchmark_dict()['libero_object']()
    results=[]
    if previous.exists():
        results=[json.loads(s) for s in previous.read_text().splitlines()]
    selected_names={suite.get_task(i).name for i in range(suite.n_tasks)
                    if args.tasks==['all'] or suite.get_task(i).name in
                    {f'pick_up_the_{t}_and_place_it_in_the_basket' for t in args.tasks}}
    if not selected_names:
        p.error('No benchmark tasks match --tasks')
    if any(r['task'] not in selected_names or not 0<=r['episode']<args.episodes for r in results):
        raise ValueError('Existing rollout records exceed requested scope; move extra records out before continuing')
    if len({(r['task_id'],r['episode']) for r in results})!=len(results):
        raise ValueError('Duplicate evaluation episodes')
    for task_id in range(suite.n_tasks):
        task=suite.get_task(task_id)
        if args.tasks!=['all'] and task.name not in {f'pick_up_the_{t}_and_place_it_in_the_basket' for t in args.tasks}:
            continue
        states=suite.get_task_init_states(task_id)
        if args.episodes>len(states):
            raise ValueError(f'Only {len(states)} distinct initial states available for {task.name}')
        for episode in range(args.episodes):
            if any(r['task_id']==task_id and r['episode']==episode for r in results):
                continue
            seed_all(42+1000*task_id+episode)
            env=OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file),camera_heights=256,camera_widths=256)
            env.seed(142+episode)
            env.reset()
            obs=env.set_init_state(states[episode])
            for _ in range(10):
                obs,*_=env.step([0,0,0,0,0,0,-1])
            robot=env.env.robots[0]
            robot.controller.use_delta=False
            mat=robot.controller.ee_ori_mat
            proprio=np.concatenate([robot.controller.ee_pos,mat[:,0],mat[:,1],[0.],np.zeros(10)])
            queue=deque();frames=[];success=False;t0=time.perf_counter();queries=0
            task_results=[r for r in results if r['task_id']==task_id]
            # Retain at most one successful and one failed rollout for each task.
            need_video=not any(r['success'] for r in task_results) or not any(not r['success'] for r in task_results)
            with torch.no_grad():
                for step in range(args.horizon):
                    main_view=obs['agentview_image'][::-1,::-1].copy()
                    if need_video and step%4==0:
                        frames.append(main_view)
                    if not queue:
                        x=processor(images=[main_view,obs['robot0_eye_in_hand_image']],language_instruction=task.language)
                        x={k:v.cuda() for k,v in x.items()}
                        x.update(proprio=torch.tensor(proprio,dtype=torch.float32,device='cuda')[None],domain_id=torch.tensor([3],device='cuda'))
                        with amp():
                            a=model.generate_actions(**x,steps=10)[0].float().cpu().numpy()
                        if a.shape!=(30,20):
                            raise RuntimeError(f'Unexpected action shape: {a.shape}')
                        if not np.isfinite(a).all():
                            raise RuntimeError('Nonfinite generated actions')
                        proprio[:9]=a[-1,:9]
                        c1,c2=a[:,3:6],a[:,6:9]
                        b1=c1/(np.linalg.norm(c1,axis=-1,keepdims=True)+1e-6)
                        b2=c2-(b1*c2).sum(-1,keepdims=True)*b1
                        b2/=np.linalg.norm(b2,axis=-1,keepdims=True)+1e-6
                        matrices=np.stack([b1,b2,np.cross(b1,b2)],axis=-1)
                        aa=Rotation.from_matrix(matrices).as_rotvec()
                        commands=np.concatenate([a[:,:3],aa,np.where(a[:,9:]>.5,1.,-1.)[:,:1]],axis=-1)
                        queue.extend(commands)
                        queries+=1
                    obs,reward,done,info=env.step(queue.popleft())
                    if done:
                        success=bool(env.check_success());break
            if frames:
                frames.append(obs['agentview_image'][::-1,::-1].copy())
            env.close()
            row={'task_id':task_id,'task':task.name,'episode':episode,'success':success,
                 'steps':step+1,'queries':queries,'seconds':time.perf_counter()-t0}
            results.append(row)
            with previous.open('a') as f:f.write(json.dumps(row)+'\n')
            if frames and not any(r['success']==success for r in task_results):
                imageio.mimsave(out/f'{task.name}_ep{episode}_{"success" if success else "failure"}.mp4',frames,fps=5)
            print(json.dumps(row),flush=True)
    if len(results)!=len(selected_names)*args.episodes:
        raise RuntimeError('Evaluation did not complete all requested task/episode pairs')
    summary={'adapter':args.adapter,'episodes':len(results),'successes':sum(r['success'] for r in results),
             'per_task':{},'protocol':protocol,'requested_episodes_per_task':args.episodes,
             'note':'Benchmark initial states may overlap demonstration initial conditions. This is not a held-out-initial-state or real-robot success rate.'}
    summary['success_rate']=summary['successes']/max(1,len(results))
    for task in sorted({r['task'] for r in results}):
        subset=[r for r in results if r['task']==task]
        summary['per_task'][task]={'successes':sum(r['success'] for r in subset),'episodes':len(subset),
                                   'success_rate':float(np.mean([r['success'] for r in subset]))}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
