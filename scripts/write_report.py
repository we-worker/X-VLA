"""Build the final report exclusively from verified local experiment results."""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]


def load(path):
    return json.loads((ROOT/path).read_text())


def task_label(name):
    return name.removeprefix('pick_up_the_').removesuffix('_and_place_it_in_the_basket').replace('_',' ')


def main():
    runs={name:load(f'outputs/{name}_lora/summary.json') for name in ('milk','three','all')}
    checks={name:load(f'outputs/{name}_lora/verification.json') for name in runs}
    for name in runs:
        assert checks[name]['verified'] is True
        assert checks[name]['checks']['latest']['global_step']==runs[name]['completed_steps']
    sims={name:load(f'reports/{name}_sim/summary.json') for name in ('three','all')}
    for name,expected in [('three',150),('all',100)]:
        assert sims[name]['episodes']==expected
        assert sims[name]['protocol']['weight_sha256']==checks[name]['checks']['best']['adapter_sha256']
    data=load('reports/data_audit_all.json')
    storage=load('reports/storage.json')
    best={name:load(f'reports/{name}_offline.json') for name in ('three','all')}
    baseline={name:load(f'reports/base_{name}_offline.json') for name in ('three','all')}
    names={'milk':'A：仅牛奶','three':'B：三类物品','all':'C：全部十类'}
    lines=['# X-VLA 家庭物品收纳：本机实验结果','',
           f"已完成独立的单类、三类和十类 LoRA 微调。三类仿真 {sims['three']['successes']}/150，十类仿真 {sims['all']['successes']}/100。结果来自本机实际训练与 LIBERO rollout。",'',
           '## 可直接使用的模型','',
           '- 十类推荐模型：`outputs/all_lora/best/`；继续训练使用 `outputs/all_lora/latest/`。',
           '- 三类模型：`outputs/three_lora/best/`；单类模型：`outputs/milk_lora/best/`。',
           '- 基础权重仅一份：`models/X-VLA-Pt/model.safetensors`，使用用户提供的文件重命名而来，SHA256 已验证。',
           '- LoRA 需要与本目录基础模型一起加载；`scripts/evaluate_sim.py` 展示完整加载与控制流程。','',
           '## 训练配置和实测','',
           '模型为官方 X-VLA-Pt（约 0.9B）。LoRA rank 8、alpha 16、target_modules=all-linear；同时训练 soft prompt 和动作 encoder/decoder。采用动作监督行为克隆及官方 Flow Matching 目标，无在线强化学习。', '',
           f"GPU：{runs['all']['gpu']}，96GB；PyTorch {runs['all']['torch']}，CUDA {runs['all']['cuda']}。batch size 8；BF16 autocast、FP32 参数与优化器。可训练参数 {runs['all']['trainable_parameters']:,}，占 PEFT 包装后模型参数的 {runs['all']['trainable_percent']:.2f}%。",'',
           'AdamW：初始学习率 1e-4，betas=(0.9, 0.95)，weight_decay=0.01，梯度裁剪 1.0；线性 warmup 后余弦下降至初始学习率的 10%。单类 warmup 50 步，其余正式训练 100 步。随机种子 42。', '',
           '| 实验 | 步数 | 训练前验证 Loss | 最佳验证 Loss | 最佳步数 | 训练及过程验证/保存耗时 | PyTorch 峰值分配显存 |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name,s in runs.items():
        initial=load(f'outputs/{name}_lora/baseline.json')['loss_total']
        c=checks[name]['checks']['best']
        lines.append(f"| {names[name]} | {s['completed_steps']:,} | {initial:.4f} | {c['loss_total']:.4f} | {c['global_step']:,} | {s['wall_seconds']/60:.2f} 分钟 | {s['peak_memory_gb']:.2f} GB |")
    lines += ['', '耗时不包含下载、模型载入和首次验证。峰值为 torch.cuda.max_memory_allocated 的十进制 GB，未包含驱动、桌面等其他占用；这是本机 RTX PRO 6000 的实测，不能直接当作 RTX 4090 的速度。三个实验数据量和步数不同，不能作为仅改变 LoRA 配置的消融实验。', '',
              '另完成了 100 步连通性试训练，重载验证通过后已清理试训练 adapter，避免留下临时模型。三个正式实验均重新加载 best/latest，复现固定验证损失，并确认 latest 中的优化器状态可读取，见各 run 的 `verification.json`。', '',
              '![三类学习曲线](../outputs/three_lora/learning_curves.png)',
              '![十类学习曲线](../outputs/all_lora/learning_curves.png)', '',
              '## 数据与独立轨迹验证','',
              '使用官方转换后的 LIBERO-Object HDF5；全部文件按固定 revision 与上游 SHA256 校验。按任务分层，以完整轨迹划分约 80% 训练、20% 验证，种子由 42 和任务名称哈希决定；不存在同一轨迹的相邻帧跨训练/验证集。', '',
              '| 任务 | 训练轨迹 | 验证轨迹 |', '| --- | ---: | ---: |']
    for name,counts in data['tasks'].items():
        lines.append(f"| {task_label(name.removesuffix('_demo'))} | {counts['train']} | {counts['val']} |")
    total_train=sum(v['train'] for v in data['tasks'].values())
    total_val=sum(v['val'] for v in data['tasks'].values())
    lines += [f'| 总计 | {total_train} | {total_val} |', '',
              '验证每条轨迹固定抽取 8 个可用时间点，固定 Flow Matching 的随机时间及噪声。Loss 为按帧平均的加权训练目标；XYZ 动作误差先在每个 30 动作窗口计算分量 RMSE，再按任务宏平均。旋转 6D RMSE 是表示误差，并非旋转角度。夹爪按 0.5 阈值计算准确率。', '',
              '| 数据范围 / 模型 | 验证目标 Loss | 宏平均窗口 XYZ RMSE | 旋转 6D RMSE | 夹爪准确率 |',
              '| --- | ---: | ---: | ---: | ---: |']
    for name in ('three','all'):
        for label,obj in [('基础模型',baseline[name]),('微调最佳模型',best[name])]:
            m=obj['macro_generated_action']
            lines.append(f"| {names[name]} / {label} | {obj['training_objective']['loss_total']:.4f} | {m['xyz_rmse_m']*100:.2f} cm | {m['rotation6d_rmse']:.4f} | {m['gripper_accuracy']*100:.2f}% |")
    lines += ['', '这些是专家观察上的离线动作指标，不能等同于任务成功率。逐任务数据和预测/目标压缩数组见 `reports/*offline.json`、`reports/*offline.npz`。', '',
              '## LIBERO 实际仿真','',
              '十类模型按用户要求每任务运行官方前 10 个初始状态，共 100 次；三类模型之前已完成每类 50 次，共 150 次。每次先执行 10 步稳定，最多 800 个控制步，每次预测 30 个绝对末端执行器动作，10 次去噪，按官方约定转换图像和旋转 6D。每次 rollout 单独固定随机种子；成功由环境 check_success 确认。', '',
              '| 任务 | 三类模型 | 十类模型 |', '| --- | ---: | ---: |']
    for task,stats in sims['all']['per_task'].items():
        smaller=sims['three']['per_task'].get(task)
        a=f"{smaller['successes']}/{smaller['episodes']}" if smaller else '—'
        lines.append(f"| {task_label(task)} | {a} | {stats['successes']}/{stats['episodes']} |")
    lines += [f"| 总计 | {sims['three']['successes']}/150 ({100*sims['three']['success_rate']:.2f}%) | {sims['all']['successes']}/100 ({100*sims['all']['success_rate']:.2f}%) |", '',
              '![十类任务成功率及 Wilson 95% 区间](task_success.png)', '',
              '仿真使用 MuJoCo 3.2.7、robosuite 1.4.0；MuJoCo 版本与官方旧环境不同。仿真初始状态可能与演示的初始条件重叠，因此这里报告的是本地基准任务成功率，不是未见场景泛化率，也未进行真实机器人测试。官方 Adapter 的成绩不计入本项目。', '',
              '逐次结果：`reports/three_sim/episodes.jsonl`、`reports/all_sim/episodes.jsonl`；模型哈希和完整协议见对应 `protocol.json`。视频每任务最多保留一个成功和一个失败案例。']
    if (ROOT/'reports/base_three_sim/summary.json').exists():
        base_sim=load('reports/base_three_sim/summary.json')
        small_rows=[json.loads(s) for s in (ROOT/'reports/three_sim/episodes.jsonl').read_text().splitlines()]
        paired=[r for r in small_rows if r['episode']<10]
        lines += ['', f"基础模型另完成三类各 10 次对照：{base_sim['successes']}/{base_sim['episodes']}；三类微调模型在相同的前 10 个初始状态和随机种子上为 {sum(r['success'] for r in paired)}/{len(paired)}。完整对照记录见 `reports/base_three_sim/`。"]
    if (ROOT/'reports/all_sim/evaluation_scope.json').exists():
        scope=load('reports/all_sim/evaluation_scope.json')
        extra_count=scope.get('additional_rollouts_deleted',scope.get('additional_episodes_completed_before_scope_change',0))
        lines += ['', f"初始评测进程因运行范围调整曾记录 {extra_count} 条额外 rollout；应用户要求已删除这些超出范围的原始记录和视频。当前主结果仅包含每类 episode 0..9，共 100 次。范围和清理记录见 `evaluation_scope.json`、`cleanup.json`。"]
    failures=[]
    for path in sorted((ROOT/'reports/all_sim').glob('*failure.mp4')):
        failures.append(f'- [{path.stem}]({path.relative_to(ROOT/"reports")})')
    if failures:
        lines += ['', '失败案例视频（episode 编号见文件名）：', '', *failures]
    failed_rows=[json.loads(s) for s in (ROOT/'reports/all_sim/episodes.jsonl').read_text().splitlines() if not json.loads(s)['success']]
    if failed_rows:
        lines += ['', '失败按任务和 episode 精确记录，便于重新运行及进一步诊断：', '',
                  '| 任务 | 未成功 episode（从 0 开始） |','| --- | --- |']
        for task in sorted({r['task'] for r in failed_rows}):
            lines.append(f"| {task_label(task)} | {', '.join(str(r['episode']) for r in failed_rows if r['task']==task)} |")
        lines += ['', '上述记录只能确认在步数上限内没有满足目标；抓取、碰撞或放置偏差的具体原因应结合对应视频判断。']
    lines += ['', '## 复现与存储','', '```bash','source env.sh',
              'python scripts/evaluate_sim.py --adapter outputs/all_lora/best --tasks all \\',
              '  --episodes 10 --output reports/all_sim',
              'python scripts/evaluate_offline.py --experiment all --adapter outputs/all_lora/best \\',
              '  --output reports/all_offline.json',
              'tensorboard --logdir outputs --host 127.0.0.1 --port 6007','```', '',
              '已有相同仿真协议和权重的输出会跳过已完成 episode；若需完整重跑，请使用新的临时输出目录，检查完再清理。', '',
              f"项目主要目录共 {storage['unique_bytes']/1e9:.2f} GB（硬链接跨目录只计一次），详见 `reports/storage.json`。中间 ckpt-N 已在最终检查后删除；正式模型保留 best、latest 和一份优化器状态。重复基础权重、下载临时文件及未使用安装缓存已清理。", '',
              '环境、模型、数据、缓存都位于项目目录内。依赖锁定在 `requirements.lock.txt`；源码版本和下载哈希清单位于 `reports/source_versions.json`、`reports/download_manifest_*.json`。LIBERO 初始状态文件仅对官方可信资源使用 weights_only=False，以兼容 PyTorch 2.8。', '',
              '官方来源：[X-VLA](https://github.com/2toinf/X-VLA)、[X-VLA-Pt](https://huggingface.co/2toINF/X-VLA-Pt)、[LIBERO 格式数据](https://huggingface.co/datasets/2toINF/Libero-XVLA-format)、[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)。', '']
    (ROOT/'reports/RESULTS.md').write_text('\n'.join(lines))
    # Wilson intervals show sampling uncertainty instead of implying certainty
    # from a finite number of successful trials.
    tasks=list(sims['all']['per_task'])
    rates=[];lower=[];upper=[];annotations=[]
    for task in tasks:
        s=sims['all']['per_task'][task];n=s['episodes'];v=s['successes']/n;z=1.959963984540054
        den=1+z*z/n;center=(v+z*z/(2*n))/den
        half=z*math.sqrt(v*(1-v)/n+z*z/(4*n*n))/den
        rates.append(100*v);lower.append(max(0,100*(v-center+half)));upper.append(max(0,100*(center+half-v)))
        annotations.append(f"{s['successes']}/{n}")
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    bars=ax.barh([task_label(t) for t in tasks],rates,xerr=[lower,upper],color='#26766e',capsize=3)
    for bar,text in zip(bars,annotations):
        ax.text(103,bar.get_y()+bar.get_height()/2,text,va='center',fontsize=9)
    ax.set(xlim=(0,113),xlabel='Task success rate (%) — bars: Wilson 95% interval',title='Fine-tuned X-VLA: LIBERO-Object, 10 rollouts per task')
    ax.set_xticks([0,20,40,60,80,100]);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    fig.savefig(ROOT/'reports/task_success.png',dpi=160)
    plt.close(fig)
    summary={'total_trajectories':total_train+total_val,'train':total_train,'val':total_val,
             'tasks':data['tasks'],'split_unit':'complete trajectory','seed':42}
    (ROOT/'reports/data_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('Wrote reports/RESULTS.md and reports/task_success.png from verified measurements.')


if __name__=='__main__':
    main()
