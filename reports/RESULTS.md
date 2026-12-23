# X-VLA 家庭物品收纳：本机实验结果

已完成独立的单类、三类和十类 LoRA 微调。三类仿真 150/150，十类仿真 99/100。结果来自本机实际训练与 LIBERO rollout。

## 可直接使用的模型

- 十类推荐模型：`outputs/all_lora/best/`；继续训练使用 `outputs/all_lora/latest/`。
- 三类模型：`outputs/three_lora/best/`；单类模型：`outputs/milk_lora/best/`。
- 基础权重仅一份：`models/X-VLA-Pt/model.safetensors`，使用用户提供的文件重命名而来，SHA256 已验证。
- LoRA 需要与本目录基础模型一起加载；`scripts/evaluate_sim.py` 展示完整加载与控制流程。

## 训练配置和实测

模型为官方 X-VLA-Pt（约 0.9B）。LoRA rank 8、alpha 16、target_modules=all-linear；同时训练 soft prompt 和动作 encoder/decoder。采用动作监督行为克隆及官方 Flow Matching 目标，无在线强化学习。

GPU：NVIDIA RTX PRO 6000 Blackwell Workstation Edition，96GB；PyTorch 2.8.0+cu128，CUDA 12.8。batch size 8；BF16 autocast、FP32 参数与优化器。可训练参数 11,868,760，占 PEFT 包装后模型参数的 1.33%。

AdamW：初始学习率 1e-4，betas=(0.9, 0.95)，weight_decay=0.01，梯度裁剪 1.0；线性 warmup 后余弦下降至初始学习率的 10%。单类 warmup 50 步，其余正式训练 100 步。随机种子 42。

| 实验 | 步数 | 训练前验证 Loss | 最佳验证 Loss | 最佳步数 | 训练及过程验证/保存耗时 | PyTorch 峰值分配显存 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A：仅牛奶 | 500 | 48.3766 | 0.8462 | 500 | 1.19 分钟 | 16.08 GB |
| B：三类物品 | 3,000 | 47.6536 | 0.3381 | 2,750 | 7.35 分钟 | 16.08 GB |
| C：全部十类 | 5,000 | 46.0939 | 0.2632 | 4,500 | 14.14 分钟 | 16.08 GB |

耗时不包含下载、模型载入和首次验证。峰值为 torch.cuda.max_memory_allocated 的十进制 GB，未包含驱动、桌面等其他占用；这是本机 RTX PRO 6000 的实测，不能直接当作 RTX 4090 的速度。三个实验数据量和步数不同，不能作为仅改变 LoRA 配置的消融实验。

另完成了 100 步连通性试训练，重载验证通过后已清理试训练 adapter，避免留下临时模型。三个正式实验均重新加载 best/latest，复现固定验证损失，并确认 latest 中的优化器状态可读取，见各 run 的 `verification.json`。

![三类学习曲线](../outputs/three_lora/learning_curves.png)
![十类学习曲线](../outputs/all_lora/learning_curves.png)

## 数据与独立轨迹验证

使用官方转换后的 LIBERO-Object HDF5；全部文件按固定 revision 与上游 SHA256 校验。按任务分层，以完整轨迹划分约 80% 训练、20% 验证，种子由 42 和任务名称哈希决定；不存在同一轨迹的相邻帧跨训练/验证集。

| 任务 | 训练轨迹 | 验证轨迹 |
| --- | ---: | ---: |
| alphabet soup | 34 | 9 |
| bbq sauce | 37 | 9 |
| butter | 36 | 9 |
| chocolate pudding | 40 | 10 |
| cream cheese | 36 | 9 |
| ketchup | 35 | 9 |
| milk | 35 | 9 |
| orange juice | 36 | 9 |
| salad dressing | 38 | 9 |
| tomato sauce | 34 | 8 |
| 总计 | 361 | 90 |

验证每条轨迹固定抽取 8 个可用时间点，固定 Flow Matching 的随机时间及噪声。Loss 为按帧平均的加权训练目标；XYZ 动作误差先在每个 30 动作窗口计算分量 RMSE，再按任务宏平均。旋转 6D RMSE 是表示误差，并非旋转角度。夹爪按 0.5 阈值计算准确率。

| 数据范围 / 模型 | 验证目标 Loss | 宏平均窗口 XYZ RMSE | 旋转 6D RMSE | 夹爪准确率 |
| --- | ---: | ---: | ---: | ---: |
| B：三类物品 / 基础模型 | 47.6536 | 19.64 cm | 0.6754 | 47.74% |
| B：三类物品 / 微调最佳模型 | 0.3381 | 1.86 cm | 0.0472 | 94.24% |
| C：全部十类 / 基础模型 | 46.0939 | 18.99 cm | 0.6897 | 47.65% |
| C：全部十类 / 微调最佳模型 | 0.2632 | 1.66 cm | 0.0418 | 94.70% |

这些是专家观察上的离线动作指标，不能等同于任务成功率。逐任务数据和预测/目标压缩数组见 `reports/*offline.json`、`reports/*offline.npz`。

## LIBERO 实际仿真

十类模型按用户要求每任务运行官方前 10 个初始状态，共 100 次；三类模型之前已完成每类 50 次，共 150 次。每次先执行 10 步稳定，最多 800 个控制步，每次预测 30 个绝对末端执行器动作，10 次去噪，按官方约定转换图像和旋转 6D。每次 rollout 单独固定随机种子；成功由环境 check_success 确认。

| 任务 | 三类模型 | 十类模型 |
| --- | ---: | ---: |
| alphabet soup | — | 10/10 |
| bbq sauce | — | 9/10 |
| butter | 50/50 | 10/10 |
| chocolate pudding | — | 10/10 |
| cream cheese | — | 10/10 |
| ketchup | — | 10/10 |
| milk | 50/50 | 10/10 |
| orange juice | — | 10/10 |
| salad dressing | — | 10/10 |
| tomato sauce | 50/50 | 10/10 |
| 总计 | 150/150 (100.00%) | 99/100 (99.00%) |

![十类任务成功率及 Wilson 95% 区间](task_success.png)

仿真使用 MuJoCo 3.2.7、robosuite 1.4.0；MuJoCo 版本与官方旧环境不同。仿真初始状态可能与演示的初始条件重叠，因此这里报告的是本地基准任务成功率，不是未见场景泛化率，也未进行真实机器人测试。官方 Adapter 的成绩不计入本项目。

逐次结果：`reports/three_sim/episodes.jsonl`、`reports/all_sim/episodes.jsonl`；模型哈希和完整协议见对应 `protocol.json`。视频每任务最多保留一个成功和一个失败案例。

基础模型另完成三类各 10 次对照：0/30；三类微调模型在相同的前 10 个初始状态和随机种子上为 30/30。完整对照记录见 `reports/base_three_sim/`。

初始评测进程因运行范围调整曾记录 194 条额外 rollout；应用户要求已删除这些超出范围的原始记录和视频。当前主结果仅包含每类 episode 0..9，共 100 次。范围和清理记录见 `evaluation_scope.json`、`cleanup.json`。

失败案例视频（episode 编号见文件名）：

- [pick_up_the_bbq_sauce_and_place_it_in_the_basket_ep9_failure](all_sim/pick_up_the_bbq_sauce_and_place_it_in_the_basket_ep9_failure.mp4)

失败按任务和 episode 精确记录，便于重新运行及进一步诊断：

| 任务 | 未成功 episode（从 0 开始） |
| --- | --- |
| bbq sauce | 9 |

上述记录只能确认在步数上限内没有满足目标；抓取、碰撞或放置偏差的具体原因应结合对应视频判断。

## 复现与存储

```bash
source env.sh
python scripts/evaluate_sim.py --adapter outputs/all_lora/best --tasks all \
  --episodes 10 --output reports/all_sim
python scripts/evaluate_offline.py --experiment all --adapter outputs/all_lora/best \
  --output reports/all_offline.json
tensorboard --logdir outputs --host 127.0.0.1 --port 6007
```

已有相同仿真协议和权重的输出会跳过已完成 episode；若需完整重跑，请使用新的临时输出目录，检查完再清理。

项目主要目录共 16.33 GB（硬链接跨目录只计一次），详见 `reports/storage.json`。中间 ckpt-N 已在最终检查后删除；正式模型保留 best、latest 和一份优化器状态。重复基础权重、下载临时文件及未使用安装缓存已清理。

环境、模型、数据、缓存都位于项目目录内。依赖锁定在 `requirements.lock.txt`；源码版本和下载哈希清单位于 `reports/source_versions.json`、`reports/download_manifest_*.json`。LIBERO 初始状态文件仅对官方可信资源使用 weights_only=False，以兼容 PyTorch 2.8。

官方来源：[X-VLA](https://github.com/2toinf/X-VLA)、[X-VLA-Pt](https://huggingface.co/2toINF/X-VLA-Pt)、[LIBERO 格式数据](https://huggingface.co/datasets/2toINF/Libero-XVLA-format)、[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)。
