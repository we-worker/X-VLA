# X-VLA 家庭物品抓取入篮 LoRA 微调

使用官方 X-VLA-Pt 0.88B 权重与 LIBERO-Object 的完整演示轨迹，按语言指令学习绝对末端执行器动作。原项目说明见 [上游 README](README.upstream.md)。

实测结果、数据划分、模型路径与成功率见 [实验报告](reports/RESULTS.md)。各实验的 `summary.json`、`verification.json` 和逐次仿真记录是原始依据。

## 十类任务权重与快速评估

| LoRA 适配器 | 步数 | 验证损失 | LIBERO-Object 仿真 |
| --- | ---: | ---: | ---: |
| [最终权重](outputs/all_lora/latest) | 5000 | 0.2724 | 未评测 |
| [推荐推理权重](outputs/all_lora/best) | 4500 | 0.2632 | 99/100 |

两个目录均包含完整的 PEFT 适配器与配置。基础模型使用 `2toINF/X-VLA-Pt`，版本见 [下载清单](reports/download_manifest_both.json)。训练数据、优化器状态和单类、三类对照实验的权重保留在训练服务器上。仅运行仿真无需下载演示数据。

在 Linux 上准备 Python 3.12、uv、Git、patch、curl、aria2 和支持 CUDA 的显卡，然后在仓库根目录运行以下命令。

```bash
sha256sum -c outputs/all_lora/SHA256SUMS
bash scripts/setup.sh
source env.sh
python scripts/download_assets.py --only model
python scripts/evaluate_sim.py --adapter outputs/all_lora/best --tasks all --episodes 10 --output reports/all_rerun
```

切换至最终权重时，将参数改为 `--adapter outputs/all_lora/latest --output reports/final_rerun`。安装脚本会获取固定版本的 LIBERO 并应用 PyTorch 兼容补丁。下文训练命令用于自行训练，请使用新的输出目录以保留已有权重。续训还需要本地训练生成的 `trainer_state.pt`。

## 目录

| 路径 | 内容 |
| --- | --- |
| `models/`、`datasets/` | 官方模型源码，保留原训练脚本作参考 |
| `LIBERO/` | 官方仿真代码、资产与初始状态 |
| `.venv/` | 独立 Python 环境 |
| `.cache/`、`tmp/` | 可清理的安装与下载缓存 |
| `models/X-VLA-Pt/` | 唯一一份预训练基础权重 |
| `robot_data/libero_object/` | 官方转换好的 HDF5 演示 |
| `configs/` | 按完整轨迹划分的训练和验证索引 |
| `scripts/` | 本项目的数据审计、LoRA 训练、离线和仿真评估 |
| `outputs/` | 各实验 LoRA、指标、TensorBoard 和学习曲线 |
| `reports/` | 数据哈希清单、硬件验证与最终报告 |
| `logs/` | 当前任务日志 |

## 环境与下载

本机为 RTX PRO 6000 Blackwell 96GB，使用 PyTorch 2.8.0 + CUDA 12.8、Python 3.12。CUDA 驱动已预先安装；本项目不修改系统驱动。完整环境版本记录在 `requirements.lock.txt`。

```bash
source env.sh
# 默认 hf-mirror.com，Python 包默认使用清华镜像；全部位于本目录。
python scripts/download_assets.py --only both --workers 4
python scripts/prepare_data.py
```

下载清单记录固定 revision、文件大小与上游 SHA256/git blob hash。断线后运行相同命令继续。

遇到镜像 resolve 接口限流，可使用 LFS CDN；它通过镜像获取上游签名下载地址，并保留相同的哈希校验：

```bash
python scripts/download_assets.py --only data --all-tasks --workers 8 --transport lfs
```

已校验的完整文件会跳过；不完整文件继续传输。不要同时运行两个下载器写入同一数据目录。

## 训练

```bash
source env.sh
python scripts/train_lora.py --experiment three --steps 100 --batch-size 8 \
  --warmup 10 --eval-interval 100 --output outputs/three_smoke
python scripts/train_lora.py --experiment milk --steps 500 --batch-size 8 \
  --warmup 50 --output outputs/milk_lora
python scripts/train_lora.py --experiment three --steps 3000 --batch-size 8 \
  --output outputs/three_lora
# 从最后一次保存处恢复同一计划（steps、batch-size、seed 保持相同）
python scripts/train_lora.py --experiment three --steps 3000 --batch-size 8 \
  --resume outputs/three_lora/latest --output outputs/three_lora
```

LoRA 默认 rank 8、alpha 16，覆盖线性层，并训练 soft prompts 与动作 encoder/decoder。保留官方动作监督目标；这不是文本交叉熵训练。验证 loss 是动作训练目标，不能作为机器人任务成功率。验证使用每条完整保留轨迹上固定的 8 个时间点，评测时固定随机噪声。训练采样在任务、轨迹和时间点上分层平衡。

训练期间保存 `ckpt-N/`、`best/` 和带优化器/RNG 状态的 `latest/`。恢复后任务顺序可复现；多 worker 图像增强流受 worker 预取影响，不承诺逐比特相同。训练完成、重新加载评估通过后，删除 `ckpt-N/`，最终只保留最佳、最终及日志。基础权重不会复制到每个检查点。

## 评估

```bash
source env.sh
python scripts/evaluate_offline.py --experiment three \
  --adapter outputs/three_lora/best --output reports/three_offline.json
python scripts/evaluate_sim.py --adapter outputs/three_lora/best \
  --episodes 50 --output reports/three_sim
python scripts/plot_results.py outputs/three_lora
tensorboard --logdir outputs --host 127.0.0.1 --port 6007
```

仿真采用官方初始状态、800 步上限、30 动作开放环执行、10 次去噪；每个任务最多保存一个成功和一个失败视频，逐次记录成功与失败。每个 episode 使用独立固定种子，断点恢复会校验模型哈希和协议。使用本目录已有评测输出时跳过已完成的 episode；完整重跑请选择新输出目录。MuJoCo 3.2.7 是为兼容本机 Python 3.12 选择的版本，与官方旧环境不同，结果需注明版本。基准初始状态可能与演示条件重叠，不能解释为未见场景或实机成功率。

数据中 JPEG 的颜色约定必须使用官方 `cv2.imdecode` 后直接转 PIL；不要额外交换通道。主相机训练和仿真保留原约定。LIBERO 的旋转 6D 是 `[旋转矩阵第一列, 第二列]`，与通用 handler 中交错排列的工具不同。`project_data.py` 已与官方加载器抽样逐比特比较。LIBERO 的初始状态加载显式使用 `weights_only=False`，仅用于本目录官方源代码附带的初始状态文件，以兼容 PyTorch 2.8。

## 扩展到 10 类

```bash
source env.sh
python scripts/download_assets.py --only data --all-tasks --workers 8 --transport lfs
python scripts/prepare_data.py --all-tasks
python scripts/train_lora.py --experiment all --steps 5000 --batch-size 8 \
  --output outputs/all_lora
python scripts/evaluate_sim.py --adapter outputs/all_lora/best --tasks all \
  --episodes 10 --output reports/all_sim
```

单类、三类和十类使用不同数据范围，不能当作纯 LoRA 消融；若比较 rank 8/16，应固定训练数据、采样、步数和评测协议。

## 磁盘管理

```bash
python scripts/check_storage.py
# 训练结束且最佳/最终模型重新加载评估后：
python scripts/verify_run.py outputs/three_lora
python scripts/check_storage.py --prune-checked-run outputs/three_lora
```

没有自动无限重试/无限训练的后台服务。最终保留 best/latest、恢复所需的优化器状态和实验记录，中间 ckpt-N 在校验后清除。评估视频仅保留每任务最多两个案例。安装结束可用 `uv cache prune --ci` 清理缓存；缓存与 `.venv` 原先共享硬链接，不能把两个目录显示的大小简单相加。

## 官方来源

- [X-VLA](https://github.com/2toinf/X-VLA)
- [X-VLA-Pt](https://huggingface.co/2toINF/X-VLA-Pt)
- [LIBERO 转换数据](https://huggingface.co/datasets/2toINF/Libero-XVLA-format)
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)

实验完成后以 `reports/RESULTS.md` 和各 run 的 `summary.json` 为准；README 中的命令与步数是配置说明，不代表已经完成的结果。
