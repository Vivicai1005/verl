# MXFP8 rollout 的 decode kernel 拆分（4×TP1 + unified attention）

Last updated: 12/16/2026

数据来自真实的 RL 训练（不是离线 benchmark），用于说明 PR #9227 的默认 rollout 配置下，MXFP8 和 BF16 的 decode
时间各花在哪里。

## 1. 实验设置

| 项目 | 设置 |
|---|---|
| 配置 | PR #9227 的默认配置：4 个 TP1 vLLM 引擎（每卡一个），AITER unified attention，`gpu_memory_utilization=0.6` |
| 代码 | PR #9227 分支（上游 main `a49f53b0` + 改动），vLLM 0.34 + 3 个 ROCm patch，AITER MoE |
| 任务 | Qwen3-30B-A3B GRPO，DAPO-Math-17k，`SEED=42`，每步 64 × 8 条，回答 ≤ 8192 token |
| 硬件 | 一台 4×MI355X，MXFP8 和 BF16 用同一组 GPU 先后运行 |

- MXFP8 和 BF16 各跑 5 步，在第 1–4 步的 generation 阶段各开一个 torch profiler 窗口，分别从第 300、2500、5000、
  7600 个 decode 步开始，每个窗口 40 步（去掉首尾后取 36 步）。两种精度的窗口位置完全一样。
- 每个窗口有 4 个 trace（4 个引擎），表中数字是 4 个的平均。
- 数字是每个 decode 步的 GPU 时间（ms），各行相加等于每步的实际耗时。除表中单独列出的"GPU 空闲"外，GPU 一直在跑 kernel。
- 开 profiler 本身会让每步略慢，这里只用于看各部分占比和相对差异；整体速度以 50 步长测为准（PR #9227）。

## 2. MXFP8 vs BF16（每个 decode 步，ms）

| 类别 | 第 300 步 MXFP8 / BF16 | 第 2500 步 | 第 5000 步 | 第 7600 步 |
|---|---|---|---|---|
| 每引擎序列数 / 平均上下文长度 | 128 / 465 | 118 / 2,663 | 92 / 5,190 | 56 / 7,778 |
| attention | 1.44 / 1.45 | 5.00 / 4.97 | 8.27 / 8.00 | 7.18 / 6.93 |
| MoE GEMM | **4.20 / 7.65** | **4.14 / 7.73** | **3.99 / 7.31** | **3.55 / 6.72** |
| MoE 路由 + 排序 | 0.86 / 0.85 | 0.85 / 0.84 | 0.83 / 0.81 | 0.82 / 0.81 |
| MoE MXFP8 量化（只有 MXFP8） | 0.60 / — | 0.60 / — | 0.59 / — | 0.53 / — |
| MoE 输出拷贝（只有 MXFP8） | 0.24 / — | 0.23 / — | 0.24 / — | 0.24 / — |
| dense GEMM（qkv、o_proj、router、lm_head） | 1.66 / 1.76 | 1.67 / 1.82 | 1.67 / 1.54 | 1.47 / 1.40 |
| dense 激活 MXFP8 量化（只有 MXFP8） | 0.47 / — | 0.48 / — | 0.47 / — | 0.47 / — |
| 残差 + RMSNorm、qk-norm + rope | 0.95 / 0.96 | 0.97 / 0.98 | 0.95 / 0.95 | 0.96 / 0.95 |
| 其他（采样、拷贝、小 kernel） | 0.12 / 0.12 | 0.12 / 0.12 | 0.12 / 0.11 | 0.11 / 0.20 |
| GPU 空闲 | 0.03 / 0.03 | 0.04 / 0.17 | 0.03 / 0.03 | 0.03 / 0.92 |
| **每步合计** | **10.57 / 12.83** | **14.10 / 16.66** | **17.16 / 18.77** | **15.37 / 17.94** |
| MXFP8 相对 BF16 | −17.6% | −15.4% | −8.6% | −14.3% |

观察：

1. **MXFP8 的优势几乎都来自 MoE GEMM**：每步省 3.2–3.6 ms，MoE GEMM 时间约为 BF16 的 53–55%。decode 时 MoE GEMM
   受读权重的带宽限制，MXFP8 权重字节是 BF16 的一半。
2. **MXFP8 专属开销约 1.3 ms/步**：MoE 量化约 0.6 ms、dense 激活量化约 0.47 ms、MoE 输出拷贝约 0.24 ms，合计吃掉
   MoE GEMM 节省的 35–40%。
3. **attention 两边一样**：两种精度的 attention 都是 BF16 计算、KV cache 也是 BF16。它随上下文增长，第 5000 步时
   约占每步一半，这时 MXFP8 的相对优势被稀释到 9%。
4. **dense GEMM 两边基本持平**：小 batch 下 dense GEMM 主要受固定开销限制，MXFP8 没有优势；加上激活量化，dense
   部分 MXFP8 反而多 0.3–0.6 ms。
5. **unified attention 在小批次、长上下文时会多一个合并 kernel**：第 7600 步时，两种精度都各有 2 个引擎（序列数较少
   的那几个）在每层 attention 后多跑一个 `reduce_segments`（每步 48 次，约 0.29 ms）。这是 unified attention 把每条
   序列的 KV 切成多段并行计算后的合并步骤，已计入 attention。
6. **BF16 在两个窗口里出现了 GPU 空闲**：第 7600 步的 3 个引擎每步空闲 0.9–1.6 ms，第 2500 步的 1 个引擎每步空闲约
   0.6 ms。这段时间 GPU 在等主机侧，原因没有查到，MXFP8 的窗口里没有出现。它让这两个窗口里 BF16 的每步合计偏高，
   第 7600 步 MXFP8 相对 BF16 的 −14.3% 中约有 4 个百分点来自这里；不计空闲时约 −9.9%。

## 3. 方法说明

数据来自 torch profiler 在 RL 训练中抓取的 trace，按 kernel 名称归类。几处需要说明的归类：

- `aiter::add_rmsnorm_quant_kernel` 名字里有 quant，但实际输出 BF16（残差 + RMSNorm），归为 norm，两种精度都有；
- MXFP8 的 dense 激活量化 kernel（`_kernel.kd`）和 MoE 的 `fused_mx_quant_moe_sort` 单独列出；
- dense GEMM 包括 qkv_proj、o_proj、MoE router 和 lm_head。

## 4. PR #9227 的 50 步实测

同一台 4×MI355X、同一默认配置（不开 profiler），BF16 和 MXFP8 各跑 50 步，表中是第 2–50 步的平均：

| 指标 | BF16 | MXFP8 |
|---|---|---|
| 每步耗时（s） | 323.5 | 312.3 |
| generation（s） | 138.9 | 119.5 |
| `old_log_prob`（s） | 35.7 | 36.6 |
| ref（s） | 35.9 | 37.9 |
| `update_actor`（s） | 110.2 | 112.6 |
| `update_weights`（s） | 2.2 | 5.2 |
| 吞吐（tokens/s/GPU） | 2434 | 2489 |
| `rollout_corr/kl` | 0.0021 | 0.0066 |
| score | 0.147 | 0.152 |
| 回答长度（token） | 5991 | 5921 |
| `max_memory_reserved`（GB） | 161 | 171 |

- MXFP8 的 generation 比 BF16 短 14.0%，49 个配对步全部更快；每步耗时短 3.5%，吞吐高 2.3%。
- 和第 2 节的对应：用 4 个 profiling 窗口的每步时间估算 generation，MXFP8 / BF16 约 117 / 136 s（−13.6%），和实测
  的 119.5 / 138.9 s（−14.0%）基本一致。
- 训练侧（`old_log_prob`、ref、`update_actor`）MXFP8 略慢 1–2 s，所以端到端的提升小于 generation 的提升。

## 5. 复现：镜像构建和实验启动

代码用 PR #9227 的分支 [`rocm-mxfp8-tp1-rollout`](https://github.com/Vivicai1005/verl/tree/rocm-mxfp8-tp1-rollout)：

- recipe 脚本：[`examples/mxfp8/run_qwen3_30b_a3b_megatron_rocm.sh`](https://github.com/Vivicai1005/verl/blob/rocm-mxfp8-tp1-rollout/examples/mxfp8/run_qwen3_30b_a3b_megatron_rocm.sh)
- Dockerfile：[`docker/rocm/Dockerfile.rocm103`](https://github.com/Vivicai1005/verl/blob/rocm-mxfp8-tp1-rollout/docker/rocm/Dockerfile.rocm103)
- 文档：[`docs/low_precision/mxfp8_rocm.md`](https://github.com/Vivicai1005/verl/blob/rocm-mxfp8-tp1-rollout/docs/low_precision/mxfp8_rocm.md)

### 构建镜像

```bash
git clone -b rocm-mxfp8-tp1-rollout https://github.com/Vivicai1005/verl.git && cd verl
DOCKER_BUILDKIT=1 docker build -f docker/rocm/Dockerfile.rocm103 -t verl:rocm103 .
```

镜像基于 `rocm/primus:v26.10`，从源码构建 vLLM 0.34 并打上 `docker/rocm/patches/` 里的 3 个 ROCm patch（Dockerfile
第 1b 节），并设置 `CU_NUM=0`（让 AITER 按实际设备识别 CU 数）。

### 启动容器

只把要用的 4 张卡传进容器（用 `--device=/dev/dri/renderD<N>`，不要用 `HIP_VISIBLE_DEVICES`，Ray 会覆盖它）：

```bash
docker run -d --name mxfp8-rl --device=/dev/kfd \
    --device=/dev/dri/renderD<N0> --device=/dev/dri/renderD<N1> --device=/dev/dri/renderD<N2> --device=/dev/dri/renderD<N3> \
    --group-add video --group-add render --ipc=host --network=host --shm-size=64g \
    --security-opt seccomp=unconfined -v /path/to/data:/results verl:rocm103 sleep infinity
```

### 启动 MXFP8 和 BF16 实验

两组只差 `PRECISION`（和 W&B 实验名），其余设置完全一样。先进入容器、设置 W&B：

```bash
docker exec -it mxfp8-rl bash
cd /workspace/verl
export WANDB_API_KEY=<key> WANDB_ENTITY=<entity>
```

MXFP8（训练和 rollout 都是 MXFP8）：

```bash
SEED=42 TOTAL_TRAINING_STEPS=50 NGPUS_PER_NODE=4 \
MODEL_PATH=/results/models/Qwen3-30B-A3B TRAIN_FILE=/results/data/dapo-math-17k-dedup.parquet \
VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1 \
PROJECT_NAME=verl_mxfp8_rocm_mi355 EXPERIMENT_NAME=qwen3_30b_a3b_dapo_mxfp8_mi355x4_tp1 \
PRECISION=mxfp8 \
bash examples/mxfp8/run_qwen3_30b_a3b_megatron_rocm.sh
```

BF16 基线（训练和 rollout 都是 BF16）：

```bash
SEED=42 TOTAL_TRAINING_STEPS=50 NGPUS_PER_NODE=4 \
MODEL_PATH=/results/models/Qwen3-30B-A3B TRAIN_FILE=/results/data/dapo-math-17k-dedup.parquet \
VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1 \
PROJECT_NAME=verl_mxfp8_rocm_mi355 EXPERIMENT_NAME=qwen3_30b_a3b_dapo_bf16_mi355x4_tp1 \
PRECISION=bf16 \
bash examples/mxfp8/run_qwen3_30b_a3b_megatron_rocm.sh
```

- rollout 配置（4 个 TP1 引擎、`gpu_memory_utilization=0.6`、`ROCM_AITER_UNIFIED_ATTN`）都是脚本默认值，不需要另外传参数。
- `VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1` 让 rollout 的 MoE 走 AITER，需要显式设置。
- 两组在同一台机器上先后运行，第 4 节的数据就是这样跑出来的。

### profiling 的跑法

profiling 用的是同样的镜像、脚本和参数，只改了三处：`TOTAL_TRAINING_STEPS=5`、关闭 W&B（`WANDB_MODE=disabled`），以及一个
只用于测量、不在分支里的 hook。这个 hook 通过 vLLM 的 `profiler_config` 打开 torch profiler，并在每个 generation
阶段的指定 decode 步开始和停止抓取（第 1–4 步分别从第 300、2500、5000、7600 个 decode 步开始，各抓 40 步）。
