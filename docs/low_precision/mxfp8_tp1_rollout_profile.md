# MXFP8 rollout 新配置（4×TP1 + unified attention）的 decode kernel 拆分

Last updated: 12/16/2026

数据来自测试机上的真实 RL 训练（不是离线 benchmark），用于说明新配置下 rollout 的
时间花在哪里，以及和旧配置（#8880 默认：2×TP2 + vLLM 默认 attention）的对比。本文档只放在内部分支 rocm-primus-qat 上，不进上游 PR。

## 1. 实验设置

| 项目 | 新配置（本次） | 旧配置（对照，12-02/12-03 的 profiling） |
|---|---|---|
| run | MXFP8 `q1_tp1_mx_prof_a`，BF16 `q2_tp1_bf_prof_a` | MXFP8 `r3_prof`，BF16 `r5_bf16_prof` |
| rollout 布局 | 4 个 TP1 vLLM 引擎，每卡一个 | 2 个 TP2 vLLM 引擎 |
| attention | AITER unified attention | vLLM 默认 ROCm attention（`paged_attention_ll4mi`） |
| 显存比例 / CU_NUM | 0.6 / 0 | 0.4 / 304 |
| 代码 | PR #9227 分支（上游 main `a49f53b0` + 改动） | 当时的开发分支（`52e19fba`） |
| 共同点 | Qwen3-30B-A3B GRPO，DAPO-Math-17k，`SEED=42`，每步 64×8 条，回答 ≤ 8192，同一组 4 张 MI355X，vLLM 0.34 + 3 个 ROCm patch，AITER MoE | 同左 |

- 每个 run 跑 5 步，在第 1–4 步的 generation 阶段各开一个 torch profiler 窗口，分别从第 300、2500、5000、7600 个
  decode 步开始，每个窗口 40 步（去掉首尾后取 36 步）。新旧配置的窗口位置完全一样。
- 每个窗口有 4 个 trace（新配置 = 4 个引擎；旧配置 = 两个引擎的各个 rank），表中数字是 4 个的平均。
- 数字是每个 decode 步的 GPU kernel 时间（ms）。两个配置下 GPU 都是 99.8% 忙，没有明显空闲间隙，所以 GPU 时间
  就是每步的实际耗时。
- **新旧配置每步的单卡负载相同**：旧配置一个引擎在 2 张卡上处理约 256 条序列，新配置一个引擎在 1 张卡上处理约
  128 条，每张卡每步都生成约 128 个 token。所以同一窗口下每步耗时可以直接对比。
- 开 profiler 本身会让每步略慢，这里只用于看各部分占比和相对差异；整体速度以 50 步长测为准。

## 2. 新配置：MXFP8 vs BF16（每个 decode 步，ms）

| 类别 | 第 300 步 MXFP8 / BF16 | 第 2500 步 | 第 5000 步 | 第 7600 步 |
|---|---|---|---|---|
| 每引擎序列数 / 平均上下文长度 | 128 / 465 | 118 / 2,663 | 92 / 5,190 | 56 / 7,778 |
| attention | 1.44 / 1.45 | 5.00 / 4.97 | 8.27 / 8.00 | 7.04 / 6.79 |
| MoE GEMM | **4.20 / 7.65** | **4.14 / 7.73** | **3.99 / 7.31** | **3.55 / 6.72** |
| MoE 路由 + 排序 | 0.86 / 0.85 | 0.85 / 0.84 | 0.83 / 0.81 | 0.82 / 0.81 |
| MoE MXFP8 量化（只有 MXFP8） | 0.60 / — | 0.60 / — | 0.59 / — | 0.53 / — |
| MoE 输出拷贝（只有 MXFP8） | 0.24 / — | 0.23 / — | 0.24 / — | 0.24 / — |
| dense GEMM（qkv、o_proj、router、lm_head） | 1.66 / 1.76 | 1.67 / 1.82 | 1.67 / 1.54 | 1.47 / 1.40 |
| dense 激活 MXFP8 量化（只有 MXFP8） | 0.47 / — | 0.48 / — | 0.47 / — | 0.47 / — |
| 残差 + RMSNorm、qk-norm + rope | 0.95 / 0.96 | 0.97 / 0.98 | 0.95 / 0.95 | 0.96 / 0.95 |
| 其他（采样、拷贝、小 kernel） | 0.16 / 0.15 | 0.16 / 0.32 | 0.15 / 0.14 | 0.28 / 1.26 |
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
5. 第 7600 步 BF16 的"其他"偏高（1.26 ms），来自一个引擎在窗口内有额外的 kernel（每步约多 47 个 kernel），是这一
   个窗口的个别现象。

## 3. 新旧配置对比（每个 decode 步，ms）

| 类别 | 第 300 步 旧 → 新 | 第 2500 步 | 第 5000 步 | 第 7600 步 |
|---|---|---|---|---|
| **MXFP8** attention | 2.04 → 1.44 | 6.56 → 5.00 | 9.19 → 8.27 | 8.97 → 7.04 |
| MXFP8 跨卡通信（all-reduce + 融合的 RMSNorm、logits 汇总） | 3.58 → 0 | 3.51 → 0 | 2.51 → 0 | 2.05 → 0 |
| MXFP8 残差 + RMSNorm（TP1 下单独一个 kernel） | — → 0.46 | — → 0.47 | — → 0.46 | — → 0.47 |
| MXFP8 MoE GEMM | 2.86 → 4.20 | 2.86 → 4.14 | 2.54 → 3.99 | 2.37 → 3.55 |
| MXFP8 dense GEMM | 1.34 → 1.66 | 1.37 → 1.67 | 1.33 → 1.67 | 1.32 → 1.47 |
| **MXFP8 每步合计** | **12.76 → 10.57** | **17.23 → 14.10** | **18.89 → 17.16** | **17.80 → 15.37** |
| **BF16 每步合计** | **14.12 → 12.83** | **18.84 → 16.66** | **20.34 → 18.77** | **18.20 → 17.94** |
| MXFP8 相对 BF16（旧 → 新） | −9.6% → −17.6% | −8.5% → −15.4% | −7.1% → −8.6% | −2.2% → −14.3% |

（第 7600 步旧配置每引擎约 120 条序列，新配置约 56 条，后期批次不同，这一列的对比只作参考。）

观察：

1. **去掉跨卡通信是 TP1 最大的收益**：旧配置每步 2–3.6 ms 的 all-reduce 和 logits 汇总全部消失。代价是 TP1 下每张卡
   要读完整的权重，MoE GEMM 多了约 1.2–1.4 ms，dense GEMM 多了约 0.3 ms，RMSNorm 也从融合在 all-reduce 里变成单独
   一个 kernel（约 0.47 ms）。
2. **unified attention 在每个上下文长度都更快**：短上下文约 −30%，长上下文约 −10–20%。两种精度都受益。
3. **为什么 TP1 对 MXFP8 更有利**：两种精度省下的通信时间差不多，但多读权重的代价，BF16 大约是 MXFP8 的两倍
   （BF16 的 MoE GEMM 从 5.1 增加到 7.7 ms，MXFP8 从 2.9 增加到 4.2 ms）。所以同为 TP1 时 MXFP8 相对 BF16 的优势比
   TP2 大。

## 4. 下一步可以做的（只针对 MXFP8）

每步约 1.3 ms 的 MXFP8 专属开销是最直接的优化目标，按 generation 阶段约 8000 个 decode 步估算，约 8–10 s/步：

| 开销 | 每步 | 已有的做法 | 需要改的地方 |
|---|---|---|---|
| MoE 输出拷贝 | 0.24 ms | 用 `_write_moe_output` 直接接管结果（tier-1 ①，TP2 下验证过） | vLLM，约 5 行 |
| MoE 中间量化 | 约 0.3 ms（0.6 中的 GEMM2 输入那一半） | FlyDSL GEMM1 直接输出 MXFP8 + ceil scale 补丁 + 调优配置（tier-1 ③） | AITER 补丁 + TP1 形状重新调优 |
| dense 激活量化 | 0.47 ms | 和上游的残差 + RMSNorm 融合成一个 kernel（TP1 下不需要 all-reduce） | vLLM 模型代码 + AITER kernel |

另外，长上下文下 attention 占一半时间，但两种精度一样，优化它只缩短绝对时间，不拉开 MXFP8 对 BF16 的差距。

## 5. 数据位置

测试机 `/mnt/disk/verl/weicai12-qat/genprof/runs/<run>/`：

- `prof/`：torch profiler trace，每个窗口 4 个；
- `roles.txt`、`roles.json`：按 kernel 作用拆分（`kernel_roles.py`）；
- `train.log`：每步指标。

拆分脚本是 `genprof/prof_windows.py`。本文的类别是在它的分类基础上重新归类的：

- 把 `aiter::add_rmsnorm_quant_kernel`（实际输出 BF16 的残差 + RMSNorm）从"量化"归到 norm；
- 把 MXFP8 激活量化 `_kernel.kd` 从"其他"单独列出；
- 把 `fused_mx_quant_moe_sort` 从 MoE 排序里单独列出。

聚合脚本是测试机上的 `/tmp/pw2.sh`。
