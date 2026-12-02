# MXFP8 rollout decode 的 kernel 级 profiling（4×MI355X）

Last updated: 12/02/2026

本文是 [mxfp8_rollout_gen_breakdown.md](mxfp8_rollout_gen_breakdown.md) 的下一层。那篇文档测的是 RL 生成阶段的时间分布，结论是
98% 的时间花在 GPU 满载的 decode 循环上。本文把一个 decode step 拆到每一个 kernel，说明每个 kernel 是什么、调用几次、
每次多久、随上下文怎样变化、离硬件上限还有多远。

## 0. 数据来源和读法

- **任务**：Qwen3-30B-A3B GRPO，MXFP8 rollout（linear + MoE 为 MXFP8；lm_head、embedding、router 为 BF16；KV cache 为 BF16），
  vLLM 0.34 加三个 ROCm patch，AITER 开，TP2 × 2 个 engine，CUDA graph FULL_AND_PIECEWISE，`max_num_seqs=256`。
- **采样**：run `r3_prof`，在真实 RL 的第 2/3/4/5 步生成阶段，分别从第 300/2500/5000/7600 个 decode step 开始，用 torch
  profiler 各抓 40 步，去掉前 3 步后统计 36 步。每个窗口都有两个 engine、两个 TP rank。两个 TP rank 的数字相差在 0.02 ms 以内，
  下文只列 rank 0。两个 engine 的批大小不同，下文每个窗口选一个 engine：

  | 窗口 | 批大小 bs | 平均上下文 ctx | 每步 KV token（每 engine） | 每步 GPU 时间 | GPU 忙碌 |
  |---|---|---|---|---|---|
  | 300 | 256 | 466 | 119k | 12.75 ms | 99.8% |
  | 2500 | 242 | 2665 | 646k | 17.68 ms | 99.8% |
  | 5000 | 186 | 5186 | 965k | 18.96 ms | 99.9% |
  | 7600 | 133 | 7779 | 1035k | 18.83 ms | 99.9% |

  每个窗口的 kernel 时间之和与 GPU 时间相差不到 0.02 ms，说明没有漏掉的 kernel。kernel 之间没有超过 50 µs 的空隙。
- **整阶段折算**：用 4 个窗口代表一个生成阶段的 4 段（第 0–1399、1400–3749、3750–6299、6300–8191 步），按步数加权，得到每类
  kernel 每个 gen 阶段约多少秒。合计 143.3 s，实测 decode 循环 141.6 s，误差约 1%，只作粗略分配用。按类别做的精确拟合见上一篇
  第 4 节。
- **带宽估算**：用"这个 kernel 在本 rank 上至少要读的字节数 / 实测每次耗时"作为有效带宽，与 MI355X HBM 规格峰值 8 TB/s 比较。
  标称峰值实际达不到，所以这里的百分比偏保守。

## 1. 结论

1. **每步约 1090 个 kernel**。每层 22 个，48 层合计 1056 个；另有每步一次的 logits / 采样 / 元数据 kernel 约 34 个。kernel 中位耗时只有
   6 µs，824 个短于 10 µs，合计 4.8 ms。bs 256 时这部分占一步的 37%，长上下文时占 26%。
2. **最大的单个 kernel 是 `paged_attention_ll4mi_QKV_mfma16`**，每层一次。它从 30 µs（ctx 0.5k）增长到 195 µs（ctx 7.8k），折合每阶段
   约 57 s（40%）。有效带宽 4.0 → 5.0 → 5.5 TB/s（峰值的 50% → 68%）。
3. **TP all-reduce 每步 97 次**（`reduce_scatter_cross_device_store` + `local_device_load_rmsnorm`），每次 21–30 µs，每阶段约 21 s
   （15%）。按消息大小拟合约为"12 µs 固定 + 17 µs/MB"：1 MB 消息的算法带宽只有约 35 GB/s，固定开销每步约 1.2 ms。
4. **MoE GEMM 已接近带宽上限**。两个 kernel（moe1、moe2）每层必须读完 128 个专家的权重，有效带宽 5.2–6.5 TB/s（峰值的 65–81%），
   bs 越小越接近上限。剩余空间主要在 MoE 前后的小 kernel：每层 gate GEMM、topk、2 个 sorting、2 个 MXFP8 quant+sort、1 个 copy，
   共 7 个，约 40 µs，每步 1.9 ms，每阶段约 16 s。
5. **MXFP8 dense linear 的效率很低**。qkv_proj / o_proj 每层各用两个 kernel：单独的激活 quant（4.7 µs）加 Triton GEMM
   `_mxfp8_linear_kernel`（9.5 µs）。GEMM 只读约 5 MB 权重，有效带宽只有 0.5 TB/s（6%），96 次合计每步 1.36 ms，每阶段约 11 s。
   这还不如 BF16：handoff 中 BF16 的 dense_linear 为 1.72 ms/step，减去 router gate 和 lm_head 约 0.43 ms 后，qkv/o 约为 1.29 ms。
6. **logits 路径每步约 1.07 ms（bs 256，占 8%）**：
   - logits all-gather 714 µs：每 rank 要收 38.9 MB BF16 logits，NCCL 和 AITER 都只有约 55 GB/s。
   - lm_head 95 µs，有效带宽为峰值的 41%。
   - logprobs 151 µs、采样 77 µs、拷贝 27 µs。
7. **按可节省时间粗排**：attention（56.7 s，有约 20–30% 空间）> MoE 前后的小 kernel 融合（约 16 s 中的一部分）> dense MXFP8 GEMM +
   quant（约 11 s，空间最大）> all-reduce 固定开销（约 9 s/阶段）> logits 全量 gather（约 4.5 s）> qk-norm/rope/cache 融合（约 9 s 中的一部分）。

![每步按 kernel 角色的构成](mxfp8_rollout_kernel_roles.png)

## 2. 一层 decoder 的 kernel 序列

下面是窗口 300（bs 256，ctx 466）第 5 步第 20 层的 kernel 序列，从本层 attention 开始，到下一层 attention 之前结束：

| 偏移 (µs) | 耗时 (µs) | kernel | 作用 |
|---|---|---|---|
| 0.0 | 30.2 | `paged_attention_ll4mi_QKV_mfma16_kernel` | decode attention（分区，每区 256 token） |
| 30.2 | 6.6 | `paged_attention_ll4mi_reduce_kernel` | 合并各分区的结果 |
| 36.8 | 4.4 | `_kernel`（Triton，`mxfp8_utils.py`） | o_proj 输入的 MXFP8 量化（每 32 元素一个 E8M0 scale） |
| 41.3 | 9.0 | `_mxfp8_linear_kernel`（Triton） | o_proj（2048 → 2048，每 rank） |
| 50.2 | 24.0 | `aiter::reduce_scatter_cross_device_store` | TP all-reduce 第一阶段 |
| 74.2 | 5.4 | `aiter::local_device_load_rmsnorm` | all-reduce 第二阶段 + residual add + post-attention RMSNorm |
| 79.6 | 6.8 | `Cijk_…`（hipBLASLt BF16） | router gate（2048 → 128，BF16） |
| 86.4 | 5.5 | `aiter::topk_gating_kernel_prefill` | softmax + top-8 |
| 91.9 | 4.8 | `aiter::opus_moe_sorting … P0_v2` | MoE token 排序 |
| 96.7 | 4.6 | `aiter::opus_moe_sorting … P23` | MoE token 排序 |
| 101.3 | 6.6 | `aiter::fused_mx_quant_moe_sort_kernel<…,256,…>` | moe1 输入的 MXFP8 量化 + 重排 |
| 107.9 | 35.8 | `mfma_moe1_silu_mul_afp8_wfp8_bf16_t32x128x256` | MoE gate_up GEMM + SiLU·mul |
| 143.7 | 7.0 | `aiter::fused_mx_quant_moe_sort_kernel<…,64,…>` | moe2 输入的 MXFP8 量化 + 重排 |
| 150.7 | 18.3 | `mfma_moe2_afp8_wfp8_bf16_cshuffle_t32x128x128` | MoE down GEMM |
| 169.0 | 4.5 | `__amd_rocclr_copyBuffer` | 拷贝（每步 49 次，位于 moe2 之后） |
| 173.4 | 27.1 | `aiter::reduce_scatter_cross_device_store` | TP all-reduce（MoE 输出） |
| 200.5 | 5.4 | `aiter::local_device_load_rmsnorm` | all-reduce + residual + 下一层 input RMSNorm |
| 206.0 | 5.4 | `_kernel`（Triton） | qkv_proj 输入的 MXFP8 量化 |
| 211.3 | 9.9 | `_mxfp8_linear_kernel` | qkv_proj（2048 → 2560，每 rank） |
| 221.2 | 5.6 | `triton_per_fused_…rms_norm…_0` | q/k RMSNorm + RoPE 等（inductor 融合） |
| 226.8 | 4.4 | `triton_per_fused_…rms_norm…_1` | 同上 |
| 231.2 | 4.8 | `vllm::reshape_and_cache_kernel` | 把新 K/V 写入 paged KV cache |

一层约 236 µs，48 层合计 11.3 ms，再加上每步一次的 logits / 采样等约 1.4 ms，就是 12.75 ms。上下文增长时，只有第一行的 attention
明显变长，其余 kernel 基本不变。all-reduce 和 MoE GEMM 随 bs 下降略有缩短。

## 3. 每个 kernel 角色在各窗口的耗时（ms/decode step）

| 角色 | 次数/步 | 300 (bs256, ctx466) | 2500 (bs242, ctx2665) | 5000 (bs186, ctx5186) | 7600 (bs133, ctx7779) | 每阶段约 (s) |
|---|---|---|---|---|---|---|
| attention QKV | 48 | 1.475 | 6.335 | 8.632 | 9.374 | 56.7 |
| attention reduce + reshape_and_cache | 96 | 0.573 | 0.620 | 0.605 | 0.573 | 4.9 |
| TP all-reduce（含 add + RMSNorm） | 194 | 2.884 | 2.796 | 2.526 | 2.012 | 20.9 |
| MoE GEMM1（gate_up + SiLU） | 48 | 1.882 | 1.935 | 1.654 | 1.534 | 14.3 |
| MoE GEMM2（down） | 48 | 0.955 | 0.989 | 0.899 | 0.857 | 7.6 |
| MoE route：gate GEMM + topk | 96 | 0.565 | 0.600 | 0.575 | 0.592 | 4.8 |
| MoE sort + MXFP8 quant | 192 | 1.132 | 1.132 | 1.098 | 1.068 | 9.1 |
| MoE copyBuffer | 49 | 0.232 | 0.235 | 0.228 | 0.232 | 1.9 |
| dense MXFP8：激活 quant | 96 | 0.448 | 0.450 | 0.447 | 0.449 | 3.7 |
| dense MXFP8：GEMM（qkv / o） | 96 | 0.912 | 0.919 | 0.895 | 0.888 | 7.4 |
| q/k norm + RoPE（Triton） | 94 | 0.491 | 0.499 | 0.487 | 0.492 | 4.0 |
| logits all-gather | 1 | 0.714 | 0.683 | 0.488 | 0.357 | 4.5 |
| lm_head（BF16） | 1 | 0.095 | 0.095 | 0.077 | 0.070 | 0.7 |
| logprobs + 采样 | 2–3 | 0.232 | 0.230 | 0.215 | 0.199 | 1.8 |
| 其余小 kernel | ~30 | 0.145 | 0.147 | 0.132 | 0.131 | 1.1 |
| **合计** | ~1090 | **12.73** | **17.67** | **18.96** | **18.83** | **143.3** |

两点说明：

- 第 7600 步的另一个 engine（bs 110）上，router gate 换成了 `wvSplitKrc_` skinny GEMM，耗时基本相同（7.1 µs）。
- logits all-gather 在 bs ≥ 231 的窗口走 NCCL（`ncclDevKernel_Generic_1`，由 `vllm::all_gather` → `c10d::_allgather_base_` 发起，在
  CUDA graph 之外 eager 执行），在 bs ≤ 186 的窗口走 AITER `allgather_lastdim`。

## 4. 主要 kernel 的效率

| kernel | 每次要读的数据（本 rank） | 300 | 2500 | 5000 | 7600 |
|---|---|---|---|---|---|
| attention QKV | KV：bs × ctx × 2 head × 128 × K/V × 2 B（每层） | 30.7 µs, 4.0 TB/s (50%) | 132 µs, 5.0 TB/s (63%) | 180 µs, 5.5 TB/s (69%) | 195 µs, 5.4 TB/s (68%) |
| MoE GEMM1 | 128 专家 × 768 × 2048 FP8 + E8M0 scale = 208 MB | 39.2 µs, 5.3 TB/s (66%) | 40.3 µs, 5.2 TB/s (64%) | 34.5 µs, 6.0 TB/s (75%) | 32.0 µs, 6.5 TB/s (81%) |
| MoE GEMM2 | 128 × 2048 × 384 FP8 + scale = 104 MB | 19.9 µs, 5.2 TB/s (65%) | 20.6 µs, 5.0 TB/s (63%) | 18.7 µs, 5.5 TB/s (69%) | 17.9 µs, 5.8 TB/s (73%) |
| `_mxfp8_linear_kernel` | qkv 2560×2048 / o 2048×2048 FP8，平均 4.9 MB | 9.5 µs, 0.51 TB/s (6%) | 9.6 µs (6%) | 9.3 µs (7%) | 9.2 µs (7%) |
| lm_head（BF16 hipBLASLt） | 75968 × 2048 BF16 = 311 MB | 95 µs, 3.3 TB/s (41%) | 95 µs (41%) | 77 µs (50%) | 70 µs (55%) |
| router gate（BF16） | 128 × 2048 BF16 = 0.5 MB | 6.9 µs | 7.6 µs | 7.1 µs | 7.6 µs |
| TP all-reduce | bs × 2048 × 2 B（bs 256 时 1.05 MB） | 29.6 µs, 35 GB/s | 28.7 µs, 35 GB/s | 26.0 µs, 29 GB/s | 20.7 µs, 26 GB/s |
| logits all-gather | 每 rank 收 bs × 75968 × 2 B（bs 256 时 38.9 MB） | 714 µs, 54 GB/s（NCCL） | 683 µs, 54 GB/s（NCCL） | 488 µs, 58 GB/s（AITER） | 357 µs, 57 GB/s（AITER） |

各 kernel 的解读：

- **attention QKV**：上下文越长效率越高，推测是分区数增加带来了更好的并行度。但即使在最长的上下文，也只有峰值的约 68%。短上下文时，
  分区 + reduce 的两段式结构和 kernel 固定开销占比较大（reduce 每层还要 7 µs）。这是最值得换后端或调优的 kernel，见第 5 节。
- **MoE GEMM**：bs ≥ 133 时 128 个专家都会被激活（任一专家没有被选中的概率 ≈ (1 − 8/128)^bs ≈ 0），所以每次都必须读完全部专家
  权重，读权重是硬下限。bs 256 时为 65%，bs 133 时为 81%。bs 大时多出的部分来自激活读写和计算：每个专家平均 16 个 token，
  而 tile 是 t32。剩余空间不大，大约 10–20%。
- **`_mxfp8_linear_kernel`**：M = bs ≤ 256 时，算力和带宽都远远没有用满。每次读约 5 MB 权重，按 6 TB/s 算只要约 0.8 µs，实际要
  9.5 µs，几乎全是 kernel 的固定开销和 tile 效率问题。另外，M > 16 时（`_FUSED_QUANT_MAX_M = 16`）激活量化不融合，要多一个
  4.7 µs 的 `_kernel` launch。两者合计每次约 14 µs，是 MXFP8 相对 BF16 没有优势的主要原因之一。
- **TP all-reduce**：拟合为每次 ≈ 12 µs + 17 µs/MB，消息都在 0.5–1 MB，主要受延迟限制。固定部分每步约 1.2 ms，每阶段约 9 s。
  已经用了 AITER 的 two-shot + fused RMSNorm。可以尝试的方向：one-shot、更低延迟的协议，或者减少 all-reduce 次数。
  QuickReduce 的量化 all-reduce 会改变数值，需要你确认后才能考虑。
- **logits all-gather**：NCCL 和 AITER 都只有约 55 GB/s。按字节算它们一样快，AITER 路径耗时更短只是因为 bs 变小了，所以只换实现
  意义不大。要省这部分时间，需要不 gather 全量 logits：例如在词表并行的状态下计算 sampling 和 logprob 所需的局部统计量，或者
  每个 rank 复制一份 lm_head（每 rank 读 622 MB BF16，约 0.1 ms）。bs 256 时每步约可省 0.6 ms。
- **lm_head**：BF16 GEMM 只有峰值的 41–55%（按约定 lm_head 保持 BF16）。日志中 AITER 提示该形状没有调优配置
  （`M:…, N:75968, K:2048 … not found tuned config`），可以离线调优。每阶段影响 < 1 s。

## 5. 小 kernel 开销

| 窗口 | kernel/步 | 中位耗时 | < 5 µs 的个数（合计耗时） | < 10 µs 的个数（合计耗时） | < 10 µs 占一步的比例 |
|---|---|---|---|---|---|
| 300 | 1090 | 6.1 µs | 342（1.54 ms） | 824（4.78 ms） | 37% |
| 2500 | 1091 | 6.1 µs | 355（1.62 ms） | 822（4.84 ms） | 27% |
| 5000 | 1091 | 5.9 µs | 355（1.59 ms） | 837（4.87 ms） | 26% |
| 7600 | 1091 | 5.7 µs | 377（1.69 ms） | 837（4.82 ms） | 26% |

在这个环境下，CUDA graph 里一个几乎不做事的 kernel 也要 3–5 µs（各 kernel 的最小耗时都在这个范围）。因此每减少一个 launch，
就能省下接近一次 launch 的时间。可以融合的地方有：

- **MoE 前处理**：router gate GEMM → topk → sorting P0 → sorting P23 → quant+sort 共 5 个 kernel，约 28 µs/层；加上 moe1 和 moe2
  之间的 quant+sort、moe2 之后的 copyBuffer，每层共 7 个小 kernel。handoff 中 BF16 rollout 的这一段只有 sorting（约 0.47 ms/step），
  MXFP8 多出了两次 `fused_mx_quant_moe_sort`（约 0.66 ms/step）和 copy。
- **dense MXFP8 的激活量化**：可以并到前面的 `local_device_load_rmsnorm`（all-reduce + RMSNorm 时直接输出 MXFP8），或者放进 GEMM
  （现在只有 M ≤ 16 时才融合）。每步省约 0.45 ms。
- **q/k norm + RoPE + reshape_and_cache**：3 个 kernel，约 15 µs/层。vLLM 编译配置中的 `fuse_qk_norm_rope_kvcache`、
  `enable_qk_norm_rope_fusion` 都是 False。需要确认 ROCm 上是否可用。
- **copyBuffer**：每步 49 次，约 0.23 ms，需要查清来源，看能否去掉。

## 6. 对比 BF16：MXFP8 生成要快 20% 需要做的提升

**目标。** 同一台机器、同一配置下，之前 50 步实验第 2–50 步的生成时间：BF16 为 150.6 s，MXFP8 为 138.2 s，MXFP8 快 8.2%。
"快 20%"按生成时间降低 20% 算，目标是 MXFP8 ≤ 150.6 × 0.8 = 120.5 s，即每个生成阶段还要省 **17.7 s**，平均每个 decode step
约 2.2 ms。如果按吞吐提高 20% 算（150.6 / 1.2 = 125.5 s），只需省 12.7 s。

**要动哪些 kernel。** 只有两种精度下不同的 kernel 会改变这个比例。attention、TP all-reduce、logits 路径、norm/rope、router gate 两边
完全相同，它们变快会让两边一起变快（见本节最后的说明）。不同的只有下面这些（bs 256 时每步的耗时，BF16 取离线 profile）：

| kernel | BF16 (ms/步) | MXFP8 (ms/步) | 差值 |
|---|---|---|---|
| MoE GEMM1 + GEMM2（BF16：CK `kernel_moe_gemm`；MXFP8：`mfma_moe1/moe2 …afp8_wfp8`） | 5.75 | 2.84 | −2.92 |
| dense o_proj + qkv_proj GEMM（BF16：hipBLASLt；MXFP8：Triton `_mxfp8_linear_kernel`） | 1.24 | 0.91 | −0.33 |
| MoE 量化 `fused_mx_quant_moe_sort`（每层 2 次） | – | 0.66 | +0.66 |
| dense 激活量化 `_kernel`（每层 2 次） | – | 0.45 | +0.45 |
| `__amd_rocclr_copyBuffer`（每步 49 次） | ≈0 | 0.23 | +0.23 |
| 合计 | 7.00 | 5.09 | **−1.91** |

GEMM 一共省了 3.25 ms/步，但有 1.34 ms/步（约 41%）被 MXFP8 独有的三类额外 kernel 抵消了。

**需要做到的提升**（每阶段秒数按第 2–5 步每个 decode step 的实际 bs / ctx 折算）：

| # | kernel | 现在（每阶段） | 需要做到 | 可省（每阶段） |
|---|---|---|---|---|
| 1 | `fused_mx_quant_moe_sort` ×2/层 | 5.2 s | moe1 输入的量化并入前面的 all-reduce + RMSNorm（直接输出 MXFP8），moe2 输入的量化并入 moe1 的 epilogue（SiLU·mul 后直接写 MXFP8 + E8M0），独立 launch 只留排序部分 | ≈4 s |
| 2 | dense 激活量化 `_kernel` ×2/层 | 3.7 s | 融进 GEMM（把 `_FUSED_QUANT_MAX_M=16` 的融合路径调到 M=128–256 也划算），或由前一个 kernel 直接输出 MXFP8 | ≈3 s |
| 3 | `__amd_rocclr_copyBuffer` 49 次/步 | 1.9 s | 查清来源（位于 moe2 之后、all-reduce 之前；BF16 没有），去掉这次拷贝 | ≈1.9 s |
| 4 | `_mxfp8_linear_kernel`（qkv 2560×2048、o 2048×2048） | 7.4 s | 每次从 9.5 µs 降到约 4.5 µs（现在 HBM 利用率只有 6%）：针对 M=128–256 调 tile / warp，或换 gfx950 原生 MX 的 AITER / hipBLASLt GEMM | ≈3.9 s |
| 5 | MoE GEMM moe1 / moe2 | 21.7 s | 大 bs 时也做到约 80% HBM（现在 bs 256 时为 65%，bs 133 时 moe1 已到 81%）；做到 85% 可省约 3.9 s | ≈2.8 s |
| | **合计** | | | **≈15.6 s** |

1–3 项去掉的都是 MXFP8 独有的开销（合计约 9 s），是最确定的部分；4、5 项要靠 kernel 本身变快。五项合计约 15.6 s，按"吞吐提高
20%"（12.7 s）已经够了。按"时间降低 20%"（17.7 s）还差约 2 s，有两种补法：

- 把 4、5 项做得更深：dense GEMM 降到约 3.5 µs 可再省约 0.7 s，MoE GEMM 到 85% 可再省约 1.1 s。
- 同时优化两边共用的 kernel。设 MXFP8 独有的部分省 y 秒、共用部分省 x 秒（BF16 也会同样省 x），达到 0.8 倍需要
  y ≥ 17.7 − 0.2x。例如 attention 换后端后省 10 s（第 1 节第 2 条），MXFP8 独有部分只需省约 15.7 s，上表就够了。

**口径说明。**

- 每阶段秒数来自 MXFP8 的 `r2_trace` 和 `r3_prof`（`~/verl-up` 代码，第 2–5 步），150.6 s 和 138.2 s 来自之前的 50 步实验，两者的
  response 长度分布略有差别，只适合用来估量级。
- BF16 一侧的逐 kernel 数字来自离线短上下文 profile（bs 256、ctx 512）。BF16 在真实 RL 里的 profile（与本文同口径的 4 个窗口）跑完
  后，再用 `phase_roles.py` 按整个生成阶段重算这张表。
- 所有改动都只改 kernel 和融合方式：层的精度与 B200 recipe 保持一致，不把任何层退回 BF16，KV 保持 BF16。

## 7. 复现

在测试机上执行（脚本在 `/mnt/disk/verl/weicai12-qat/genprof/`，结果在 `runs/r3_prof/`）：

```
docker exec qwen3-final50 python3 /results/genprof/kernel_report.py /results/genprof/runs/r3_prof   # 逐 kernel 统计 + 一层序列 -> kernel_report.{txt,json}
docker exec qwen3-final50 python3 /results/genprof/kernel_groups.py /results/genprof/runs/r3_prof /results/genprof/runs/r3_prof/kernel_roles.png   # 按角色汇总、带宽、图
docker exec qwen3-final50 python3 /results/genprof/who_launched.py <trace.json.gz> <kernel 正则>      # 查 eager kernel 由哪个 CPU op 发起
```

新的 profile 窗口用 `PROFILE="phase start n;..." ~/qat-work/genprof/genprof_run.sh <run>` 采集，见上一篇第 7 节。
