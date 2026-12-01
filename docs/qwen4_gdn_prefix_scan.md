# Qwen4 GDN 的 PCP token prefix scan

## 开关与默认行为

所有实现均位于 `vllm-plugin-das`，通过现有 HCU 的构造补丁和 PCP forward
包装接入，不修改 vLLM 源文件。

默认不设置新环境变量，继续使用现有 **head 切分**：

```text
AllGather hidden → 本卡 heads 的 GDN → 局部 out_proj → ReduceScatter
```

开启 token 分片和跨 PCP 卡的有序仿射前缀扫描：

```bash
export VLLM_HCU_QWEN4_PCP_GDN_PREFIX_SCAN=1
# 然后执行原有 Qwen4 PCP 启动命令。
```

开关优先于原命令中的 `qwen4_pcp_gdn_mode=head`。配置校验会把最终模式
`prefix_scan` 写入 `additional_config`，参与配置哈希和 worker 配置传输。
关闭时 unset 该变量或设为 0，并以原来的 head 配置重新启动；运行中切换环境
变量不会改变已加载的权重与缓存布局。

继续沿用现有 Qwen4 PCP 的 TP1、PP1、DCP1、EP、eager 等要求。
该开关只作用于 Qwen4 GDN；QSA、PLE、MoE 的切分方式沿用已有配置。

## 计算与通信

token 模式下，每卡持有完整 heads 的权重和状态，仅投影、计算本卡拥有的
token。PCP manager 的 DualChunkSwap 将每个请求分成 `2P` 个因果片段，
rank r 持有第 r 段和第 `2P-1-r` 段；各卡实际的本地行顺序由 manager 决定。

```text
本地 hidden
  → 本地 qkvz / ba 投影
  → 交换各片段末尾 W-1 行的原始 qkv，建立卷积 halo
  → 本地因果卷积、q/k 归一化、g/beta、WY 因子
  → 每段生成 FP32 摘要 [A;B]
  → 按 2P 段的真实因果顺序做 recursive doubling + exclusive shift
  → S_initial_local = S_initial_global @ A_prefix + B_prefix
  → 复用 WY，以真实初态计算本地 GDN 输出
  → 本地 RMSNorm / gate / 完整 out_proj
  → 复制最终状态与 checkpoint 状态，供后续 decode / PD 使用
```

本路径不收集完整 hidden 或完整输出，也不执行 head 贡献的 ReduceScatter。
halo 通信只收集短窗口的 qkv；摘要扫描通过 PCP device group 的 P2P 操作，
仅传递所需前驱，发给同一 peer 的多条摘要合并发送。扫描距离为
`1,2,4,... < 2P`，随后做 exclusive shift。多个请求共享通信调用，各自组合
各自的变换。空片段使用单位变换，可处理不整除的长度和无 token 的 rank。

状态采用 `[Hv,V,K]`，右乘转移矩阵：

```text
S_out = S_in @ A + B
compose(left, right) = (A_left @ A_right, B_left @ A_right + B_right)
```

摘要累加和组合采用 FP32；摘要 Triton dot 指定 IEEE 精度。GDN state/output
沿用 FLA 前端及已选择的 HCU 底层 provider，归一化和输出投影调用原层的
`_output_projection`，包括已加载的量化投影实现。

## 缓存与特殊批次

- 新序列的 SSM/卷积初态清零；续算使用现有全局请求元数据对应的缓存行。
- 卷积支持 SD/DS 缓存方向、原生 `[C,1,W]` 和 HCU NN `[W,1,C]` 权重布局；
  沿用原生 prefill 的前 W-1 列，保留 MTP 扩展列。
- 有内部 prefill checkpoint 时，在对应 token 处分开准备 WY 并导出该点状态。
  即使全局 checkpoint 对齐 64，但本地片段起点不对齐，也能取得该点状态。
- 每个请求的最终 SSM/卷积状态及有效 checkpoint 都复制到所有 PCP ranks；
  后续原生 decode/MTP 和 Mooncake 消费完整 heads 的缓存。NULL slot 0 不写入。
- 纯 decode、混合 prefill/decode、有投机 token 的批次，以及无 attention metadata
  的 profile/warmup，走已有的原生复制 GDN 路径。混合/投机回退会打印一次日志。

token 模式使用完整 heads 的权重和复制状态，显存需求高于 head 模式；切换时
必须重新分配缓存。现有 Mooncake 配置会把该布局识别为 head ownership size=1。
跨服务 PD/MTP 的端到端质量和延迟需另做实际部署验证。

## 数值与性能边界

BF16 kernel 的中间舍入会使实际浮点映射与精确仿射递推存在差异，因此只保证
数学上的因果依赖，数值等价性应由误差阈值验证。短输入存在额外 halo、摘要、
扫描和状态复制开销；本次服务接入的耗时不能直接用此前独立单层实验代替。

## 源码与验证

- `vllm_hcu/v1/qwen4_pcp_config.py`：开关、模式校验及配置序列化。
- `vllm_hcu/v1/qwen4_pcp.py`：已有 PCP 包装中的分支与安装。
- `vllm_hcu/model_executor/layers/qwen4_gdn_prefix_scan.py`：有序跨卡扫描、halo、
  本地计算、最终状态和 checkpoint 写回。
- `vllm_hcu/model_executor/layers/qwen4_gdn_scan_kernels.py`：本地因果卷积与 FP32 摘要。
- `tests/runtime_patch/test_qwen4_gdn_prefix_scan.py`：默认开关、worker 模式传输、
  分支与回退、非 2 次幂 PCP 扫描，以及 2/4/8 卡真实 GPU kernel 验证。

```bash
cd /jsyadmin/guanyu/_site_v0281/vllm-plugin-das
export PYTHONPATH=/jsyadmin/guanyu/_site_v0281/vllm:$PWD
export TRITON_CACHE_DIR=/tmp/qwen4-gdn-prefix-scan-triton
OMP_NUM_THREADS=1 python3 -m pytest -q -s \
  tests/runtime_patch/test_qwen4_gdn_prefix_scan.py
```

GPU 检查使用多请求、GQA、非零初态和新序列、padding、空片段、两种卷积缓存
方向，以及内部 checkpoint。独立 FP64 逐 token recurrence 作为参照，检查
输出、最终状态和 checkpoint 的相对 L2；卷积缓存按位比较。连续执行两次
prefill 以检查缓存续算，并检查 slot 0 和 MTP 扩展列保持原值。

### 2026-12-01 本机验证

BW/gfx936、PyTorch 2.11、ROCm 7.2 上已执行：

| 项目 | 结果 |
| --- | --- |
| 默认 head、环境变量优先级、配置传给 worker | 通过 |
| prefix 分支、混合/投机/profile/decode 回退 | 通过 |
| PCP3 的非交换矩阵变换与 exclusive prefix，FP64/Gloo | 通过 |
| PCP2 单层真实 GPU kernel，两次 prefill | 通过 |
| PCP4 / PCP8 单层真实 GPU kernel，两次 prefill | 通过 |
| 已有 PCP adapter、MTP/PD 测试 | 26 通过 |
| 已有 PCP 布局、head 权重、Mamba checkpoint、Mooncake contract 测试 | 246 通过、6 跳过 |

新测试共 6 项通过；合计 278 通过、6 跳过。GPU 测试的请求长度为
3/11/257/1027，checkpoint 相对偏移为 0/5/64/960；包含不整除布局和空片段。
PCP8 使用 GQA 比例 3，并覆盖没有 checkpoint metadata 的续算。所有 ranks
均检查输出和各请求最终/checkpoint 状态的 rel L2 < 2%，并按位核对卷积缓存。

PCP2 使用原生 Triton/FLA；PCP4/8 显式安装服务使用的 HCU provider 包装，
实际日志显示 state/output 使用 `hcu-aiter`，WY recompute 按现有后端规则
回退至 `hcu-boltops`。测试投影为合成权重的 BF16 GEMM，未加载完整模型或
验证真实 W8A8 投影；未测完整服务的 PD/MTP 联动、任务准确率和长上下文延迟。

最终检查时 vLLM 源码仓库工作树保持干净；所有源文件和文档修改均在插件内。
