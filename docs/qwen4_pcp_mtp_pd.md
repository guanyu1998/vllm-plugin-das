# Qwen4Exp PCP、MTP 与 Mooncake PD

所有适配位于插件。适用于 Qwen4Exp 的 GDN + QSA 文本模型；检查点名称可以
仍是 `Qwen3.8-Flash-Next`，以模型架构为准。

长上下文断点续算和前缀缓存所需的修复也在插件中，见
[Mamba/GDN 断点缓存适配](mamba_checkpoint_cache.md)。无需修改 vLLM 源码。

## 启用条件

- Model Runner V2、eager、TP1、PP1、DCP1、expert parallel、language model only。
- GDN key/value head 数均可整除 PCP；默认 GDN 按 head 切分，QSA 按 query 切分。
- MTP 使用 `method=mtp` 和默认的 greedy draft sampling；不支持 probabilistic
  draft sampling、adaptive verification、LoRA 或 EPLB。
- PD 使用 HCU `MooncakeConnector`，P/D 均为 TP1。两端模型、KV dtype、MTP
  token 数、conv state layout、prefix/checkpoint 配置及 logical block size 一致。

在现有 Qwen4Exp DPEP 启动参数上，P 端可使用：

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_HCU_DISABLE_QSA=0 VLLM_KV_CACHE_LAYOUT=BLHNC

# 加入原有 vllm serve 命令：
--tensor-parallel-size 1 --data-parallel-size 1 \
--prefill-context-parallel-size 4 --enable-expert-parallel \
--all2all-backend deepep_high_throughput --moe-backend deep_gemm \
--language-model-only --enforce-eager --no-async-scheduling \
--additional-config '{"qwen4_pcp_gdn_mode":"head","qwen4_pcp_qsa_mode":"local"}' \
--speculative-config.method mtp --speculative-config.num-speculative-tokens 3 \
--kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer","kv_connector_extra_config":{"mooncake_protocol":"rdma"}}'
```

D 端可继续使用 TP1 / DP4 / EP4、PCP1 和相同 MTP 参数，KV role 改为
`kv_consumer`。P 与 D 的 HTTP、DP master、Mooncake bootstrap 端口必须分别配置。
Proxy 使用 `examples/disaggregated_serving_mooncake/mooncake_connector_proxy_hcu.py`。

## DP1 + PCP 的固定 DeepEP HT

SlimQuant W4A8 的 Qwen4Exp 主模型和 `Qwen4ExpMTP` 草稿模型支持上述固定
HT 配置；PCP8 将 `--prefill-context-parallel-size` 改为 `8`。EP communicator
包含 PCP ranks，即使 DP 为 1，HT 仍按 EP ranks 分发和合并 token。
插件启用内部 all-to-all 标记，MoE runner 因而跳过外层 PCP
all-gather/reduce-scatter，路由输入、padding 和最终输出保持调用方的 token 布局。
固定 HT 的接收 workspace 按 dispatcher 数保留容量，不能用 DP=1 缩小为单个
sender 的容量，MTP 的复制 batch 也须保留这一容量。
对于空 sender，插件在 HT prepare 中把空 top-k IDs/weights 统一为独立的空
storage，避免 slice/expand 保留的 storage 指针触发 DeepEP 原生断言；该 rank
仍参与 dispatch/combine，以处理其它 rank 发来的 token。

该适配仍要求 EP、SiLU、HCU HIPC runtime，以及 `moe_backend=deep_gemm`
或 `auto`，不支持 EPLB。DP1 + PCP 的固定 `deepep_low_latency` 未开放。
`VLLM_HCU_QWEN4_PCP_GDN_PREFIX_SCAN=1` 是独立的 GDN 选项，无需为 HT 改变它。

固定 HT 的 CPU 回归入口（不代表整模型精度或 mass2 性能验证）：

```bash
VLLM_PLUGINS=__disabled__ PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH="$PWD:$PWD/../vllm" .venv/bin/python -m pytest -q \
  tests/runtime_patch/test_slimquant_w4a8_fixed_deepep.py \
  tests/runtime_patch/test_glm52_pcp_moe.py \
  tests/runtime_patch/test_moe_deepep.py
```

独立多卡算子探测使用小型合成专家、640 维逻辑中间层及逐专家不同的权重
scale，对照解析的 SwiGLU 结果。覆盖分片输入、MTP 复制输入、空 sender 和
热点专家（部分 rank 不接收 token）；它使用真实 DeepEP buffer 和 HIPC
DeepGEMM kernel，EP manager 由小型 facade 提供 DP1/PCP 拓扑。它不加载模型，
不验证 GDN、PD 传输、整模型精度或 mass2 性能。

```bash
VLLM_PLUGINS=__disabled__ PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
PYTHONPATH="$PWD:$PWD/../vllm" .venv/bin/python -m torch.distributed.run \
  --standalone --nproc-per-node=4 tools/probe_qwen4_pcp_fixed_ht.py
# PCP8 使用 --nproc-per-node=8。
```

2026-12-01 在 10 节点实测：PCP4、PCP8 的四种场景全部通过，分别完成
16、32 次逐 rank 结果比较，容差为 `rtol=0.03, atol=0.003`。CPU 分组回归
为 219 和 154 项通过；空 sender 修复后相关 105 项复跑通过，其中包含新增的
4 项空 storage 回归，复跑数量与前两组有重叠。环境、版本、逐 rank 误差和
测试分组保存在[验证记录](validation/qwen4_pcp_fixed_ht_results.json)。
下文历史整模型精度结果属于各自实验配置，不代表固定 HT 已完成整模型验证。

## MTP 状态顺序

主模型的常规输出之外，Qwen4 MTP 还读取 final HC mixer 前的多分支隐藏状态。
Runner 在采样前恢复这两个张量的全局 token 顺序；纯 decode 使用已复制的顺序，
prefill 和 mixed batch 使用 PCP 的实际 gather/reorder 索引。持久 HC buffer 仅
恢复本次有效前缀，避免混入上一步的尾部数据。

Draft 使用完整、按请求排序的 batch 和 QSA 缓存。每个 draft step 在下一次
forward 前同步草稿 token；验证后一次同步实际输出 token、采样数量和拒绝数量，
再执行 `post_update()`。各 GDN head owner 因而维护相同的接受与回滚历史。

## GDN head 的直接传输

Head 模式在 bootstrap 中注册所有 PCP rank，保留真实 TP1 的拓扑语义。
Consumer 向每个 head owner 发出拉取请求，等所有 owner 完成后才释放请求进行
decode。复制的 QSA main KV、indexer caches、PLE state 和 draft caches 由 PCP
rank 0 发送。

GDN page 内部是 conv(Q,K,V) + recurrent state。传输根据实际 cache spec 的
shape、元素字节数和 head 区间生成 RDMA descriptors：Q/K/V 各自切片，SSM 按
value head 切片，保留两端独立的 page stride、block ID 和 KV group。支持 SD
和 DS conv layout；P/D 的 layout 必须相同。不同 PCP 宽度的 head 区间通过交集
映射，不在 P 上拼接完整状态，也不分配整池 staging buffer。

## 验证入口

CPU 覆盖 packed state 的逐字节重建、页 padding、不同 P/D block ID、NULL state
slots、各 head owner 完成之前的等待、MTP 草稿/回滚同步，以及原生 Qwen4 forward
写入的 HC residual 在 PCP2/4/8 下的 prefill、mixed、short 和 decode 顺序。

```bash
cd /jsyadmin/guanyu/_site_v0281/vllm-plugin-das
/jsyadmin/guanyu/qwen3_8-next-flash-PD/qwen4-pcp/.venv/bin/python -m pytest -q \
  tests/runtime_patch/test_qwen4_pcp_mtp_pd.py \
  tests/runtime_patch/test_deepseek_v4_pcp_mtp_residual.py \
  tests/runtime_patch/test_hcu_mooncake_contract.py
```

部署实验脚本和原始结果位于
`/jsyadmin/guanyu/qwen3_8-next-flash-PD/qwen4-pcp/mtp_pd`；运行条件和精度结果见
该目录的 `REPORT.md`。

PCP4 阶段实测：P 为 TP1/DP1/PCP4/EP4，D 为 TP1/DP4/PCP1/EP4，均启用
MTP3 和 eager。用户原始 `test.sh acc` 的 HumanEval 全量为 **98.17%（161/164）**，
164 条均完成且 evaluator 请求错误为 0；独立 PCP4/MTP 的前 32 条为 100%。
60,003 / 128,003 / 250,003 token 检索在独立与 PD 两条路径上各为 6/6；
三种长度的固定答案连续生成与 D 本地 prefill 对照均逐 token 一致。
该阶段相关 CPU 回归 472 项通过；PCP8 仅做了 CPU 映射验证。

稳定性记录：P 端累计 688 次成功 transfer、0 failed transfer、0 failed recv；
另有 4 条 expired KV owner 记录和一次 proxy 后端读取异常，原始日志与适用边界
均保存在上述实验报告中，未将其描述为全程零异常。

后续 PCP2 / MTP3 验证使用 vLLM HEAD 的干净源码快照，断点续算和前缀缓存
修复全部由插件安装。P 为 TP1/DP1/PCP2/EP2，D 为 TP1/DP2/PCP1/EP2。
独立路径的原始 `test.sh acc` 全量 HumanEval 为 **98.78%（162/164）**，
164 条均完成、request error 为 0；60,003 / 128,003 / 250,003 token 检索及
缓存并发复用在独立和 PD 两条路径上各为 6/6。源码校验、回归、原始结果及
启动记录见 `/jsyadmin/guanyu/qwen3_8-next-flash-PD/qwen4-pcp/plugin_only/REPORT.md`。
