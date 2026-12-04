# DP prefill delayer

通过插件在 EngineCore 内安装就绪协商，不修改 vLLM 源文件。默认关闭。
P 服务所有 rank 使用相同环境，并重启服务：

```bash
export VLLM_HCU_PREFILL_DELAYER=1
export VLLM_HCU_PREFILL_DELAYER_MAX_WAIT_MS=500
# 可选：每 rank 输出协商决策，压测诊断时启用。
export VLLM_HCU_PREFILL_DELAYER_TRACE_DIR=/path/to/decisions
```

受总开关 `VLLM_HCU_USE_CUSTOM_OPS` 控制。D 端与 `kv_both` 不启用。
支持 V2 runner、P-only、DP > 1、启用 EP、TP/PP/PCP/DCP = 1、
关闭 DBO/EPLB、`prefill_schedule_interval=1` 的配置。EP 后端可使用
`allgather_reducescatter` 或固定的 `deepep_high_throughput`。
显式开启但 P 端配置不受支持时启动报错，避免悄悄失效。

## 调度语义

每个原生 EngineCore 调度尝试包含两个 CPU Gloo 协商，复用 EngineCore DP group：

1. KV 容量检查通过后，正式分配/采用 KV blocks 前，每 rank 对是否有合格
   prefill 候选投票一次。全部就绪放行；部分就绪等待，达到时限后放行；
   没有候选则清除等待状态。等待不弹出 waiting 请求，不改变 computed tokens。
2. 调度完成后，同步真实计划的 token 数。所有 rank 都为零时跳过 busy loop
   的 dummy forward；有 rank 执行时，其他 rank 保留原 EP dummy 路径。

原生空计划仍提交给 worker，让 KV connector 和请求清理继续推进；V2 的空计划
路径执行 `no_forward`，不进入模型。模型启动、profiling warmup 和 graph capture
不经过该控制器。

借鉴 SGLang 的每次调度仅协商一次、空候选也参加协商，以及实际 batch 同步。
vLLM 会把一轮 token budget 的剩余空间分给下一条请求，形成很小的初始 chunk。
因此 RUNNING 状态下的后续 prefill chunk 也遵守协商结果；延期发生在 KV 分配前，
通过独立分支跳过当前请求，不进入原生的 KV 不足/抢占路径。已经由超时准入的
请求允许继续完成后续 chunk，避免长提示每个 chunk 都重新等待。
这与 SGLang 的 chunk 直接放行有所不同，适配了 vLLM 的原生调度行为。
decode 与异步 KV 接收不被拦截。
等待期间继续处理异步 batch queue，不要求先排空已有 forward。
空 rank 在等待旧 future 前完成本轮协商，保留原生的采样和 future 消费顺序。
busy loop 的 input polling、abort、wave complete、pause 共识继续运行；
未消费的输出与 connector 工作也计入 unfinished 判定。

这里的 500 ms 是**混合就绪状态的等待上限**，依靠所有 rank 的最大已等待时长
共同决定放行。检查发生在调度轮次边界，不是抢占 GPU forward 的硬定时器。
SGLang 当前 `prefill_delayer_max_delay_ms` 只约束 queue-trigger 分支，mixed 分支
主要依赖 `max_delay_passes`；本实现有意给低并发场景增加明确的超时出口。
时限为 0 时不主动等待，但仍进行实际 token 协商并跳过全空闲 dummy。

## 维护与验证

补丁在匹配版本的原生 KV allocation、RUNNING 调度和 EngineCore step 方法 AST
中插入经过检查的接入点，并只绑定当前 EngineCore/Scheduler/KV manager 实例。
源码结构不匹配会报兼容性错误，不回写 vLLM 文件。
此功能改变 CPU 准入时机，不改变请求路由、token budget 或模型计算。

`tests/runtime_patch/test_prefill_delayer.py` 覆盖真实两进程和四进程 stateless Gloo 的
迟到、超时、取消、全空闲与 real/dummy 分歧，以及实际安装版本的 KV 分配和
异步 step：先协商后消费旧 future；提交新 forward 时保留 overlap。另用真实
Scheduler 和 KV manager 验证 RUNNING chunk 延期不抢占、不分配新 blocks，
恢复后正常推进 token 位置。

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q \
  tests/runtime_patch/test_prefill_delayer.py
```

实机验证结果与复现路径见同目录的 `prefill_delayer_validation.md`。
