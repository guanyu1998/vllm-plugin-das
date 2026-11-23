# Prefill delayer 实机验证

所有实现、临时脚本和本轮输出均位于 `vllm-plugin-das`。
功能说明见 [prefill_delayer.md](prefill_delayer.md)。

## 已完成的代码验证

首版 73 项相关回归测试通过，日志：
`../.cache/prefill-delayer/regression-tests.log`。
修正 RUNNING chunk 准入后的最终版本 12 项功能测试全部通过，日志：
`../.cache/prefill-delayer/chunk-gate-tests-2.log`。新增真实 Scheduler/KV manager
集成测试，验证延期不抢占、token 位置与 KV blocks 保持不变，随后正常恢复调度。

最终完整相关回归共 74 项：首次 73 项通过，现有 EP idle 双进程测试遇到 Gloo
连接关闭，独立重跑触发原来的 90 s 总等待上限。将该 CPU 测试的 Gloo timeout
从 25 s 放宽至 120 s、进程总等待从 90 s 放宽至 240 s 后，该项独立通过
（99.96 s），没有改动原有输出、路由和 collective 顺序断言。
诊断栈在第 60 s 显示子进程已进入 `destroy_process_group`，等待也包含 Gloo
group teardown。全部 74 个测试场景均得到通过结果，日志分两次运行保存：
[完整回归](../.cache/prefill-delayer/final-regression-tests.log)、
[调整等待上限后的单项复核](../.cache/prefill-delayer/ep-idle-long-timeout.log)。

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=/jsyadmin/guanyu/_site_v0281/vllm:/jsyadmin/guanyu/_site_v0281/vllm-plugin-das \
VLLM_SOURCE_ROOT=/usr/local/lib/python3.12/site-packages \
.venv/bin/python -m pytest -q \
  tests/runtime_patch/test_prefill_delayer.py \
  tests/runtime_patch/test_prefill_ep_idle.py \
  tests/runtime_patch/test_platform_framework_opt.py \
  tests/patch/test_platform_dispatcher.py
```

主要测试导入实际服务使用的 vLLM 源码。现有 clean-release smoke 子进程要求
v0.28.1 版本元数据，单独通过 `VLLM_SOURCE_ROOT` 使用已安装 release；服务源码树
没有生成 `_version.py`，因此不为测试补写该文件。

两进程测试复用原生 `init_gloo_process_group` 创建 stateless CPU group，无需
默认全局 process group。首次与模型冷启动并行时触发过 30 s Gloo 测试超时；
单独重试通过，将测试 timeout 放宽至 120 s 后完整 73 项通过。

vLLM 原始 `v1/engine/core.py`、`v1/core/kv_cache_manager.py`、
`v1/core/sched/scheduler.py` 的源文件哈希保持不变，记录在
`../.cache/prefill-delayer/vllm-source-sha256-before.json`。

## 本轮配置和产物

- 模型：`/models/Qwen3.8-Flash-Next-w4a8-slimquant-ngram-int8-mtp`。
- P1：GPU 0,1；P2：GPU 2,3；每实例 TP1/DP2/EP2，AgRs、AITER、MTP3。
- D：GPU 4–7；TP1/DP4/EP4，DeepEP low latency、MTP3。
- P token budget 10240；FP8 E5M2 KV；Mamba align / 64-token checkpoint；
  GDN `hcu-boltops`；`dp_sync_interval=1`；保留原有 EP idle 优化。
- P 开启 `VLLM_HCU_PREFILL_DELAYER=1`，等待时限 500 ms。
- 复用原 `prof` 目录下的启动和采样脚本副本，将输出迁入插件目录。
- 启动配置：`../.cache/prefill-delayer/services.json`。
- 服务日志：`../.cache/prefill-delayer/{p1-v2,p2-v2,decode}-launcher.log`。
- 最终版本逐 rank 协商日志：`../.cache/prefill-delayer/decisions-v2/`。
- 验证代理使用原代理的副本，仅将 P/D 两组 HTTP client 的
  `max_keepalive_connections` 设为 0，关闭上游连接复用；路由规则不变。
  副本：`../.cache/prefill-delayer/scripts/proxy_no_keepalive.py`。
  首次采样遇到一次代理上游 `ReadError`，只有 19/20 成功，作为排查记录保留在
  `../.cache/prefill-delayer/iteration1/`，不作为最终完整 20 请求的验收结果。

## 精度结果

通过原始 `/jsyadmin/guanyu/qwen3_8-next-flash-PD/test.sh acc` 验证：

- HumanEval，默认 `EVAL_LIMIT=32`、`EVAL_BATCH_SIZE=32`、seed 0。
- Accuracy **100%（32/32）**，Pass@1 **100%**，退出码 0，满足超过 90 的要求。
- 运行时四个 P rank 的协商日志均记录了真实 token 计划，确认功能实际开启。
- [最终版本原始测试日志](../.cache/prefill-delayer/accuracy-v2/logs/accuracy.log)。
- [最终版本评测 JSON](../.cache/prefill-delayer/accuracy-v2/outputs/20261121_105019/reports/qwen38-next/humaneval.json)。

执行环境的 `OUTPUT_DIR` 和当前目录均位于插件的
`.cache/prefill-delayer/accuracy-v2`，原始 `test.sh` 未修改。

## Profile

精度达标后执行原 `prof_pd_once.sh` 的副本，参数为 `20 60000 20 85`。
正式采样前执行脚本原有的 HTTP warmup、四个 P rank 的共享前缀预热、命中校验
和 20 并发 case warmup，再同时采集 P1/P2/D 的 2+2+4 份 torch trace。

正式采样 **20/20 成功、0 失败**，退出码 0，P1/P2/D 共 8 份 trace 完整落盘：

| 指标 | 最终版本 vLLM |
|---|---:|
| 并发 / 输入 / 输出 | 20 / 60000 / 20 |
| 实际峰值并发 | 20 |
| 总输入 / 总输出 token | 1200000 / 400 |
| 实测前缀命中率 | 85.2281% |
| Mean TTFT | 6855.78 ms |
| Median TTFT | 7723.35 ms |
| 请求阶段总耗时 | 9.4351 s |

评测发生在 profiler 开启时；端到端数据包含路由、KV 传输和 decode，
不把它与下面的纯 prefill GPU 窗口混用。

- [benchmark JSON](../.cache/prefill-delayer/scripts/runs/delayer_v2_c20_60k_20_20261121/2026-11-21-10-50-42_prefix_cache_benchmark.json)。
- [完整 benchmark 日志](../.cache/prefill-delayer/scripts/runs/delayer_v2_c20_60k_20_20261121/bench.log)。
- [8 份原始 trace 清单](../.cache/prefill-delayer/scripts/runs/delayer_v2_c20_60k_20_20261121/manifest.txt)。
- [Prefill P1](../.cache/prefill-delayer/traces/prefill_p1/)、[Prefill P2](../.cache/prefill-delayer/traces/prefill_p2/)、[Decode](../.cache/prefill-delayer/traces/decode/)。

### 与 SGLang 的调度比较

逐 rank 使用 target PLE 的 CPU operator 和输入 shape 识别真实模型执行，
再按 DP 的联合执行顺序配对；没有把空的 `execute_context_*(0)` 误算成模型轮次。
当前负载中 dummy token 数为 4，真实 prefill 为 8799–9055。

| 每个 P 实例的指标 | 原 vLLM trace | 本次 vLLM | SGLang trace |
|---|---:|---:|---:|
| 包含真实 prefill 的联合轮次 | 6 | **5** | **5** |
| 每 rank 真实 prefill 次数 | 5 | 5 | 5 |
| 每 rank 单边 EP 陪跑次数 | 1 | **0** | **0** |
| 额外全空闲模型轮次 | 5 | **0** | **0** |

P1、P2 的最终结果相同，每个 rank 的 token 序列均为：

```text
[8863, 9055, 8799, 8799, 8799]
```

SGLang 每 rank 为 `[8992, 8992, 8992, 8992, 8992]`。
**本次已达到与 SGLang 相同的五轮双边 prefill 形态**，没有首尾错位的单边陪跑。
CPU 协商日志中，P1 有 10 次 mixed 等待、P2 有 4 次，正式模型轮次均为
`all_ready` 放行，没有超时放行。等待只发生在 CPU，未生成额外 target 模型轮次。

正式 20 次真实 prefill 共计算 **177260 token**，恰好等于：

```text
Δprefix_cache_queries − Δprefix_cache_hits
= 1199980 − 1022720
= 177260
```

四个 rank 的 GPU 模型 token shape 与同轮 CPU 实际计划逐项一致，
不是通过丢弃计划、少处理请求或更改 token budget 获得轮次减少。
验证脚本与明细：
[analyze_rounds.py](../.cache/prefill-delayer/analyze_rounds.py)、
[rounds.json](../.cache/prefill-delayer/analysis/rounds.json)、
[crosscheck_decisions.py](../.cache/prefill-delayer/crosscheck_decisions.py)、
[crosscheck.json](../.cache/prefill-delayer/analysis/crosscheck.json)。

### GPU 时间比较

复用原报告 `prefill-compare-c20-60k-20261120/analyze.py` 的副本，
在原来的 SGLang/旧 vLLM 输入外增加本次 trace，所有输出留在插件内。
按 GPU event 的 correlation 找到 CPU launch，再按真实 prefill annotation 归属；
窗口从四卡最早真实 prefill GPU event 到最晚 event，包含中间的等待，
不含此前排队和后续完整 decode。

| 指标 | 原 vLLM | 本次 vLLM | SGLang |
|---|---:|---:|---:|
| 真实 prefill forwards 总数 | 20 | 20 | 20 |
| 实际新算 token | 177260 | 177260 | 179840 |
| 四卡 prefill GPU envelope | 9.5922 s | **6.4791 s** | 6.1397 s |
| 真实 prefill kernel 时间之和 | 23.7517 GPU·s | 23.7898 GPU·s | 24.0246 GPU·s |

调度轮次已对齐；本次 GPU 窗口仍比 SGLang 长约 **5.53%**，不能说耗时完全一样。
相比旧 vLLM trace，窗口缩短约 32.46%。这是历史 profile 对照，预热、图编译和
DP 同步配置等条件未做严格的 feature on/off A/B 控制，不能将全部缩短归功于
delayer；两框架实际计算 token、组批和软件环境也不同。尤其 SGLang 原 benchmark
输出配置为 1024，正式 rows 为空，因此不比较其端到端 TTFT/吞吐。
本轮按任务要求没有调整 GDN 实现。

原分析副本与详细数据：
[exact_compare/analyze.py](../.cache/prefill-delayer/exact_compare/analyze.py)、
[summary.json](../.cache/prefill-delayer/exact_compare/summary.json)、
[comparison.json](../.cache/prefill-delayer/exact_compare/comparison.json)。

## 实现中根据实机结果做的适配

首版照搬 SGLang 的 chunk continuation 直接放行，P2 的 RUNNING 长 chunk 在
mixed 时仍会执行，留下六轮联合计算。本次修正为：容量检查通过后，对 RUNNING
prefill chunk 也应用就绪结果；延期抛出插件内部信号，由原生 RUNNING 调度的
KV 分配块捕获，跳过该请求，不走 KV 不足的抢占分支。正常调度和采样继续使用
原生方法。超时准入的请求保留后续 chunk 的继续执行权。

采样完成后已停止本次启动的临时 P1/P2/D/proxy 服务，保留所有原始产物。
