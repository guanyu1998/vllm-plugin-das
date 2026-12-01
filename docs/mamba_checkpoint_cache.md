# Mamba/GDN 续算断点与前缀缓存

缓存与调度适配由 `vllm-plugin-das` 的 platform import callbacks 安装，worker
地址传递接入 HCU MRV1/MRV2，适用于 vLLM 0.28.1，不需要修改 vLLM 源文件。

## 修复的问题

细粒度前缀命中或 PD 可以从物理 Mamba 块的中间恢复。例如，64 token 的
Mamba 块中，槽位 1 保存的是第 96 个 token 的状态。后续 prefill 跨过
128 时，这个旧槽位不能获得“第 128 个 token 的状态”对应的完整块哈希，
也不能以这个错误边界提供给 KV connector。

插件记录续算槽位和导出的内部断点实际对应的 token 位置。发布完整块缓存时，
将不满足块末尾位置的槽位从原生 retention mask 中排除；精确位置的部分块
哈希继续走原生 `cache_partial_block`、CoW 和 connector 路径。请求释放时
同时清理这些记录。

MTP 的 scratch 块在后续 chunk 中可能留在普通表的中间列。它们虽然非空，
却不一定保存过该列对应的边界状态。因此每个 prefill 覆盖范围内，只有最终
state 和明确导出的 checkpoint 可以发布对应的完整边界；中间未写过的槽位
同样进入过滤。回归会追踪多段预热、重复命中和后续长请求的物理状态位置。

支持内部断点的组可以跨过续算的第一个物理块，减少长上下文的小片段 forward。
不具备内部断点的组保留原有切分规则。原生 chunk budget、Eagle block drop、
partial-tail 和 shared-prefix 的强制边界规则仍然生效。

MTP 下发布缓存时的 token 数可能包含额外的推测 token，因此插件保留**分配时**
选中的断点槽位，不根据发布时的 token 数重新计算。

## 短尾独立槽位

例如 block=3200、hash=64、Eagle block drop 时，从 57600 计算到 59999
需要在 59904 保存 state。旧的固定列是 17，早于起点列 18，不能安全覆盖。
现在保留对齐和 checkpoint 位置规则，并在固定列不安全时分配独立物理块。
预算足够且资源可分配时，`2304 + 95` 可以合并成一次 2399-token forward。

- 独立块纳入所有 KV groups 的原生容量检查，admission probe 不覆盖在途计划；
  分配失败不产生新槽位，沿用原生等待/抢占/重试流程。
- 独立块不追加到正常 block table，不改变最终 state 和 MTP scratch 的列号。
  槽位由请求持有，后续 forward 使用新块，不覆盖已经发布的 checkpoint。
- scheduler output 携带 `layer -> request -> (block_id, start, end, position)`。
  worker 根据实际重排后的 request 顺序选择地址；MRV2 PCP 使用全局 batch。
  执行 scope 在异常和正常返回时清理，也能跨过 MRV1 的本地 dataclass replace。
- metadata 检查起止位置，再使用各 cache group 的物理地址导出状态。
  GDN recurrent 与 conv 使用该 GDN group 的 block id，PLE history 使用
  PLE group 的 block id，token 边界一致；没有明确地址时，不会从更早的列推导目标。
- 按 state 的实际 token 边界注册 hash，同一步未完成的 checkpoint 禁止命中。
  可将物理块及精确边界交给 Mooncake Store 的原生 offload/pinning 路径；HCU
  Mooncake P/D 则继续传输正常表中的最终 h(N-1)。
- 结束、取消、抢占的原生 pop/free 路径同时返回独立块；异步 store job 通过
  原生引用计数保留槽位，所有 worker 报告完成后才释放额外引用。

每次需要独立目标时，每个支持 checkpoint 的 Mamba group 多占一个块，持有到
请求释放；它不是跨 DP 的负载均衡功能，也不会取消预算或 shared-prefix 必经边界。

## 实现入口

- `patch_mamba_checkpoint_interface.py`：共享的断点位置合法性校验。
- `patch_mamba_checkpoint_cache.py`：状态位置、哈希过滤、MTP 槽位和释放清理。
- `patch_mamba_checkpoint_scheduler.py`：在内存中改写唯一的续算块停止条件，
  保留原生调度函数的其余规则，通过 `_update_after_schedule` 附带实际分配的
  目标地址。`schedule` 保持原生函数，兼容 prefill delayer 的 AST 改写。
- `vllm_hcu/v1/mamba_checkpoint.py`：scheduler/worker 地址合同和执行 scope。
- `vllm_hcu/model_executor/layers/mamba_prefill_checkpoint.py`：metadata 和 kernel 导出。

以上文件位于 `vllm_hcu/patch/platform/framework_opt/`，由
`vllm_hcu/patch/platform/__init__.py` 按 interface、manager、scheduler 的顺序
注册。补丁支持原始代码，也兼容已具有同等修复的现有工作区；重复安装不会叠加。

对 Qwen4Exp，沿用现有后端的显式启用方式：

```bash
export VLLM_HCU_MAMBA_PREFILL_CHECKPOINT=1
# 原有 serve 参数：
--enable-prefix-caching --mamba-cache-mode align --prefix-match-unit 64 \
--enable-mamba-fine-grained-prefix-cache
```

实际是否可以导出内部断点仍取决于所有 Mamba/GDN/PLE 层的 cache spec 能力，
这个适配不会为不支持的后端强行声明能力。

## 回归验证

```bash
python -m pytest -q \
  tests/runtime_patch/test_mamba_checkpoint_cache.py \
  tests/runtime_patch/test_mamba_checkpoint_delayer.py \
  tests/runtime_patch/test_prefill_delayer.py \
  tests/runtime_patch/test_mamba_prefill_checkpoint.py \
  tests/runtime_patch/test_platform_framework_opt.py
```

新增用例使用真实的 vLLM KV manager，覆盖本地和外部前缀、MTP、稀疏 retention、
错误边界不得命中或 offload、独立槽位、容量不足、IPC/重排、admission probe、
请求释放和 Mooncake Store 异步 pin。GPU 用例覆盖 Triton/hcu-aiter、FP32/BF16
state、2399-token 短尾、2304 checkpoint、GDN conv/recurrent 和 PLE history。
已有 checkpoint 测试通过显式 fixture 启用插件，不依赖 vLLM 工作区的改动。
delayer 组合回归覆盖同步/异步 scheduler、后续 HCU scheduler 适配、两阶段
协商、延迟时不分配/不抢占，以及放行后独立物理地址到达 SchedulerOutput。

真实 DP2/PD 的复现启动与请求脚本见 `benchmarks/gdn_checkpoint/`。
此前 delayer=0 的 169 项回归、DP2/P/D 各 17/17 请求及 native trace 结果见
[/jsyadmin/guanyu/qwen3_8-next-flash-PD/gdn_schedule/state-save-20261124/REPORT.md](/jsyadmin/guanyu/qwen3_8-next-flash-PD/gdn_schedule/state-save-20261124/REPORT.md)。
默认 delayer=1 组合的启动冲突与修复验证见同目录
`DELAYER-COMPATIBILITY-20261124.md`。

干净 vLLM 的测试快照、原工作区哈希清单、启动脚本、长上下文和精度原始结果存于
`/jsyadmin/guanyu/qwen3_8-next-flash-PD/qwen4-pcp/plugin_only/`。
