# Mamba/GDN 续算断点与前缀缓存

这些修复全部由 `vllm-plugin-das` 的 platform import callbacks 安装，适用于
vLLM 0.28.1 的原始代码，不需要修改 vLLM 源文件。

## 修复的问题

细粒度前缀命中或 PD 可以从物理 Mamba 块的中间恢复。例如，64 token 的
Mamba 块中，槽位 1 保存的是第 96 个 token 的状态。后续 prefill 跨过
128 时，这个旧槽位不能获得“第 128 个 token 的状态”对应的完整块哈希，
也不能以这个错误边界提供给 KV connector。

插件记录续算槽位和导出的内部断点实际对应的 token 位置。发布完整块缓存时，
将不满足块末尾位置的槽位从原生 retention mask 中排除；精确位置的部分块
哈希继续走原生 `cache_partial_block`、CoW 和 connector 路径。请求释放时
同时清理这些记录。

支持内部断点的组可以跨过续算的第一个物理块，减少长上下文的小片段 forward。
不具备内部断点的组保留原有切分规则。原生 chunk budget、Eagle block drop、
partial-tail 和 shared-prefix 的强制边界规则仍然生效。

MTP 下发布缓存时的 token 数可能包含额外的推测 token，因此插件保留**分配时**
选中的断点槽位，不根据发布时的 token 数重新计算。内部断点可以使用已经消费
初始状态的私有续算槽位，不能使用该槽位之前的列。

## 实现入口

- `patch_mamba_checkpoint_interface.py`：共享的断点位置合法性校验。
- `patch_mamba_checkpoint_cache.py`：状态位置、哈希过滤、MTP 槽位和释放清理。
- `patch_mamba_checkpoint_scheduler.py`：在内存中改写唯一的续算块停止条件，
  保留原生调度函数的其余规则；遇到未知条件时明确报兼容性错误。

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
  tests/runtime_patch/test_mamba_prefill_checkpoint.py \
  tests/runtime_patch/test_platform_framework_opt.py
```

新增用例使用真实的 vLLM KV manager，覆盖本地和外部前缀、MTP、稀疏 retention、
错误边界不得命中或 offload、分配与发布跨块、admission probe 和请求释放。
已有 checkpoint 测试通过显式 fixture 启用插件，不依赖 vLLM 工作区的改动。

干净 vLLM 的测试快照、原工作区哈希清单、启动脚本、长上下文和精度原始结果存于
`/jsyadmin/guanyu/qwen3_8-next-flash-PD/qwen4-pcp/plugin_only/`。
