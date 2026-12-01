# Qwen4Exp 长上下文 PCP

实现位于 HCU 插件内，不需要修改 vLLM 源码。目标模型是
`Qwen3.8-Flash-Next-w4a8-slimquant-ngram-int8-mtp` 的 Qwen4Exp 架构。
真实四卡实验覆盖 60k、128k、250k 输入；CPU 权重/布局测试覆盖 PCP2/4/8。

## 切分边界

| 部分 | 执行方式 | 原因 |
| --- | --- | --- |
| HC、归一化、MoE | 按 PCP token 分片 | 每个 token 的计算独立，MoE 沿用 EP |
| GDN 投影、卷积、递归状态 | 按 key/value head 分片，每个 head 看完整有序序列 | head 相互独立；直接切断序列会丢失卷积历史和递归状态 |
| GDN 输出投影 | 各 head 产生部分和，然后 reduce-scatter 回 token 分片 | 保留 HC/MoE 的局部 token 布局 |
| QSA 的 Q 投影、索引打分、top-k、稀疏读取、输出投影 | 按查询 token 分片 | 每个查询可独立计算，保留全局 request/position/cache 地址 |
| QSA 的原始 key、压缩状态、main KV | 收集完整有序 K/V，缓存复制 | 压缩边界必须沿用原始请求顺序；两个 KV head 的复制成本较小 |
| PLE ngram、短卷积 | 全局有序 token；词表按 PCP 分片并归约查表结果 | ngram 和短卷积需要相邻 token，预取也必须使用全局 input_ids |
| 纯 decode | 输入已复制，省略输入 all-gather；GDN 部分和 all-reduce | 避免逐层重复收集相同 token |

混合 prefill/decode、非整除分片和 padding 均使用 PCP manager 的还原索引，
不能走纯 decode 的快捷路径。GDN 状态、短卷积和 QSA 压缩器使用全局请求元数据；
QSA 查询只选择自己的 `token_to_req`、`logical_positions`、`visible_blocks`。
全局 TP group 和共享 parallel_config 不会被改写。

## 配置

需要 Model Runner V2、TP1、PP1、DCP1、EP、eager，条件生成模型加
`--language-model-only`。MTP 和 Mooncake 的接入与验证范围见
[PCP MTP/PD 文档](qwen4_pcp_mtp_pd.md)；LoRA 和 EPLB 当前仍被显式拒绝。
不改变原有 PCP1、DeepSeek、GLM 或 SP 路径。

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
vllm serve /models/Qwen3.8-Flash-Next-w4a8-slimquant-ngram-int8-mtp \
  --tensor-parallel-size 1 --data-parallel-size 1 \
  --prefill-context-parallel-size 4 --enable-expert-parallel \
  --enable-ep-weight-filter --moe-backend aiter \
  --enforce-eager --no-async-scheduling --language-model-only \
  --engram-config.cpu_offload=true --engram-config.embedding_across_dp=true \
  --gdn-prefill-backend hcu-aiter --kv-cache-dtype fp8_e5m2 \
  --max-model-len 262144 --max-num-batched-tokens 32768 \
  --enable-prefix-caching --mamba-cache-mode align --prefix-match-unit 64 \
  --enable-mamba-fine-grained-prefix-cache \
  --additional-config '{"qwen4_pcp_gdn_mode":"head","qwen4_pcp_qsa_mode":"local"}'
```

完整环境变量、端口和缓存目录见实验目录 `scripts/serve.sh`。
默认采用 GDN head 切分与 QSA local 查询。
设置 `VLLM_HCU_QWEN4_PCP_GDN_PREFIX_SCAN=1` 可开启 GDN token 分片与跨卡
状态前缀扫描；开关优先于命令中的 head 配置，详细计算、缓存和验证范围见
[GDN prefix scan](qwen4_gdn_prefix_scan.md)。未设置该变量时沿用默认 head 模式。
`qwen4_pcp_gdn_mode=replicated` 保留 GDN 复制对照；
`qwen4_pcp_qsa_mode=replicated` 保留 QSA 完整复制对照。
切换策略必须重启实例；策略存在 `additional_config` 中，参与配置哈希。

## 验证与实验

全部日志、输入、原始响应、失败启动记录、脚本和编译缓存位于：

`/jsyadmin/guanyu/qwen3_8-next-flash-PD/qwen4-pcp`

`REPORT.md` 记录实测最优配置、完整比较表和精度结果；
`results/normalized.jsonl` 保存成功和失败候选；`logs/*/command.txt` 保存实际命令。
性能指标是并发 1、随机 token 输入、输出 1 token 的首 token 延迟，
不能代替高并发吞吐或 PD/MTP 部署性能。搜索限定同样四张 HCU、同一模型和精度，
比较 GDN/QSA 切分与 8k/16k/32k 预填充批次，不声称所有拓扑的全局最优。

精度使用原始 `/jsyadmin/guanyu/qwen3_8-next-flash-PD/test.sh acc`，
默认 HumanEval 32 条、temperature=0；报告同时注明样本数。
另有 60,003/128,003/250,003 token 检索、前缀缓存复用和并发请求验证。
