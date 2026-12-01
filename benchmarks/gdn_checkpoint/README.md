# 短尾 checkpoint 验证

仅修改插件；`VLLM_SOURCE_ROOT` 指向未修改的 vLLM 0.28.1 包根目录。
需要本地 Qwen3.8 Flash Next 模型、项目内 `aiter_kernel` 及两张空闲 HCU。
脚本显式使用 DP2/EP2、MTP3、3200 Mamba block、10240 batch budget 和 eager。
保留 vLLM 的默认 async scheduling。`TMPDIR` 使用短路径以满足 Unix socket 限制。

```bash
export VLLM_SOURCE_ROOT=/path/to/unmodified/vllm-package-root
export VALIDATION_ROOT=/path/to/results
DEVICES=2,3 PORT=8942 DP_PORT=29762 \
  bash benchmarks/gdn_checkpoint/serve_validation.sh > "$VALIDATION_ROOT/serve.log" 2>&1
```

健康后，在另一个终端运行：

```bash
.venv/bin/python benchmarks/gdn_checkpoint/validate.py \
  --url http://127.0.0.1:8942 --output "$VALIDATION_ROOT/requests"
```

请求包含 54400-token 前缀和一个共同的 64-token Eagle lookahead，
预热到 54500，使内部 checkpoint 恰好保存在 54400。覆盖冷启动短尾、
8 并发续算和缓存复用，
保存完整输入/响应、Prometheus metrics 和 profiler trace。
预热请求指定 `ignore_eos`，满足 P/D producer 仅对 LENGTH_CAPPED 请求
发送 KV 的现有约定。
独立槽位的 debug 日志包含 request、group、query 起止点、state 边界和物理 block。
正确性检查要求模型输出文档中的六位 access code；不用于吞吐量排名。

请求脚本完成后，可核对 scheduler 分配与 worker 收到的物理地址，并统计 kernel：

```bash
.venv/bin/python benchmarks/gdn_checkpoint/analyze.py \
  --log "$VALIDATION_ROOT/serve.log" \
  --traces "$VALIDATION_ROOT/standalone/traces" \
  --output "$VALIDATION_ROOT/checkpoint_summary.json" --require-short-tail
```

P/D 验证分别指定 `ROLE=kv_producer` 和 `ROLE=kv_consumer`，每组使用不同的
`DEVICES`、`PORT`、`DP_PORT`、`BOOTSTRAP_PORT`，再启动已有 Mooncake proxy。
通过 proxy 验证时传 `--length 60000`，因为 P 会计算到 N-1=59999。
若 proxy 没有 profiler/metrics 转发，传 `--profile-url http://P:PORT` 和
`--metrics-url http://P:PORT`，直接控制 P 的 profiler 并记录 P 的前缀命中指标。

验证生产脚本默认开启的 delayer 组合时，P 的启动环境还应指定
`VLLM_HCU_PREFILL_DELAYER=1 VLLM_HCU_PREFILL_DELAYER_MAX_WAIT_MS=50`；可用
`VLLM_HCU_PREFILL_DELAYER_TRACE_DIR=/path/to/delayer-events` 保存两阶段协商记录。
本复现脚本默认关闭 delayer，环境变量可以覆盖；现有 `2p1d-agent-loop` P
脚本默认开启 delayer。checkpoint 通过 `_update_after_schedule` 收集物理地址，
保留原生 `schedule` 供 delayer 做 AST 改写，修改后需要重启进程。
