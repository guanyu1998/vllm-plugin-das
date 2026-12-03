# P 端首 token 与 Mooncake 交接

流式 `/v1/completions` 的首 token 由 P 端计算并立即返回；D 端接收完整
prompt 的 KV/GDN 状态，消费首 token，生成第二个 token。所有改动都在
`vllm-plugin-das` 内，通过 connector 和 OutputProcessor 运行时 patch 实现。

假设原 prompt 长 N，首输出为 y1：

| 阶段 | 已计算状态 | 输出历史 | 下一输入 |
| --- | --- | --- | --- |
| P 结束 | h(N)，含完整 prompt 的 KV | y1 | — |
| D 收到 cache | h(N) | y1 | y1 |
| D 首次计算后 | h(N+1) | y1、y2 | y2 |

GDN 请求使用新协议时不再裁掉最后一个 prompt token。D 的 prompt 长度仍为 N，
y1 写入 output history，因此长度限制、采样惩罚和位置编号保留原始边界。
前端 detokenizer 同样先消费 y1，并跳过已经由 P 返回的文本；未完成的 UTF-8
字符保留到后续 token。proxy 将 D 的 usage 加上首 token，统一流内 response ID。

## 启动现有 6p1d 脚本

`qwen3_8-next-flash-PD/6p1d` 已改为开发模式，`env.sh` 直接加载
`_site_v0281/vllm`、`_site_v0281/vllm-plugin-das` 及项目的 `aiter-kernel`，
proxy 同样使用源码路径。现在可以直接使用该目录的启动脚本，无需复制代码到
`runtime/`，也无需设置 Python 包装入口。见该目录 README 的预检和 PROF 命令。

以下包装入口用于仍加载 `runtime/` 的旧交接包脚本。它不修改交接包，
在每台 P/D/proxy 所在机器运行对应命令；六个 P 都要重启。

```bash
export PYTHON_BIN=/jsyadmin/guanyu/_site_v0281/vllm-plugin-das/examples/disaggregated_serving_mooncake/source_python.sh

# 在各 P 节点分别启动实例 1..6
bash /jsyadmin/guanyu/qwen3_8-next-flash-PD/6p1d/serve_prefill_mooncake.sh 1

# 在 D 节点
bash /jsyadmin/guanyu/qwen3_8-next-flash-PD/6p1d/serve_decode_mooncake.sh

# P 和 D 就绪后，在 proxy 节点
bash /jsyadmin/guanyu/qwen3_8-next-flash-PD/6p1d/run_proxy_mooncake.sh
```

包装入口仅将本插件放到 PYTHONPATH 首位，并将 proxy 路径切换到本插件；
保留原脚本的 vLLM、AITER、端口、设备、MTP3 和其他启动参数。
原 `check_handoff.py` 仍检查交接包快照；真正启动前额外打印并校验
`HCU source plugin: /jsyadmin/guanyu/_site_v0281/vllm-plugin-das/...`。
可用 `VLLM_HCU_SOURCE_PYTHON` 指定底层 Python，默认 `/usr/local/bin/python3`。

## 范围与回退

proxy 默认启用（`VLLM_HCU_MOONCAKE_FIRST_TOKEN=1`），要求两端均更新插件，
D 使用 `VLLM_USE_V2_MODEL_RUNNER=1`，当前启动脚本已设置。P 返回版本化确认，
混用旧 P 会返回显式流式错误，避免把旧路径产生的错误 token 当首 token 返回。
D 的首个输出同样携带接续确认，proxy 校验并移除后再转发，旧 D 的输出不会
被当作有效后续文本静默返回。

支持单 prompt、单 choice、显式 `max_tokens >= 1` 的流式 completions，包括
采样、token ID 输出、usage、EOS/stop token ID 和 `ignore_eos`。首 token 已终止时
直接结束；请求仅需一个 token 或客户端在 P 阶段断开时，通过 D 的
abort-before-allocation 通知回收 P 的缓存。

回收通知使用空的 D block 列表，只需要 P 确认释放，不能上报为 D 的
`finished_recving`。D 在发出这类通知前已结束请求；将通知 ACK 当作 KV 接收完成
会触发调度器 `assert req_id in self.requests`。2026-12-01 的 1P1D 压测在
HTTP warmup（输出长度 1）后触发了这个遗漏。connector 已对成功和失败回报
区分空 block 通知与实际 KV 接收；真实接收即使已取消，仍会回报以释放保留的块。

chat、非流式、多 choice、echo、字符串 stop、logprobs、结构化输出、bad_words、
session、复杂自定义参数等继续使用原路径。模型服务端默认 sampling 配置应与
P/D 一致，且不要配置默认字符串 stop 或自定义有状态 logits processor。
关闭 proxy 上的 `VLLM_HCU_MOONCAKE_FIRST_TOKEN=0` 并重启 proxy 即恢复原路径。

这项改动减少客户端 TTFT 中的 cache 交接和 D 首次计算等待。交接开销仍会体现
在第一至第二 token 的间隔；D 的首次 context forward、GDN 和 MTP 开销仍然存在，
不会自动改为 CUDA graph decode。D 的服务端 TTFT 指标此时对应客户端第二个
token，应使用客户端 TTFT、首二 token 间隔和端到端耗时评估。

## 空文本首 token 与压测计时

P 的首个 SSE 包始终携带顶层标记，例如
`"hcu_first_token":{"version":1,"token_id":248046,"prompt_tokens":250000}`。
它表示实际生成的首 token 已到达客户端，即使 `choices[0].text` 为空也成立。
特殊 token 被 `skip_special_tokens` 隐藏、UTF-8 字符尚未拼完整时都可能出现空文本。
标记只含一个 token ID 和 prompt 长度，不要求开启 `return_token_ids`，不会因此
返回整条长 prompt 的 token ID 数组；D 的内部交接确认仍由 proxy 校验后移除。

开发目录 `6p1d/mass2` 与 `1p1d/mass2` 的客户端按有效标记、非空生成
`token_ids` 或非空文本记录现有 `*_ttft_ms`，SLA 仍使用这些字段。另新增
`mean/median/p90/p95/p99_text_ttft_ms`，表示首个非空文本的到达时间。
`text_ttft_requests` 是成功请求中实际观察到非空文本的数量；完全没有可见文本时，
对应 JSON 指标为 null、CSV 为空，不将它误写为 0 ms。

心跳、usage、role/control 包不会启动 TTFT。旧服务无标记且文本为空时仍无法
确定实际首 token 到达时间，只保留原来单 token warmup 的 usage 兜底。
P 到 D 的等待仍计入首二 stream 事件间隔和 TPOT。此次计时修复需重启 proxy，
使用更新后的压测脚本重新测试；无需为这个 SSE 标记改动重启 P/D。

## 验证

```bash
cd /jsyadmin/guanyu/_site_v0281/vllm-plugin-das
PYTHONPATH="$PWD:/jsyadmin/guanyu/_site_v0281/vllm" \
VLLM_PLUGINS=__disabled__ PYTHONDONTWRITEBYTECODE=1 \
VLLM_USE_V2_MODEL_RUNNER=1 \
VLLM_SOURCE_ROOT=/usr/local/lib/python3.12/site-packages \
.venv/bin/python -m pytest -q \
  tests/runtime_patch/test_mooncake_first_token.py \
  tests/runtime_patch/test_platform_framework_opt.py \
  tests/runtime_patch/test_hcu_mooncake_contract.py \
  tests/runtime_patch/test_mooncake_bg_task_visibility.py \
  tests/patch/test_platform_dispatcher.py
```

这些测试不启动模型；覆盖真实 vLLM Request、调度器接收 cache 后不回退、
输出预算、detokenizer 接续、proxy 先返回 P token、usage 和兼容路径。
完整 GDN/MTP3 数值一致性及 250k/1250 压测需要重新启动 P/D/proxy 后验证。
这里 `VLLM_SOURCE_ROOT` 仅用于已有的独立安装版本 smoke 测试：源码树缺少
生成的 `_version.py`，其版本字符串为 `dev`；主要用例仍通过 PYTHONPATH
测试指定源码树的实现。

2026-12-01 验证结果：上述相关回归 254 项通过；补入真实 completions 接口
签名检查后，首 token 专项 27 项全部通过。Python 包装入口、原路径 proxy
`--help` 重定向以及启用 HCU 插件的 vLLM CLI `--help` 均通过；未启动模型服务。

同日修复 1P1D 的释放通知 ACK 崩溃：新增 11 项回归，其中一项在修复前通过
真实调度器回调复现 `scheduler.py:3025` 的同一断言；修复后上述五个测试文件
合计 266 项通过。覆盖空 block 通知的成功/失败、完整本地命中，以及真实 KV
接收在正常/取消请求下的多 peer 完成回报。该修复尚未重启实例做真机压测。

2026-12-02 空文本计时修复：首 token 专项 31 项通过；开发目录
`6p1d/mass2/test_prefix_cache_benchmark.py` 同时验证两份压测客户端，42 项通过。
回放覆盖 P 在 1 秒返回空文本 token、D 在 5 秒返回文本时，TTFT 为 1 秒、
text TTFT 为 5 秒；另覆盖控制包排除、空文本终止、分片/末行解析和 D 流内错误。
这些是 CPU/mock 回归，尚未重启 proxy 或重跑模型压测。
