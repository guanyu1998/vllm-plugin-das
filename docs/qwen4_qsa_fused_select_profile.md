# Qwen4Exp QSA selector A/B profiling

Set these variables before starting every worker. Both runs use the CUTLASS
sparse attention reader and the same QSA cache update path. The selector switch
defaults to `0`.

| Run | Environment | Selection path |
| --- | --- | --- |
| Baseline | `VLLM_HCU_QSA_FUSED_SELECT=0` | FA MQA score → vLLM TopK → Triton index expansion |
| Candidate | `VLLM_HCU_QSA_FUSED_SELECT=1` | FA paged selector (score, TopK, expansion) |

For both runs, set `VLLM_HCU_USE_CUSTOM_OPS=1` and
`VLLM_HCU_QSA_BACKEND=cutlass`. Restart all workers between runs. Keep model,
cache dtype, batch, prompt/output lengths, graph settings and load identical.
Enabling the fused selector with custom ops disabled or with a different QSA
backend raises an error on use, so the candidate cannot silently run the old
selection path.

The candidate uses `qsa_paged_select_tokens_func` with `max_seq_len=None`, so
CUDA Graph replay can cover longer requests. This makes the selector use the
compressed page table's capacity as its length bound, including in eager
prefill. Check the resulting score kernel and total selector time in both
profiles before comparing throughput.

In the baseline trace, expect `mqa_paged_score_mmac_*`,
`vllm::topKPerRowDecode` and `_expand_qsa_indices_kernel`. The candidate
bypasses the framework TopK and expansion calls. Inspect its actual internal
kernel sequence in the trace: one FA API call can launch multiple GPU kernels.
The worker logs `QSA legacy selection selected: FA score + framework
TopK/expansion` or `QSA fused paged selector selected: flash_attn` when the
corresponding FA entry point loads. The candidate fails explicitly if its
Python signature or native symbol is incompatible; a silent Triton fallback
would invalidate the comparison.

Make sure the worker imports this modified plugin source or an updated plugin
package. For a source checkout, confirm the path with:

```bash
python -c 'import vllm_hcu; print(vllm_hcu.__file__)'
```

The current FA wheel exposes the legacy MQA score as the private
`_mqa_paged_score_func`; this plugin uses it to keep the original baseline
available with the same FA wheel as the candidate. The fused path only needs
the new selector and sparse reader; it does not require the private MQA score.
If the baseline worker logs
`QSA backend 'cutlass' failed to load`, its trace is a Triton fallback and is
not the intended baseline.

Local GPU validation covered multiple request lengths, a request longer than
the TopK budget, causal tails, a padded row, a strided output buffer and CUDA
Graph replay from a 33-token capture to a 2603-token request. Selected token
sets matched the legacy path; BF16 reader outputs differed by at most
0.00048828125 in this small case. Model accuracy and serving performance still
require validation on the target workload.
