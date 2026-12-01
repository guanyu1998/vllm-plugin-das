#!/usr/bin/env bash
# Use as PYTHON_BIN for the existing 6p1d scripts, which overwrite PYTHONPATH.
set -euo pipefail
plugin_source_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source_python="${VLLM_HCU_SOURCE_PYTHON:-/usr/local/bin/python3}"

if [[ "${1:-}" == */tools/check_handoff.py ]]; then
    # That checker validates the immutable handover snapshot, including paths
    # to its own bundled .so. Keep it intact; check the overlay on launch below.
    echo 'Checking bundled handover snapshot; source plugin overlay is checked separately at launch.' >&2
    exec "$source_python" "$@"
fi

export PYTHONPATH="${plugin_source_root}${PYTHONPATH:+:${PYTHONPATH}}"
source_args=("$@")
source_launch=0
if [[ "${1:-}" == -m && "${2:-}" == vllm.entrypoints.cli.main ]]; then
    source_launch=1
fi
for ((source_index=0; source_index<${#source_args[@]}; source_index++)); do
    if [[ "${source_args[$source_index]}" == */mooncake_connector_proxy_hcu.py ]]; then
        source_args[$source_index]="${plugin_source_root}/examples/disaggregated_serving_mooncake/mooncake_connector_proxy_hcu.py"
        source_launch=1
        break
    fi
done
if [[ "$source_launch" == 1 ]]; then
    "$source_python" - "$plugin_source_root" <<'PY'
import importlib.util
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve()
spec = importlib.util.find_spec("vllm_hcu")
if spec is None or not Path(spec.origin).resolve().is_relative_to(root):
    raise SystemExit(f"Source plugin resolution failed: {spec}")
from vllm_hcu.first_token import FIRST_TOKEN_VERSION
print(f"HCU source plugin: {spec.origin}; first-token protocol={FIRST_TOKEN_VERSION}", flush=True)
PY
fi
exec "$source_python" "${source_args[@]}"
