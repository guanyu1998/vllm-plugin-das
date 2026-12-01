"""Retain short-tail physical addresses and native checkpoint trace evidence."""

from __future__ import annotations

import argparse
import ast
import gzip
import json
import re
from collections import Counter
from pathlib import Path


def analyze_log(path):
    independent = []
    worker_targets = []
    allocation = re.compile(
        r"EngineCore_DP(\d+).*Independent Mamba checkpoint: req=(\S+) "
        r"group=(\d+) query=\[(\d+),(\d+)\) state=(\d+) block=(\d+)"
    )
    metadata = re.compile(
        r"Worker_DP(\d+).*Mamba checkpoint metadata:.* targets=(\[.*\])$"
    )
    with path.open() as handle:
        for line in handle:
            if match := allocation.search(line):
                dp, request, group, start, end, position, block = match.groups()
                independent.append({
                    "dp": int(dp), "request": request, "group": int(group), "start": int(start),
                    "end": int(end), "position": int(position), "block": int(block),
                })
            elif match := metadata.search(line):
                for target in ast.literal_eval(match[2]):
                    if target is not None:
                        block, start, end, position = target
                        worker_targets.append({
                            "dp": int(match[1]), "block": block, "start": start,
                            "end": end, "position": position,
                        })
    return {"independent": independent, "worker_targets": worker_targets}


def analyze_trace(path):
    with gzip.open(path, "rt") as handle:
        events = json.load(handle)["traceEvents"]
    counts = Counter()
    steps = []
    for event in events:
        name = event.get("name", "")
        if event.get("cat") == "kernel":
            if "aiter_gdn_checkpoint_kernel" in name:
                counts["aiter_recurrent"] += 1
            elif "_store_recurrent_checkpoint" in name:
                counts["triton_recurrent_copy"] += 1
            elif "_store_conv_checkpoint" in name:
                counts["conv_and_ple"] += 1
        elif event.get("cat") == "user_annotation":
            match = re.fullmatch(
                r"execute_context_\d+\((\d+)\)_generation_\d+\((\d+)\)", name
            )
            if match:
                steps.append({"prefill": int(match[1]), "decode": int(match[2])})
    return {"path": str(path), "checkpoint_kernels": dict(counts), "steps": steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--require-short-tail", action="store_true")
    args = parser.parse_args()
    result = analyze_log(args.log)
    result["traces"] = [
        analyze_trace(path) for path in sorted(args.traces.glob("*.json.gz"))
    ]
    actual = {
        (row["dp"], row["block"], row["start"], row["end"], row["position"])
        for row in result["worker_targets"]
    }
    verified = [
        row for row in result["independent"]
        if (row["start"], row["end"], row["position"]) == (57600, 59999, 59904)
        and (row["dp"], row["block"], row["start"], row["end"], row["position"])
        in actual
    ]
    result["verified_short_tail_targets"] = verified
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for trace in result["traces"]:
        print(Path(trace["path"]).name, trace["checkpoint_kernels"],
              [step["prefill"] for step in trace["steps"] if step["prefill"]])
    print("Verified short-tail targets:", len(verified))
    if args.require_short_tail and not verified:
        raise SystemExit("No allocated 2399-token checkpoint reached worker metadata")
    if args.require_short_tail and (
        not result["traces"] or any(
            not trace["checkpoint_kernels"].get("conv_and_ple")
            or not (
                trace["checkpoint_kernels"].get("aiter_recurrent")
                or trace["checkpoint_kernels"].get("triton_recurrent_copy")
            )
            for trace in result["traces"]
        )
    ):
        raise SystemExit("Missing native checkpoint kernel evidence")


if __name__ == "__main__":
    main()
