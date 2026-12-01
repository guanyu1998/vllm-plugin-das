"""Exercise short tails, prefix reuse and concurrent serving; retain evidence."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import aiohttp
from transformers import AutoTokenizer


async def main(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True
    )

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    filler = encode("Ordinary weather was observed in the empty fields.\n")

    def padding(length):
        return (filler * (length // len(filler) + 1))[:length]

    start = encode(
        "<|im_start|>user\nRead the document and find the access code.\n<document>\n"
    )
    needle = encode("\nThe unique access code for the silver observatory is 729418.\n")
    prefix = start + padding(27000 - len(start)) + needle
    prefix += padding(54400 - len(prefix))
    assert len(prefix) == 54400
    suffixes = []
    # Eagle needs one additional matching hash unit to resume at 54400.
    shared_lookahead = padding(64)
    for index in range(args.concurrency):
        end = encode(
            f"\nRecord number {index}.\n</document>\n"
            "What is the access code for the silver observatory? "
            "Output only the six digits.\n<|im_end|>\n<|im_start|>assistant\n"
            "<think>\n\n</think>\n\n"
        )
        unique = encode(f"\nAppendix {index}: ordinary local observations.\n")
        suffixes.append(
            shared_lookahead + unique
            + padding(args.length - 54464 - len(unique) - len(end)) + end
        )
    tokens = [prefix + suffix for suffix in suffixes]
    assert all(len(prompt) == args.length for prompt in tokens)
    (out / "inputs.json").write_text(json.dumps(tokens))
    records = []
    timeout = aiohttp.ClientTimeout(total=1800)
    async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as session:

        async def request(
            prompt, phase, index, *, salt="checkpoint-shared", max_tokens=16
        ):
            payload = {
                "model": "qwen38-next",
                "prompt": prompt,
                "temperature": 0,
                "max_tokens": max_tokens,
                "cache_salt": salt,
            }
            if max_tokens == 1:
                # The PD producer sends KV only for LENGTH_CAPPED requests.
                payload["ignore_eos"] = True
            started = time.perf_counter()
            async with session.post(
                f"{args.url}/v1/completions", json=payload
            ) as response:
                data = await response.json()
                if response.status != 200:
                    raise RuntimeError(data)
            record = {
                "phase": phase,
                "index": index,
                "length": len(prompt),
                "elapsed_s": time.perf_counter() - started,
                "response": data,
            }
            text = data["choices"][0]["text"]
            record["text"] = text
            record["correct"] = max_tokens == 1 or "729418" in text
            records.append(record)
            (out / f"{phase}_{index}.json").write_text(json.dumps(record, indent=2))
            print(
                json.dumps({k: v for k, v in record.items() if k != "response"}),
                flush=True,
            )

        async with session.get(f"{args.metrics_url}/metrics") as response:
            (out / "before_metrics.txt").write_text(await response.text())
        # Different salts keep a cold short-tail check independent of warming.
        await request(tokens[0], "cold", 0, salt="checkpoint-cold")
        warm = prefix + shared_lookahead + encode(
            "\nWarmup appendix; no question follows.\n"
        )
        # floor(54500 / 64) * 64 - 64 == 54400.
        warm += padding(54500 - len(warm))
        for index in range(4):
            await request(warm, "warm", index, max_tokens=1)
        async with session.post(f"{args.profile_url}/start_profile") as response:
            if response.status != 200:
                raise RuntimeError(await response.text())
        await asyncio.gather(
            *(request(prompt, "concurrent", i) for i, prompt in enumerate(tokens))
        )
        async with session.post(f"{args.profile_url}/stop_profile") as response:
            if response.status != 200:
                raise RuntimeError(await response.text())
        await asyncio.gather(
            *(request(prompt, "cached", i) for i, prompt in enumerate(tokens))
        )
        async with session.get(f"{args.metrics_url}/metrics") as response:
            (out / "after_metrics.txt").write_text(await response.text())
    checked = [r for r in records if r["phase"] != "warm"]
    summary = {
        "passed": all(r["correct"] for r in checked),
        "count": len(checked),
        "correct": sum(r["correct"] for r in checked),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8942")
    parser.add_argument("--profile-url")
    parser.add_argument("--metrics-url")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--model", default="/models/Qwen3.8-Flash-Next-w4a8-slimquant-ngram-int8-mtp"
    )
    parser.add_argument("--length", type=int, default=59999)
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()
    args.profile_url = args.profile_url or args.url
    args.metrics_url = args.metrics_url or args.url
    asyncio.run(main(args))
