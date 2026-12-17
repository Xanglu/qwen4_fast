#!/usr/bin/env python3
"""Fast edge-length Gate A parity: nospec == dflash2 == hybrid in 3 engine boots.

Tests non-multiple-of-16 prompt lengths (>64) that exercise the packed INT8 QSA
prefill permission kernel, plus one >kv_vram_cap prompt (16501) that exercises
host-spilled KV staging. All prompts are batched into one process per mode.
"""
import argparse
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS = pathlib.Path.home() / ".qwen4_fast" / "models"
FILLER = (
    "The quick brown fox jumps over the lazy dog while the agent reads code. "
    "Long-context serving must preserve exact token parity across all paths.\n"
)


def build_prompts(tokenizer, lengths):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(pathlib.Path(tokenizer) / "tokenizer.json"))
    unit = tok.encode(FILLER * 200, add_special_tokens=False).ids
    prompts = []
    for n in lengths:
        reps = (n + len(unit) - 1) // len(unit)
        prompts.append((unit * reps)[:n])
    return prompts


def parse_ids(out):
    cur = -1
    res = {}
    for line in out.splitlines():
        m = re.match(r"=== PROMPT_IDX (\d+) \(", line)
        if m:
            cur = int(m.group(1))
        elif line.startswith("ALL_NOSPEC_IDS:") or line.startswith("ALL_DFLASH2_IDS:"):
            key = "NOSPEC" if "NOSPEC" in line else "DFLASH"
            ids = line.split(":", 1)[1].strip()
            res[(cur, key)] = [int(x) for x in ids.split(",") if x]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=str(ROOT / "build-win" / "qwen4_fast_iq.exe"))
    ap.add_argument("--model", default=str(MODELS / "iq3_xxs" / "qwen4_iq.q4iq"))
    ap.add_argument("--ple-gguf", default=str(MODELS / "iq3_xxs" / "Qwen4-35B-A3B-ngram-IQ4_NL.gguf"))
    ap.add_argument("--dflash", default=str(MODELS / "iq3_xxs" / "dflash2_q4.q4iq"))
    ap.add_argument("--tokenizer", default=str(MODELS / "tokenizer-compat"))
    ap.add_argument("--expert-profile", default=str(ROOT / "profiles" / "expert_profile_q4ep.bin"))
    ap.add_argument("--lengths", default="65,67,100,156,333,16501")
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--max-seq", type=int, default=262144)
    ap.add_argument("--kv", default="int4")
    ap.add_argument("--log-dir", default=str(ROOT / "build-win" / "edge_parity_logs"))
    ap.add_argument("--timeout", type=float, default=180.0)
    args = ap.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    prompts = build_prompts(args.tokenizer, lengths)
    log_dir = pathlib.Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    ids_file = ROOT / "build-win" / "edge_parity_ids.txt"
    ids_file.write_text("\n".join(",".join(str(x) for x in p) for p in prompts) + "\n", encoding="utf-8")

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("QWEN4_CPU_SHARE", "0")
    env.setdefault("QWEN4_SCHED_SPIN", "1")
    env.setdefault("QWEN4_CPU_THREADS", "8")
    env.setdefault("QWEN4_MAIN_CPU", "15")
    env.setdefault("QWEN4_MAIN_PRIO", "2")
    env.setdefault("QWEN4_KV_POOL_SETS", "2048")
    env.setdefault("QWEN4_GPU_COLD_PCT", "50")
    env.setdefault("QWEN4_ADAPT_EARLY_SWAPS", "192")
    env.setdefault("QWEN4_ADAPT_EARLY_PERIOD", "1")
    env.setdefault("QWEN4_ADAPT_SWAPS", "64")
    env.setdefault("QWEN4_ADAPT_LATE_PERIOD", "1")

    results = {}
    for mode in ("nospec", "dflash2", "hybrid"):
        cmd = [
            args.engine,
            "--model", args.model, "--ple-gguf", args.ple_gguf, "--dflash", args.dflash,
            "--max-seq", str(args.max_seq), "--kv", args.kv, "--mode", mode,
            "--ids-file", str(ids_file), "--max-new", str(args.max_new),
            "--ple-io", "direct", "--expert-profile", args.expert_profile,
            "--vram-reserve-mb", "768", "--pf-chunk", "2048", "--tree-stop-p", "0",
            "--prefix-cache-slots", "0",
        ]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                           encoding="utf-8", errors="replace", env=env, timeout=args.timeout)
        out = p.stdout
        (log_dir / f"edge_{mode}.log").write_text(out, encoding="utf-8", errors="replace")
        if p.returncode != 0:
            print(f"FAIL {mode} rc={p.returncode}")
            return p.returncode
        parsed = parse_ids(out)
        key = "NOSPEC" if mode == "nospec" else "DFLASH"
        results[mode] = [parsed.get((i, key), []) for i in range(len(prompts))]
        print(f"[{mode}] parsed {len(prompts)} prompts: " +
              " | ".join(f"{lengths[i]}:{len(results[mode][i])}tok" for i in range(len(prompts))), flush=True)

    ok = True
    for i, n in enumerate(lengths):
        base = results["nospec"][i]
        for mode in ("dflash2", "hybrid"):
            got = results[mode][i]
            if got != base:
                diff = next((k for k in range(min(len(base), len(got))) if base[k] != got[k]), None)
                print(f"PARITY FAIL len={n} nospec vs {mode}: lens {len(base)}/{len(got)} first_diff={diff}", flush=True)
                ok = False
        if results["nospec"][i] == results["dflash2"][i] == results["hybrid"][i]:
            print(f"PARITY OK len={n}: {len(base)} tokens 0-diff ({base[:8]})", flush=True)
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
