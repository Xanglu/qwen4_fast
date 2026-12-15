#!/usr/bin/env python3
"""Local RTX 3070 / Windows benchmark wrapper around qwen4_fast_iq."""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = Path.home() / ".qwen4_fast" / "models"


def make_ids(tok, lens, prompt_set="filler"):
    prompts = []
    filler = (
        "def process_telemetry_batch(records, window_ms=250):\n"
        "    total = 0.0\n"
        "    for r in records:\n"
        "        total += r.get('latency_ms', 0.0)\n"
        "    return total / max(1, len(records))\n\n"
    )
    filler_ids = tok.encode(filler, add_special_tokens=False).ids
    corpus_ids = None
    if prompt_set == "repo":
        doc_paths = [ROOT / "README.md", ROOT / "BENCHMARK_REPORT.md", ROOT / "AUTORESEARCH_GOAL.md",
                     ROOT / "MAC_METAL_SPEC.md"]
        doc_paths += sorted((ROOT / "docs").glob("*.md"))
        parts = []
        for p in doc_paths:
            if p.exists():
                parts.append(p.read_text(encoding="utf-8", errors="replace"))
                parts.append("\n\n")
        corpus_ids = tok.encode("".join(parts), add_special_tokens=False).ids
    for target in lens:
        if target <= 64:
            s = "Explain how a CPU cache works in three clear sentences."
            ids = tok.encode(s, add_special_tokens=False).ids
        elif prompt_set == "repo":
            q = ("\n\nQuestion: Summarize the key ideas and benchmark findings in the documentation above "
                 "in a few clear paragraphs.\nAnswer:") if target <= 4096 else (
                 "\n\nQuestion: Using the documentation above, explain the details of the qwen4_fast engine, "
                 "its quantization, hybrid expert offload, and benchmark results.\nAnswer:")
            q_ids = tok.encode(q, add_special_tokens=False).ids
            n_ctx = max(1, target - len(q_ids))
            ids = corpus_ids[:n_ctx] + q_ids
        else:
            q = "\nQuestion: Summarize what the function above does in one sentence.\nAnswer:"
            reps = max(1, (target - 32) // max(1, len(filler_ids)))
            s = filler * reps + q
            ids = tok.encode(s, add_special_tokens=False).ids[:target]
        prompts.append(ids)
    return prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=str(ROOT / "build-win" / "qwen4_fast_iq.exe"))
    ap.add_argument("--model", default=str(MODELS / "iq3_xxs" / "qwen4_iq.q4iq"))
    ap.add_argument("--ple-gguf", default=str(MODELS / "iq3_xxs" / "Qwen4-35B-A3B-ngram-IQ4_NL.gguf"))
    ap.add_argument("--dflash", default=str(MODELS / "iq3_xxs" / "dflash2_q4.q4iq"))
    ap.add_argument("--tokenizer", default=str(MODELS / "tokenizer-compat"))
    ap.add_argument("--expert-profile", default=str(ROOT / "profiles" / "expert_profile_q4ep.bin"))
    ap.add_argument("--no-expert-profile", action="store_true")
    ap.add_argument("--ple-io", default="direct", choices=["auto", "direct", "ram"])
    ap.add_argument("--mode", default="hybrid")
    ap.add_argument("--kv", default="int8")
    ap.add_argument("--max-seq", type=int, default=32768)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--lens", default="24,2048,9216")
    ap.add_argument("--prompt-set", default="filler", choices=["filler", "repo"])
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--extra", default="")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--log", default=str(ROOT / "build-win" / "last_run.log"))
    ap.add_argument("--timeout", type=float, default=120.0)
    args = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(args.tokenizer) / "tokenizer.json"))
    lens = [int(x) for x in args.lens.split(",") if x.strip()]
    prompts = make_ids(tok, lens, args.prompt_set)
    ids_file = ROOT / "build-win" / "ids.txt"
    ids_file.write_text("\n".join(",".join(str(x) for x in ids) for ids in prompts) + "\n", encoding="utf-8")

    cmd = [
        args.engine,
        "--model", args.model,
        "--ple-gguf", args.ple_gguf,
        "--dflash", args.dflash,
        "--max-seq", str(args.max_seq),
        "--kv", args.kv,
        "--mode", args.mode,
        "--ids-file", str(ids_file),
        "--max-new", str(args.max_new),
        "--ple-io", args.ple_io,
    ]
    if not args.no_expert_profile and args.expert_profile and Path(args.expert_profile).exists():
        cmd += ["--expert-profile", args.expert_profile]
    if args.extra:
        cmd += args.extra.split()
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if args.threads > 0:
        env["QWEN4_CPU_THREADS"] = str(args.threads)
    print("[bench]", args.tag, "cmd:", " ".join(f'"{c}"' if " " in c else c for c in cmd[:8]), "...", flush=True)
    t0 = time.time()
    timed_out = False
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                           encoding="utf-8", errors="replace", env=env, timeout=args.timeout)
        rc = p.returncode
        out = p.stdout
    except subprocess.TimeoutExpired as e:
        timed_out = True
        rc = 124
        out = e.stdout if isinstance(e.stdout, str) else (e.stdout or b"").decode("utf-8", "replace")
        out += f"\nTIMEOUT after {args.timeout:.1f}s\n"
    wall = time.time() - t0
    p = type("P", (), {"returncode": rc})()
    Path(args.log).write_text(out, encoding="utf-8", errors="replace")
    # Print startup lines (up to first PROMPT_IDX / [NOSPEC])
    startup = []
    for line in out.splitlines():
        if line.startswith("=== PROMPT_IDX ") or line.startswith("[NOSPEC]") or line.startswith("[HYBRID]") or line.startswith("[DFLASH2]"):
            break
        startup.append(line)
    print("\n".join(startup[-18:]))
    print(f"[bench] exit={p.returncode} wall={wall:.2f}s log={args.log}")
    cur = -1
    results = []
    for line in out.splitlines():
        if line.startswith("=== PROMPT_IDX "):
            cur = int(line.split()[2])
        elif line.startswith("[NOSPEC]") or line.startswith("[DFLASH2]") or line.startswith("[HYBRID]"):
            print(f"  P{cur} {line}")
            results.append({"prompt": cur, "line": line})
        elif line.startswith("[PARITY]"):
            print(f"  P{cur} {line}")
            results.append({"prompt": cur, "line": line})
        elif line.startswith("[PROF-DEC]"):
            print(f"  P{cur} {line}")
            results.append({"prompt": cur, "line": line})
        elif "ERROR" in line or "error" in line.lower() and "warning" not in line.lower():
            print("  !!", line)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps({"tag": args.tag, "wall_s": wall, "exit": p.returncode,
                                                   "prompt_lens": [len(x) for x in prompts], "results": results,
                                                   "startup": startup}, indent=2), encoding="utf-8")
    return p.returncode


if __name__ == "__main__":
    sys.exit(main())
