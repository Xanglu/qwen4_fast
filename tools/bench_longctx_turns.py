#!/usr/bin/env python3
"""Repeatable 2-turn cached-prefix prefill benchmark for qwen4_fast_iq.

For each requested prefix length N, builds a prompt P1 of N tokens and a follow-up
prompt P2 = P1 + suffix tokens (default 2048), then runs both in one engine process
with prefix cache enabled. P2's prefill is the OpenCode/agent "real turn" shape:
a long cached prefix plus a fresh suffix. Optionally multiple prefix lengths are
batched into one engine boot to avoid per-boot weight-load overhead.
"""
import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS = pathlib.Path.home() / ".qwen4_fast" / "models"
DEFAULT_ENGINE = ROOT / "build-win" / "qwen4_fast_iq.exe"

FILLER = (
    "def process_turn(records, window_ms=250):\n"
    "    total = 0.0\n"
    "    for r in records:\n"
    "        total += float(r.get('latency_ms') or 0.0)\n"
    "    return total / max(1, len(records))\n\n"
    "Long-context agent turns reuse a large cached prompt prefix and append a "
    "fresh suffix of tool output or conversation tokens.\n\n"
)


def make_ids(tokenizer, prefixes, suffix):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(pathlib.Path(tokenizer) / "tokenizer.json"))
    unit_ids = tok.encode(FILLER * 200, add_special_tokens=False).ids
    suffix_ids = unit_ids[:suffix]
    prompts = []
    for n in prefixes:
        ids = (unit_ids * ((n + len(unit_ids) - 1) // len(unit_ids)))[:n]
        prompts.append((n, ids, ids + suffix_ids))
    return prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=str(DEFAULT_ENGINE))
    ap.add_argument("--model", default=str(MODELS / "iq3_xxs" / "qwen4_iq.q4iq"))
    ap.add_argument("--ple-gguf", default=str(MODELS / "iq3_xxs" / "Qwen4-35B-A3B-ngram-IQ4_NL.gguf"))
    ap.add_argument("--dflash", default=str(MODELS / "iq3_xxs" / "dflash2_q4.q4iq"))
    ap.add_argument("--tokenizer", default=str(MODELS / "tokenizer-compat"))
    ap.add_argument("--expert-profile", default=str(ROOT / "profiles" / "expert_profile_q4ep.bin"))
    ap.add_argument("--prefixes", default="26000,55000", help="Comma-separated cached prefix token lengths")
    ap.add_argument("--suffix", type=int, default=2048, help="Fresh suffix token length")
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--max-seq", type=int, default=262144)
    ap.add_argument("--kv", default="int4")
    ap.add_argument("--mode", default="hybrid")
    ap.add_argument("--pf-chunk", type=int, default=2048)
    ap.add_argument("--prefix-cache-slots", type=int, default=8)
    ap.add_argument("--vram-reserve-mb", type=int, default=768)
    ap.add_argument("--extra", default="")
    ap.add_argument("--profile-prefill", action="store_true")
    ap.add_argument("--stage-log", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "build-win" / "log_longctx_turns.txt"))
    ap.add_argument("--json", default="")
    ap.add_argument("--timeout", type=float, default=180.0)
    args = ap.parse_args()

    prefixes = [int(x) for x in args.prefixes.split(",") if x.strip()]
    pairs = make_ids(args.tokenizer, prefixes, args.suffix)
    ids_file = ROOT / "build-win" / "longctx_turns_ids.txt"
    lines = []
    for n, p1, p2 in pairs:
        lines.append(",".join(str(x) for x in p1))
        lines.append(",".join(str(x) for x in p2))
    ids_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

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
        "--ple-io", "direct",
        "--pf-chunk", str(args.pf_chunk),
        "--prefix-cache-slots", str(args.prefix_cache_slots),
        "--vram-reserve-mb", str(args.vram_reserve_mb),
        "--tree-stop-p", "0",
    ]
    if args.expert_profile:
        cmd[cmd.index("--ple-io"):cmd.index("--ple-io")] = ["--expert-profile", args.expert_profile]
    if args.extra:
        cmd += args.extra.split()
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
    if args.profile_prefill:
        env["QWEN4_PROF_PREFILL"] = "1"
    if args.stage_log:
        env["QWEN4_KV_STAGE_LOG"] = "1"

    print("[longctx] engine cmd:", " ".join(cmd[:9]), "...", flush=True)
    t0 = time.time()
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding="utf-8", errors="replace", env=env,
                           timeout=args.timeout)
        rc = p.returncode
        out = p.stdout
    except subprocess.TimeoutExpired as e:
        rc = 124
        raw = e.stdout if isinstance(e.stdout, str) else (e.stdout or b"").decode("utf-8", "replace")
        out = raw + f"\nTIMEOUT after {args.timeout:.1f}s\n"
    wall = time.time() - t0
    out_path = pathlib.Path(args.out)
    out_path.write_text(out, encoding="utf-8", errors="replace")

    cur = -1
    prompts = []
    prof = []
    # stderr (PROF-PREFILL) is unbuffered while stdout prompt lines are block-buffered,
    # so associate the ordered profile lines with prompts by index after parsing.
    prof_lines = []
    for line in out.splitlines():
        if line.startswith("=== PROMPT_IDX "):
            m = re.match(r"=== PROMPT_IDX (\d+) \((\d+) tokens\) ===", line)
            if m:
                cur = int(m.group(1))
                prompts.append({"prompt": cur, "tokens": int(m.group(2))})
        elif line.startswith("[HYBRID]") or line.startswith("[NOSPEC]") or line.startswith("[DFLASH2]"):
            m = re.search(r"(\d+) tokens \| ([\d.]+) tok/s \|.*?prefill=([\d.]+) tok/s \(ttft=([\d.]+)s\).*?first 16 ids:([^\n]*)", line)
            if m and prompts and prompts[-1]["prompt"] == cur:
                prompts[-1].update({
                    "gen_tokens": int(m.group(1)),
                    "decode_tps": float(m.group(2)),
                    "prefill_tps": float(m.group(3)),
                    "ttft_s": float(m.group(4)),
                    "first_ids": m.group(5).strip().split(),
                    "line": line.strip(),
                })
        elif line.startswith("[PROF-PREFILL]"):
            prof_lines.append(line.strip())
        elif line.startswith("[qwen4_fast_iq] KV prefill stage:") or line.startswith("[prefix-cache]"):
            if prompts:
                prompts[-1].setdefault("log_extra", []).append(line.strip())
            else:
                prof.append(line.strip())
    for i, q in enumerate(prompts):
        q.pop("log_extra", None)
        if i < len(prof_lines):
            q["prof_prefill"] = prof_lines[i]
    # Attach stage/prefix-cache/thinking-budget stderr lines globally (interleaving-safe).
    stderr_extra = [l.strip() for l in out.splitlines()
                    if l.startswith("[qwen4_fast_iq] KV prefill stage:")
                    or l.startswith("[prefix-cache]")
                    or l.startswith("[gen] thinking-budget")]
    for i, q in enumerate(prompts):
        q["log_extra"] = stderr_extra

    print(f"[longctx] rc={rc} wall={wall:.2f}s log={out_path}", flush=True)
    result_pairs = []
    for pi, (n, _, p2) in enumerate(pairs):
        i1, i2 = pi * 2, pi * 2 + 1
        r1 = prompts[i1] if i1 < len(prompts) else {}
        r2 = prompts[i2] if i2 < len(prompts) else {}
        pair = {
            "prefix_tokens": n,
            "suffix_tokens": args.suffix,
            "fill_prompt": r1,
            "suffix_prompt": r2,
        }
        result_pairs.append(pair)
        print(f"  prefix={n}: fill={(r1.get('prefill_tps'))} tok/s (ttft={r1.get('ttft_s')}s) | "
              f"suffix fresh={r2.get('prefill_tps')} tok/s (ttft={r2.get('ttft_s')}s) | "
              f"suffix ids={' '.join(r2.get('first_ids', [])[:8])}", flush=True)
        if r2.get("prof_prefill"):
            print("    " + r2["prof_prefill"], flush=True)
        for ex in r2.get("log_extra", []):
            print("    " + ex, flush=True)
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps({
            "prefixes": prefixes, "suffix": args.suffix, "wall_s": wall, "rc": rc,
            "pairs": result_pairs,
        }, indent=2), encoding="utf-8")
    return rc


if __name__ == "__main__":
    sys.exit(main())
