#!/usr/bin/env python3
"""Benchmark PolyStrata's strata-poly engine on the same saved 2-turn prompts as
tools/bench_longctx_turns.py.

Reads C:\\Users\\Jacob\\Projects\\qwen4-3070\\build-win\\longctx_turns_ids.txt (alternating
prefix fill prompt, prefix+suffix prompt) and drives `strata-poly --serve` over its
line protocol: `GEN <max_new> <ids...>` -> `T <id>` lines -> `DONE ...`.
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOC_MODELS = pathlib.Path.home() / "Documents" / "Strata" / "Models" / "qwen4-35b-a3b"
DEFAULT_ENGINE = pathlib.Path.home() / ".polystrata_bench" / "engine" / "strata-poly.exe"


def run_prompts(engine, args, prompts, max_new, grep_log):
    cmd = [str(engine), "--serve", *args]
    print("[poly] cmd:", " ".join(cmd), flush=True)
    logf = open(grep_log, "w", encoding="utf-8", errors="replace")
    t_start = time.time()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=logf,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    ready = False
    t_ready = None
    line = proc.stdout.readline()
    while line:
        if line.startswith("READY"):
            ready = True
            t_ready = time.time()
            print(f"[poly] READY after {t_ready - t_start:.1f}s: {line.strip()}", flush=True)
            break
        if line.startswith("ERR"):
            print("[poly] startup ERR:", line.strip(), flush=True)
        line = proc.stdout.readline()
    if not ready:
        proc.kill()
        logf.close()
        raise RuntimeError("engine did not become READY")

    results = []
    for idx, ids in enumerate(prompts):
        payload = f"GEN {max_new} " + ",".join(str(x) for x in ids) + "\n"
        t_send = time.time()
        proc.stdin.write(payload)
        proc.stdin.flush()
        first_t = None
        toks = []
        done_line = None
        resume = None
        pp_lines = 0
        while True:
            out = proc.stdout.readline()
            if out == "":
                raise RuntimeError(f"engine closed stdout on prompt {idx}")
            s = out.strip()
            if s.startswith("T "):
                now = time.time()
                if first_t is None:
                    first_t = now
                toks.append(int(s.split()[1]))
            elif s.startswith("RESUME "):
                resume = int(s.split()[1])
            elif s.startswith("PP "):
                pp_lines += 1
            elif s.startswith("DONE"):
                done_line = s
                break
            elif s.startswith("ERR"):
                raise RuntimeError(f"engine ERR: {s}")
        t_done = time.time()
        f = done_line.split()
        rec = {
            "prompt_idx": idx,
            "prompt_tokens": len(ids),
            "wall_ttft_s": (first_t - t_send) if first_t else None,
            "wall_total_s": t_done - t_send,
            "tokens": toks,
            "resume_line": resume,
            "done": done_line,
        }
        try:
            rec.update({
                "generated": int(f[1]),
                "prompt_n": int(f[2]),
                "prompt_ms": float(f[3]),
                "decode_ms": float(f[4]),
                "finish": f[5],
                "draft_accepted": int(f[6]),
                "draft_offered": int(f[7]),
                "reused": int(f[8]),
                "hits": int(f[9]),
                "lookups": int(f[10]),
                "prompt_read": int(f[14]),
                "offloaded": int(f[15]),
            })
            if rec["prompt_ms"] > 0:
                fresh = rec["prompt_read"] if rec.get("prompt_read") else rec["prompt_n"] - rec["reused"]
                rec["fresh_prefill_tps_by_prompt_ms"] = fresh / (rec["prompt_ms"] / 1000.0)
            if rec["decode_ms"] > 0:
                rec["decode_tps_by_decode_ms"] = rec["generated"] / (rec["decode_ms"] / 1000.0)
        except Exception as e:
            rec["parse_error"] = str(e)
        results.append(rec)
        print(
            f"[poly] prompt{idx} n={len(ids)} ttft={rec['wall_ttft_s']:.3f}s total={rec['wall_total_s']:.3f}s "
            f"gen={rec.get('generated')} reused={rec.get('reused')} read={rec.get('prompt_read')} "
            f"prompt_ms={rec.get('prompt_ms')} decode_ms={rec.get('decode_ms')} "
            f"fresh_tps={rec.get('fresh_prefill_tps_by_prompt_ms', 0):.1f} dec_tps={rec.get('decode_tps_by_decode_ms', 0):.1f} "
            f"drafts={rec.get('draft_accepted')}/{rec.get('draft_offered')} ids={' '.join(map(str, toks[:8]))}",
            flush=True,
        )
    try:
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
    except Exception:
        pass
    try:
        proc.wait(timeout=10)
    except Exception:
        proc.kill()
    logf.close()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=str(DEFAULT_ENGINE))
    ap.add_argument("--model", default=str(DOC_MODELS / "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-abliterated-00001-of-00002.gguf"))
    ap.add_argument("--ple-gguf", default=str(DOC_MODELS / "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"))
    ap.add_argument("--ids-file", default=str(ROOT / "build-win" / "longctx_turns_ids.txt"))
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--max-context", type=int, default=262144)
    ap.add_argument("--kv", default="q4_0")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--vram-reserve-mib", type=int, default=512)
    ap.add_argument("--prompt-batch", type=int, default=4096)
    ap.add_argument("--extra", default="")
    ap.add_argument("--limit-prompts", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", required=True)
    args = ap.parse_args()

    prompts = []
    for line in pathlib.Path(args.ids_file).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            prompts.append([int(x) for x in line.split(",")])
    if args.limit_prompts:
        prompts = prompts[: args.limit_prompts]

    eng_args = [
        "--model", args.model,
        "--ple-gguf", args.ple_gguf,
        "--max-context", str(args.max_context),
        "--kv", args.kv,
        "--threads", str(args.threads),
        "--vram-reserve-mib", str(args.vram_reserve_mib),
        "--prompt-batch", str(args.prompt_batch),
    ]
    if args.extra:
        eng_args += args.extra.split()
    t0 = time.time()
    res = run_prompts(args.engine, eng_args, prompts, args.max_new, args.log)
    out = {
        "engine": str(args.engine),
        "args": eng_args,
        "max_new": args.max_new,
        "wall_s": time.time() - t0,
        "results": res,
    }
    pathlib.Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[poly] wrote {args.out} wall={out['wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
