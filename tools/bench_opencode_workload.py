#!/usr/bin/env python3
"""Long-context multi-turn agent workload benchmark for tools/serve.py.

Reproduces the OpenCode-style workload: a large growing conversation with tools
enabled, streaming responses, tool-call turns, and prefix-cache reuse across turns.
It talks to an already running OpenAI-compatible local server (default
http://127.0.0.1:8080/v1) and records per-turn engine telemetry plus wall/TTFT.

Example (with tools/serve.py already running on port 8080):
  python tools/bench_opencode_workload.py \
      --out benchmarks/rtx3070_opencode_longctx_20261216/synthetic_run.json
"""
import argparse
import json
import pathlib
import statistics
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_TOKENIZER = pathlib.Path.home() / ".qwen4_fast" / "models" / "tokenizer-compat"

TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    }},
    {"type": "function", "function": {
        "name": "bash",
        "description": "Run a shell command in the current project",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
    }},
    {"type": "function", "function": {
        "name": "read",
        "description": "Read a file from the project",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    }},
]

DOC_UNIT = (
    "def process_telemetry_batch(records, window_ms=250):\n"
    "    total = 0.0\n"
    "    count = 0\n"
    "    for r in records:\n"
    "        if r.get('latency_ms') is None:\n"
    "            continue\n"
    "        total += float(r['latency_ms'])\n"
    "        count += 1\n"
    "    return total / max(1, count)\n\n"
    "The service records prompt processing latency, decode throughput, expert cache "
    "hits, and per-turn state so that long-context coding sessions can be profiled.\n\n"
)


def load_tokenizer(path):
    try:
        from tokenizers import Tokenizer
        return Tokenizer.from_file(str(pathlib.Path(path) / "tokenizer.json"))
    except Exception:
        return None


def tok_len(tok, text):
    if tok is not None:
        return len(tok.encode(text, add_special_tokens=False).ids)
    return max(1, len(text) // 4)


def tok_slice_text(tok, text, n_tokens):
    """Return a deterministic prefix of `text` approximately `n_tokens` long."""
    if n_tokens <= 0:
        return ""
    if tok is not None:
        ids = tok.encode(text, add_special_tokens=False).ids
        if len(ids) >= n_tokens:
            out = tok.decode(ids[:n_tokens], skip_special_tokens=False)
            return out if out else ("x" * n_tokens)
        reps = (n_tokens + len(ids) - 1) // max(1, len(ids))
        ids = (ids * reps)[:n_tokens]
        out = tok.decode(ids, skip_special_tokens=False)
        return out if out else ("x" * n_tokens)
    return (text * ((n_tokens * 4) // max(1, len(text)) + 1))[: n_tokens * 4]


def filler_tokens(tok, n_tokens):
    if n_tokens <= 0:
        return ""
    if tok is not None:
        unit_ids = tok.encode(DOC_UNIT, add_special_tokens=False).ids
    else:
        unit_ids = None
    if not unit_ids:
        return (DOC_UNIT * ((n_tokens * 4) // max(1, len(DOC_UNIT)) + 1))[: n_tokens * 4]
    reps = (n_tokens + len(unit_ids) - 1) // len(unit_ids)
    ids = (unit_ids * reps)[:n_tokens]
    out = tok.decode(ids, skip_special_tokens=False)
    return out if out else ("x" * n_tokens)


def approx_msg_tokens(tok, messages):
    # Chat template adds a few special tokens per message; include a small margin.
    return sum(tok_len(tok, str(m.get("content") or "")) + 16 for m in messages)


def parse_sse(raw):
    content, reasoning = [], []
    tool_calls = {}
    finish = None
    usage = None
    first_delta_t = None
    got_tool = False
    for line in raw.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[6:]
        if payload == "[DONE]":
            break
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if obj.get("usage"):
            usage = obj["usage"]
        for ch in obj.get("choices", []):
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            de = ch.get("delta") or {}
            if de.get("content"):
                content.append(de["content"])
            if de.get("reasoning_content"):
                reasoning.append(de["reasoning_content"])
            for tc in de.get("tool_calls", []):
                got_tool = True
                idx = tc.get("index", 0)
                cur = tool_calls.setdefault(idx, {"id": "", "type": "function",
                                                   "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    cur["id"] += tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    cur["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    cur["function"]["arguments"] += fn["arguments"]
    calls = [tool_calls[k] for k in sorted(tool_calls)]
    for i, c in enumerate(calls):
        if not c["id"]:
            c["id"] = f"call_bench_{i}"
    return {
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "tool_calls": calls,
        "finish_reason": finish,
        "usage": usage,
        "has_tool_call": got_tool,
    }


def http_json(url, payload=None, timeout=30):
    if payload is None:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def stream_chat(base_url, payload, timeout):
    url = base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    first_t = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        chunks = []
        for raw in r:
            ln = raw.decode("utf-8", "replace")
            if first_t is None and ln.startswith("data: ") and '"delta"' in ln:
                try:
                    o = json.loads(ln[6:])
                    for ch in o.get("choices", []):
                        de = ch.get("delta") or {}
                        if de.get("content") or de.get("reasoning_content") or de.get("tool_calls"):
                            first_t = time.time()
                except Exception:
                    pass
            chunks.append(ln)
    wall = time.time() - t0
    res = parse_sse("".join(chunks))
    res["wall_sec"] = wall
    res["ttft_sec"] = (first_t - t0) if first_t is not None else None
    return res


def read_new_log(path, offset):
    if not path or not pathlib.Path(path).exists():
        return [], offset
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read()
            new_offset = f.tell()
        return data.decode("utf-8", "replace").splitlines(), new_offset
    except OSError:
        return [], offset


def parse_log_metrics(lines):
    reused = prefilled = None
    gen = None
    for ln in lines:
        # A single reply may run two engine phases (thinking close); the server's
        # reported prefill_tps belongs to phase 1, so keep the first cache pair.
        if ln.startswith("[prefix-cache] reused=") and reused is None:
            try:
                parts = ln.split()
                reused = int(parts[1].split("=")[1])
                prefilled = int(parts[2].split("=")[1])
            except Exception:
                pass
        if ln.startswith("[gen] "):
            gen = ln
    return reused, prefilled, gen


def stats(vals):
    if not vals:
        return None
    s = sorted(vals)
    return {"n": len(s), "min": s[0], "median": statistics.median(s),
            "mean": sum(s) / len(s), "max": s[-1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER))
    ap.add_argument("--target-prompts", default="7500,16000,32000,64000,96000",
                    help="Comma-separated target prompt lengths (tokens) across turns")
    ap.add_argument("--base-context-tokens", type=int, default=6500,
                    help="Initial system prompt repo-context size (tokens)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--thinking-budget", type=int, default=0)
    ap.add_argument("--server-err-log", default=str(pathlib.Path.home() / ".qwen4_fast" / "server.err.log"))
    ap.add_argument("--out", default=str(ROOT / "build-win" / "opencode_workload_last.json"))
    ap.add_argument("--timeout", type=float, default=300.0)
    args = ap.parse_args()

    tok = load_tokenizer(args.tokenizer)
    targets = [int(x) for x in args.target_prompts.split(",") if x.strip()]
    if not targets:
        sys.exit("no target prompts")
    targets.sort()

    base_ctx = tok_slice_text(tok, (DOC_UNIT * 400), args.base_context_tokens)
    system_prompt = (
        "You are OpenCode, an expert coding agent working in a local repository. "
        "Use the provided tools when needed and keep answers concise.\n\n"
        "Repository context:\n" + base_ctx
    )
    messages = [{"role": "system", "content": system_prompt}]
    log_path = args.server_err_log
    log_offset = pathlib.Path(log_path).stat().st_size if log_path and pathlib.Path(log_path).exists() else 0
    results = []
    prev = None

    for ti, target in enumerate(targets):
        if ti == 0:
            messages.append({
                "role": "user",
                "content": "Inspect the repository context above, then call the get_weather tool for Tokyo to verify tool execution.",
            })
        else:
            # Append the previous assistant response before its tool result / next user turn.
            if prev is not None:
                amsg = {"role": "assistant", "content": prev["content"] or None}
                if prev["tool_calls"]:
                    amsg["tool_calls"] = prev["tool_calls"]
                if amsg["content"] is None and not amsg.get("tool_calls"):
                    amsg["content"] = ""
                messages.append(amsg)
                if prev["tool_calls"]:
                    tcs = prev["tool_calls"]
                    for ci, tc in enumerate(tcs):
                        tool_name = tc["function"]["name"]
                        # Size the last tool result so the turn approaches `target`.
                        cur_est = approx_msg_tokens(tok, messages) + 64 * len(tcs)
                        per = max(32, (target - cur_est) // max(1, len(tcs)))
                        if ci == len(tcs) - 1:
                            per = max(32, target - cur_est - 80)
                        body = '{"ok":true,"tool":"%s","result":"' % tool_name
                        fill = filler_tokens(tok, max(0, per - 8))
                        body += fill.replace("\\", "\\\\").replace('"', '\\"') + '"}'
                        messages.append({"role": "tool", "tool_call_id": tc["id"], "content": body})
            messages.append({
                "role": "user",
                "content": ("Continue the repository review. Use the get_weather tool for Tokyo when helpful, "
                            f"then summarize what you found for target context {target} tokens."),
            })
            # If the previous assistant had no tool call, grow the user context with a deterministic update.
            if prev is None or not prev["tool_calls"]:
                cur_est = approx_msg_tokens(tok, messages)
                need = max(32, target - cur_est)
                messages[-1]["content"] += "\n\nAdditional context update:\n" + filler_tokens(tok, need)
            else:
                cur_est = approx_msg_tokens(tok, messages)
                if cur_est < target - 64:
                    messages[-1]["content"] += "\n\nAdditional context update:\n" + filler_tokens(tok, target - cur_est)

        payload = {
            "model": args.model,
            "messages": messages,
            "tools": TOOLS,
            "max_tokens": args.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "reasoning_effort": args.reasoning_effort,
        }
        if args.thinking_budget > 0:
            payload["thinking_budget"] = args.thinking_budget

        # Read telemetry before/after to pair the completed request with engine stats.
        t_start = time.time()
        res = stream_chat(args.base_url, payload, args.timeout)
        new_lines, log_offset = read_new_log(log_path, log_offset)
        reused, prefilled, gen_line = parse_log_metrics(new_lines)
        tel = {}
        try:
            tel = http_json(args.base_url.rstrip("/") + "/telemetry", timeout=10)
        except Exception:
            pass
        usage = res.get("usage") or {}
        prompt_tokens = tel.get("last_prompt_tokens") or usage.get("prompt_tokens")
        comp_tokens = tel.get("last_completion_tokens") or usage.get("completion_tokens")
        prefill_tps = tel.get("last_prefill_tps")
        decode_tps = tel.get("last_decode_tps")
        avg_accept = tel.get("last_avg_accept")
        finish = tel.get("last_finish_reason") or res.get("finish_reason")
        rec = {
            "turn": ti,
            "target_prompt_tokens": target,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": comp_tokens,
            "prefix_reused": reused,
            "fresh_prefilled": prefilled if prefilled is not None else (
                max(0, prompt_tokens - reused) if (prompt_tokens is not None and reused is not None) else prompt_tokens),
            "prefill_tps": prefill_tps,
            "decode_tps": decode_tps,
            "avg_accept": avg_accept,
            "finish_reason": finish,
            "tool_calls": len(res["tool_calls"]),
            "tool_names": [c["function"]["name"] for c in res["tool_calls"]],
            "wall_sec": round(res["wall_sec"], 4),
            "ttft_sec": round(res["ttft_sec"], 4) if res["ttft_sec"] is not None else None,
            "content_chars": len(res["content"]),
            "reasoning_chars": len(res["reasoning"]),
            "gen_line": gen_line,
        }
        results.append(rec)
        prev = res
        print(f"turn {ti}: prompt={prompt_tokens} reused={reused} fresh={rec['fresh_prefilled']} "
              f"pf={prefill_tps} tok/s dec={decode_tps} tok/s acc={avg_accept} "
              f"comp={comp_tokens} finish={finish} wall={res['wall_sec']:.2f}s "
              f"ttft={rec['ttft_sec']} tools={rec['tool_names']}", flush=True)

    pref_vals = [r["prefill_tps"] for r in results if r["prefill_tps"]]
    dec_vals = [r["decode_tps"] for r in results if r["decode_tps"]]
    fresh_pairs = [(r["fresh_prefilled"], r["prefill_tps"]) for r in results
                   if r["fresh_prefilled"] and r["prefill_tps"]]
    dec_pairs = [(max((r["completion_tokens"] or 1) - 1, 0), r["decode_tps"]) for r in results if r["decode_tps"]]
    summary = {
        "workload": "synthetic long-context multi-turn tool-enabled agent",
        "base_url": args.base_url,
        "model": args.model,
        "targets": targets,
        "max_tokens": args.max_tokens,
        "reasoning_effort": args.reasoning_effort,
        "turns": len(results),
        "prompt_tokens": stats([r["prompt_tokens"] for r in results if r["prompt_tokens"]]),
        "prefix_reused_total": sum(r["prefix_reused"] or 0 for r in results),
        "fresh_prefilled_total": sum(r["fresh_prefilled"] or 0 for r in results),
        "prefill_tps": stats(pref_vals),
        "fresh_prefill_tps_weighted": (sum(n for n, _ in fresh_pairs) /
                                       sum(n / t for n, t in fresh_pairs)) if fresh_pairs else None,
        "decode_tps": stats(dec_vals),
        "decode_tps_weighted": (sum(n for n, _ in dec_pairs) /
                                sum(n / t for n, t in dec_pairs)) if dec_pairs else None,
        "avg_accept": stats([r["avg_accept"] for r in results if r["avg_accept"] is not None]),
        "finish_reasons": {k: sum(1 for r in results if r["finish_reason"] == k)
                           for k in sorted(set(r["finish_reason"] for r in results))},
        "results": results,
    }
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
