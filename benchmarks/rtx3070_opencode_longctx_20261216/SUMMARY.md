# RTX 3070 8 GB Windows — Real OpenCode Long-Context Agent Workload (`2026-12-16`)

This receipt captures the **actual workload** served through `tools/serve.py` for an
OpenCode desktop agent session: multi-turn, streaming, tool-enabled requests with a
growing conversation and prefix-cache reuse. It is the reference workload for
optimization going forward; isolated short-prompt (4K/9K) prefill numbers are not a
substitute for it.

## Environment

- GPU: `NVIDIA GeForce RTX 3070` (8 GB, `sm_86`)
- CPU/RAM: Ryzen 7 7800X3D, 31.2 GiB host RAM, Windows
- Model track: `iq3_xxs` + `profiles/expert_profile_q4ep.bin` (`INT4` KV, `--max-seq 262144`)
- Server: `python tools/serve.py --models-dir ~/.qwen4_fast/models --track iq3_xxs --host 127.0.0.1 --port 8080 --max-seq 262144 --kv int4 --mode hybrid --expert-profile profiles/expert_profile_q4ep.bin --thinking-budget 2048`
  - auto-enabled `--allow-sampling` and `--prefix-cache-slots 4`
  - server build includes the 2026-12-16 prefetch-loop fix in `csrc/engine_iq.cu` and QSA
    invalid-lane/dequant fixes in `csrc/kernels_iq_w4.cuh`

Raw receipts in this directory:

- `server.err.log` — full server stderr for the session (31 completed `[gen]` entries)
- `server.log`, `server.json`, `telemetry.json` — server state snapshot
- `requests.json` — parsed per-request records from the log
- `summary.json` — aggregate JSON computed from `requests.json`
- `single_shot_4k_pf.log`, `single_shot_decode128.log`, `single_shot_decode512.log` —
  isolated same-build/same-desktop reference runs

## Workload summary (real OpenCode traffic)

Startup/title turn excluded (`48` prompt tokens); remaining **30 agent workload requests**:

| Metric | Measured |
|---|---:|
| Workload requests | `30` |
| Finish reasons | `28` `tool_calls`, `2` `stop` |
| Prompt tokens | min `7,438` / median `55,426` / mean `56,827` / max `112,042` |
| Prefix-cache reused tokens | `1,566,720` total (**91.90%** of prompt tokens) |
| Fresh prefilled tokens | `138,089` total (mean `4,603.0` / request) |
| Fresh prefill throughput | min `1,119` / median `1,205.5` / weighted **`1,364.0 tok/s`** / max `3,381` |
| Decode throughput | min `93.9` / median `125.1` / weighted **`126.6 tok/s`** / max `176.7` |
| `avg_accept` | min `2.26` / median `3.14` / mean `3.23` / max `4.56` |
| Completion tokens | `10,639` total; per request median `158.5`, max `3,816` |

Long-context turns after warm-up (prompt roughly `18K–112K`) report **~1.12–1.42K tok/s**
fresh prefill (`prefill=` in `server.err.log`), while the first `7.4K`-token request reached
`3,381 tok/s`. Decode sits mostly **~94–177 tok/s** with `avg_accept ~2.3–4.6x`.

## Isolated single-shot reference (same final build, same desktop load)

| Benchmark | Measured |
|---|---:|
| Fresh 4K prompt (`4,064` tokens), hybrid prefill | `4,618.1 tok/s` (`ttft=0.880 s`, reserve 384) |
| Short-context decode 128 tokens | `157.2 tok/s` (`avg_accept=3.848`, reserve 768) |
| Short-context decode 512 tokens | `171.4 tok/s` (`avg_accept=4.008`, reserve 768) |

Earlier clean-desktop isolated runs reached ~`5.8–5.9K tok/s` 4K prefill and ~`226.7 tok/s`
decode, but these are **not** representative of long-context OpenCode traffic with desktop
GPU contention and hybrid expert cache sharing. Use the real-workload table above as the
optimization baseline.

## Repeatable harness

`tools/bench_opencode_workload.py` (new) runs a deterministic multi-turn, tool-schema,
streaming workload against a running `tools/serve.py` and records per-turn prompt, fresh
prefill, prefix reuse, prefill/decode tok/s, `avg_accept`, and wall/TTFT times:

```bash
python tools/bench_opencode_workload.py \
  --base-url http://127.0.0.1:8080/v1 \
  --target-prompts 7500,16000,32000,64000,96000 \
  --out benchmarks/rtx3070_opencode_longctx_20261216/synthetic_run.json
```

## Optimization result (2026-12-16): VRAM KV prefill staging

**Profiling first:** on the 26K cached-prefix + 2K suffix shape (`25977 -> 28025`, fresh
`3449`), `QWEN4_PROF_PREFILL=1` showed `qsa_attn = 1241.5 ms` of `2082.2 ms` total —
host-spilled INT4 KV reads over PCIe, not MoE/dense GEMMs.

**Change:** for long-context prefill only, copy the host-spilled INT4 KV slice
`[kv_vram_cap, chunk_end)` for each QSA layer into a reusable VRAM stage (geometric
growth 32K/64K/128K tokens = 18/36/72 MiB), then run the existing attn kernel against
VRAM. Host layout and decode paths are untouched; `QWEN4_KV_STAGE=0` disables staging
for A/B tests. Audit fixes also landed: QSA perm softmax sequential `psum` order,
`QWEN4_HC_UP_MODE=1` Q8_0 gtype guard, and `cublasLt` workspace-fit fallback.

| Repeatable 2-turn test (`tools/bench_longctx_turns.py`, cached prefix + 2048 suffix) | Before (`QWEN4_KV_STAGE=0`) | After (staged) |
|---|---:|---:|
| Prefix `26,000` (checkpoint `24,576`, fresh `3,472`) | `1,600.4 tok/s` (`ttft=2.17s`) | **`3,475.7 tok/s`** (`ttft=0.999s`) |
| Prefix `55,000` (checkpoint `53,248`, fresh `3,800`) | `1,350.1 tok/s` (`ttft=2.815s`) | **`3,393.7 tok/s`** (`ttft=1.120s`) |
| Suffix first-8 token IDs | `427 303 7189 25 198 285 2702 1373` | identical |
| 26K suffix profile `total` / `qsa_attn` | `2082.2 ms` / `1241.5 ms` | `961.9 ms` / `199.3 ms` |
| 55K suffix profile `total` / `qsa_attn` | — | `1097.9 ms` / `242.1 ms` |

Server harness (`tools/bench_opencode_workload.py`, 5 turns `6.8K -> 96.3K` prompt,
desktop loaded): phase-1 fresh prefill **`3,427.4 tok/s` weighted** (`3,267–3,865 tok/s`
per turn, all >3K), decode `110.8 tok/s` weighted. Logs/TSV:
`profile_2turn_nostage.*`, `profile_2turn_staged_final.*`,
`stage_synthetic_opencode_harness.*`, `experiments.tsv`.

**Parity after fixes + staging (0-diff `nospec == dflash2 == hybrid`):**
- standard `std_short` 128 tokens: PASS (`parity_std128.log`)
- edge lengths `65, 67, 100, 156, 333, 16501` × 16 tokens (covers non-multiple-of-16
  packed QSA and host-spilled staging): PASS (`edge_nospec.log`, `edge_dflash2.log`,
  `edge_hybrid.log`; `tools/parity_edge_fast.py`)
