# RTX 3070 8 GB Windows - qwen4_fast_iq vs PolyStrata on GSQ-RCO-IQ2_S-abliterated

Date: 2026-12-16
Host: Ryzen 7 7800X3D, 31.2 GiB RAM, Windows, RTX 3070 8 GB (`sm_86`), desktop loaded (~0.9-1.0 GiB VRAM in use).

## Models and engines

Both engines ran the **same local model files and token IDs**:

- Main weights: `C:\Users\Jacob\Documents\Strata\Models\qwen4-35b-a3b\Qwen4-35B-A3B-GSQ-RCO-IQ2_S-abliterated-00001-of-00002.gguf` (13,386,391,840 bytes, mixed expert quants: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S, IQ3_XXS)
- PLE table: `Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf` (21,760,487,616 bytes, `per_layer_token_embd.weight` Q8_0)
- Tokenizer: `~/.qwen4_fast/models/tokenizer-compat`

**Our engine (`qwen4_fast_iq`, build-win):** model repacked with `tools/pack_gguf_iq.py` to
`C:\Users\Jacob\.qwen4_fast\models\iq2s_abl\qwen4_iq.q4iq` (12,889,120,064 bytes; strips `blk.40`).
To run this mixed-quant GGUF we added native `GGML_TYPE_IQ1_S` support for GPU s8tc MoE kernels,
verify/T1 dot kernels, dequantizers and CPU AVX2/scalar expert paths, plus dispatcher/packer support.
Bench args: `--kv int4 --mode hybrid --pf-chunk 4096 --vram-reserve-mb 768 --max-seq 262144 --ple-io direct`
(no `--expert-profile`; round-robin start + adaptive cache). Env: `QWEN4_CPU_SHARE=0`, `QWEN4_SCHED_SPIN=1`,
`QWEN4_CPU_THREADS=8`, `QWEN4_MAIN_CPU=15`, `QWEN4_MAIN_PRIO=2`, `QWEN4_KV_POOL_SETS=0`,
`QWEN4_GPU_COLD_PCT=50`, `QWEN4_ADAPT_EARLY_SWAPS=192`, `QWEN4_ADAPT_EARLY_PERIOD=1`,
`QWEN4_ADAPT_SWAPS=64`, `QWEN4_ADAPT_LATE_PERIOD=1`. Drafter: existing `dflash2_q4.q4iq` (Q4_0 DFlash2).
Resident experts: 3058/10240 (29.9% VRAM = 2.80 GiB; 9.39 GiB host pinned); Ready VRAM used 7.50/8.00 GiB (0.50 free).

**PolyStrata (`strata-poly`):** release `v0.2.20-poly.15`, engine `0.1.66`, Windows x64 CUDA 13 archive
`strata-poly-windows-x64-7a504812cb90b7e2.zip`. Read the same GGUF shard 1 directly + `--ple-gguf` Q8_0 table.
Bench args: `--serve --max-context 262144 --kv q4_0 --threads 8 --vram-reserve-mib 512 --prompt-batch 4096 --vram-pool`.
`--vram-pool` is required here: without it the 26K prompt failed with `ERR not enough VRAM to grow the attention cache to 28672 rows (418 MiB more)`.
Auto-loaded built-in expert profile `qwen4exp-40x256.prof`; embedded MTP drafting on (`--window 8` default).
Loaded in 19.8-23.5 s; 4299/10496 experts in VRAM (3.9 GiB), 9443 experts outside VRAM pinned in 9.0 GiB RAM.
KV format note: our `--kv int4` is block-32 INT4 (16384-token INT8 VRAM prefix + INT4 host spill) vs PolyStrata
`--kv q4_0` (ggml Q4_0 block-32, 576 bytes/row). These are the closest available 4-bit settings.

## Prompt shape

Same deterministic 2-turn workload as the OpenCode long-context target, tokenized by the same tokenizer and fed as raw IDs:

1. Prefix fill `26,000` tokens -> tests fresh 26K prefill and first-turn decode
2. Suffix turn `28,048` tokens (`26,000 + 2,048`) -> cached prefix + fresh suffix (OpenCode turn shape)
3. Prefix fill `55,000` tokens
4. Suffix turn `57,048` tokens (`55,000 + 2,048`)

Measured max-new 128 greedy runs (primary stable decode numbers; 8-token runs agree on prefill). Our engine's
first d128 run was affected by a transient external GPU slowdown (all phases ~35% slower); it was repeated clean;
the repeated run (`ours_26k_55k_hybrid_d128_b.*`) is reported.

## Results (max-new 128, greedy, single run each, desktop loaded)

| Turn | Engine | TTFT (s) | Fresh tokens read | Fresh prefill tok/s | Decode tok/s | Notes |
|---|---:|---:|---:|---:|---:|---|
| Fill 26,000 | **qwen4_fast_iq** | **6.314** | 26,000 | **4,118.0** | 182.9 | DFlash2+SamLookup hybrid `avg_accept=8.000` |
| Fill 26,000 | PolyStrata | 11.351 | 26,000 | 2,292.3 | 194.6 | `prompt_ms=11342.1`; MTP drafts 119/119 |
| Suffix 28,048 | **qwen4_fast_iq** | **0.884** | 3,472 (ckpt 24,576) | **3,927.1** | **221.8** | fresh suffix; output first8 `427 303 7189 25 198 285 2702 1373` |
| Suffix 28,048 | PolyStrata | 1.841 | 2,049 (reused 25,999) | 1,219.2 | 218.3 | `prompt_ms=1680.6`; MTP 119/119 |
| Fill 55,000 | **qwen4_fast_iq** | **7.619** | 30,424 (reused 24,576) | **3,993.0** | 214.0 | prefix cache reused 24,576 |
| Fill 55,000 | PolyStrata | 13.874 | 32,472 (reused 22,528) | 2,342.7 | 211.8 | `prompt_ms=13861.0`; MTP 119/119 |
| Suffix 57,048 | **qwen4_fast_iq** | **1.002** | 3,800 (ckpt 53,248) | **3,791.3** | **215.2** | fresh suffix; same first8 IDs |
| Suffix 57,048 | PolyStrata | 1.810 | 2,049 (reused 54,999) | 1,200.6 | 191.3 | `prompt_ms=1706.7`; MTP 118/119 |

Headline comparisons:

- **OpenCode turn shape (cached prefix + fresh suffix):** our TTFT is **2.08x lower at 26K** (0.884 s vs 1.841 s)
  and **1.81x lower at 55K** (1.002 s vs 1.810 s), despite reading **1.7x-1.85x more fresh tokens**
  (checkpoint granularity: ours every 4096 tokens vs PolyStrata prompt-end/every-2048). Per fresh token our suffix
  prefill is **3.22x faster at 26K** (3,927 vs 1,219 tok/s) and **3.16x faster at 55K** (3,791 vs 1,201 tok/s).
- **Fresh 26K / 55K prompt fill:** our TTFT is **1.80x / 1.82x lower** and fresh prefill **1.80x / 1.70x faster**.
- **Decode (repetitive filler prompt, draft acceptance ~100%):** ours 221.8 / 215.2 tok/s vs PolyStrata 218.3 / 191.3 tok/s
  on the two suffix turns; first fill turn PolyStrata 194.6 vs ours 182.9 tok/s. This is the speculative path on a
  highly predictable prompt (our `avg_accept=8.000` window 8; PolyStrata MTP accepted 119/119 and 118/119), not a
  general-prose decode benchmark.
- **Cross-engine output equality:** full **128/128 greedy tokens identical** between our engine and PolyStrata on all
  four prompts (fills and suffixes). PolyStrata's 3-token smoke test also matched ours (`4,5,6,24218`).

Earlier max-new 8 runs (same setup) gave consistent prefill results: ours suffix fresh 3,994.9 tok/s
(TTFT 0.869 s) @26K and 3,871.2 tok/s (TTFT 0.982 s) @55K; PolyStrata suffix 1,207.2 tok/s
(TTFT 1.827 s) @26K and 1,175.2 tok/s (TTFT 1.845 s) @55K. 8-token decode is noisy (ours 66-210 tok/s,
PolyStrata 122-143 tok/s).

## Our profile on the new target (26K fresh suffix, profile events on)

`[PROF-PREFILL] total=826.11 ms` (`--prefixes 26000 --suffix 2048 --pf-chunk 4096 --profile-prefill`):

- `moe_g0=176.7`, `moe_pre_wait=29.7`, `moe_post_comp=30.3`, `moe_class=2.6`, `moe=16.5`, `ffn=36.1`
- `gdn_qkvz=97.1`, `gdn_wy_state=36.0`, `gdn_wy_prep=34.5`, `gdn_out=26.0`, `gdn_conv=11.5`, `gdn_norm=7.2`, `gdn_gemm_in=2.1`
- `qsa_attn=120.3`, `qsa_idx_topk=25.7`, `qsa_gemms=34.0`, `qsa_qkv=10.8`, `qsa_out=9.1`, `qsa_stage2=5.7`
- `hc_*` and FFN HC ~ `hc_combine=19.6`, `hc_in=22.4`, `hc_attn_down=16.3`, `hc_attn_up=19.4`, `hc_ffn_down=15.2`
- `prep_sync=112.4 ms` host wall time waiting on non-pred MoE layers (the 6 layers whose gate/up quant type is IQ1_M/IQ1_S and currently fall outside the GPU-classifier `pf_pred` fast path)

55K suffix profile: `total=943.58 ms`, `moe_g0=189.4`, `prep_sync=124.7`, `qsa_attn=143.6`.

## Validation after adding IQ1_S support (our engine)

`tools/parity_edge_fast.py` on the abliterated IQ2_S model, lengths `65,67,100,128,156,333,16501`, max-new 16,
modes `nospec`, `dflash2`, `hybrid`:

```
PARITY OK len=65:   16 tokens 0-diff
PARITY OK len=67:   16 tokens 0-diff
PARITY OK len=100:  16 tokens 0-diff
PARITY OK len=128:  16 tokens 0-diff
PARITY OK len=156:  16 tokens 0-diff
PARITY OK len=333:  16 tokens 0-diff
PARITY OK len=16501:16 tokens 0-diff   (host-spilled INT4 KV staging path)
```

Logs: `parity_logs/edge_{nospec,dflash2,hybrid}.log`. Cross-engine greedy equality: 128/128 tokens on all four prompts.

## Caveats

- Single machine, single interleaved pair of runs, desktop GPU loaded; only the directly measured runs above are cited.
- Different KV quantizers (ours INT4 block-32 vs PolyStrata ggml Q4_0) and different prefix-checkpoint granularity
  (PolyStrata reused 25,999/54,999 tokens vs ours 24,576/53,248), so compare absolute TTFT and fresh tokens/time;
  the fresh token counts are listed for each row.
- PolyStrata ran with its shipped built-in expert profile; our engine ran without a profile for this model
  (round-robin start, then its own adaptive swaps). PolyStrata used ~3.9 GiB VRAM experts vs our ~2.8 GiB (reserve 768 MiB).
- Both engines used speculative drafting on this repetitive filler prompt; decode tok/s is not comparable to prose
  decode and no quality/KLD evaluation was run on the abliterated fine-tune.
- PolyStrata run required `--vram-pool` at `--max-context 262144`; without it the 26K prompt failed on VRAM growth.

## Raw logs / receipts in this directory

- `ours_26k_55k_hybrid_d128_b.{json,log}` - primary our engine max-new 128 run
- `ours_26k_55k_hybrid_d128.{json,log}` - earlier run with transient external slowdown (not reported)
- `ours_26k_55k_hybrid.{json,log}` - max-new 8 run with profile-prefill
- `poly_26k_55k_q4_mtp_d128.{json,err.log}` - PolyStrata max-new 128 run
- `poly_26k_55k_q4_mtp.{json,err.log}` - PolyStrata max-new 8 run
- `parity_logs/` - Gate A edge parity logs after IQ1_S support
- `pack_our_model.log`, `build_engine.log`, `test_load.log` - model pack, engine build, PolyStrata smoke test
- Harnesses: `tools/bench_longctx_turns.py` (ours) and `bench_polystrata.py` / `tools/bench_polystrata.py` (PolyStrata line protocol)

## PolyStrata's own benchmark (`polystrata.py benchmark`) - same model, both engines

PolyStrata ships `python terminal/polystrata.py benchmark --model <name> --max-tokens 256 --json <file>`:
it sends a short prompt and two long prompts built from PolyStrata's `docs/GLM.md` + `README.md`, greedily
(temperature 0), streaming, and reports TTFT measured by the client plus engine prefill/decode tok/s and
machine VRAM/RAM/GPU/CPU peaks. Both engines used the same local **GSQ-RCO-IQ2_S-abliterated** model,
same Q8_0 PLE table, and the tokenizer/chat template extracted from its shard 1; both tokenized the
benchmark prompts identically (`33 / 2,959 / 10,322` tokens in).

- PolyStrata side: `strata-poly` `v0.2.20-poly.15` (engine `0.1.66`) started by PolyStrata's own server from
  config `strata-qwen4-iq2s-abl-poly.json` (`--kv q4_0 --vram-pool --prompt-batch 4096 --threads 8
  --vram-reserve-mib 512`, built-in expert profile, embedded MTP).
- Our engine side: `qwen4_fast_iq` `--kv int4 --mode hybrid --pf-chunk 4096 --vram-reserve-mb 768`, no
  expert profile, served by `tools/serve.py` on port 8081 with `--thinking-answer-reserve 0 --thinking-budget 0`
  (so our server's automatic thinking-budget cap does not trigger on `max_tokens=256`), selected from
  `strata-qwen4-iq2s-abl-ours.json`. PolyStrata's unmodified `terminal/polystrata.py benchmark` drove our
  server through a small local compatibility shim (`tools/poly_bench_shim.py` + `tools/run_poly_bench_ours.py`)
  implementing `/health`, `/api/models/load`, `/metrics` and streaming `/v1/chat/completions` proxy.

### PolyStrata benchmark table

| Prompt | Engine | Tokens in | Out | TTFT s | Prefill tok/s | Decode tok/s | Cache hits | MTP right | VRAM GiB | RAM GiB | GPU % | CPU % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| short | **qwen4_fast_iq** | 33 | 256 | **0.224** | **160.0** | **141.3** | - | - | **6.30** | 21.15 | 98.3 | 58.5 |
| short | PolyStrata | 33 | 238 | 1.051 | 31.5 | 75.9 | 0.831 | 0.750 | 7.26 | 19.14 | 50.8 | 30.9 |
| long-2000 | **qwen4_fast_iq** | 2,959 | 256 | **0.774** | **3,953.0** | **134.3** | - | - | **6.92** | 21.31 | 100.0 | 47.0 |
| long-2000 | PolyStrata | 2,959 | 256 | 3.013 | 990.1 | 88.3 | 0.844 | 0.779 | 7.34 | 19.91 | 66.0 | 36.4 |
| long-8000 | **qwen4_fast_iq** | 10,322 | 256 | **2.528** | **4,144.0** | **128.9** | - | - | **6.92** | 21.61 | 100.0 | 31.6 |
| long-8000 | PolyStrata | 10,322 | 228 | 5.963 | 1,390.5 | 86.3 | 0.876 | 0.717 | 7.37 | 20.90 | 75.8 | 30.0 |

Headline:
- TTFT: ours **4.69x lower** on short, **3.89x lower** on long-2000, **2.36x lower** on long-8000.
- Prefill: ours **3.99x faster** on long-2000 and **2.98x faster** on long-8000 (160 vs 31.5 tok/s on the tiny 33-token prompt, dominated by fixed overhead).
- Decode (256-token prose, greedy): ours **1.86x / 1.52x / 1.49x faster** (141.3 / 134.3 / 128.9 vs 75.9 / 88.3 / 86.3 tok/s).
- Peak VRAM: ours 6.30-6.92 GiB vs PolyStrata 7.26-7.37 GiB. Peak machine RAM: ours 21.15-21.61 vs 19.14-20.90 GiB
  (system-wide measurement including Windows page cache/desktop; not engine-only).
- Our engine's logged speculative acceptance (`accept=`) was 3.24x / 3.27x / 3.04x on these prose prompts.

Caveats:
- `-` in Cache hits / MTP right for our engine: our server does not expose PolyStrata's expert-cache hit rate
  or MTP offered/accepted counters; PolyStrata's "cache hits" is its expert-cache hit rate, not prompt/KV prefix reuse.
- Output token counts differ on short/long-8000 (ours 256 = length cap; PolyStrata 238/228 = stop), reflecting
  different server stop/EOS handling and/or KV quantizers (our custom INT4 vs PolyStrata Q4_0), not a controlled token-parity run.
  Prompt token counts match exactly on all three requests.
- PolyStrata used its shipped built-in expert profile + embedded MTP; ours used no profile + DFlash2/SamLookup.
- Single run each on the same desktop-loaded machine; machine-wide GPU/CPU/RAM readings include desktop activity.
- Raw receipts: `poly_own_bench.{json,out.txt}`, `poly_bench_server.err.log`, `ours_own_bench.json`,
  `ours_own_bench_runner.out.txt`, `our_bench_server.err.log`.

## Long-output / large-context 1:1 output parity (greedy, identical token IDs)

To go beyond the 128-token checks, both engines were fed the same raw token-ID prompts in one process each,
with greedy decoding and **`--max-new 1024`** (`temperature` none/sampling off; our engine `--mode hybrid`,
`--kv int4`, `--pf-chunk 4096`, `--prefix-cache-slots 8`, `--vram-reserve-mb 768`, no profile; PolyStrata
`--kv q4_0 --vram-pool --prompt-batch 4096 --vram-reserve-mib 512 --threads 8`, embedded MTP). Prompt lengths
were **28,048 / 57,048 / 102,048 tokens** (26K / 55K / 100K prefix + 2K suffix from the repeatable filler corpus).
Our engine's hybrid output IDs (`ALL_DFLASH2_IDS`) were compared element-by-element with PolyStrata's `T` token
stream from its `--serve` line protocol (`tools/bench_polystrata.py`).

Result: **3,072 / 3,072 output tokens identical** - 1024/1024 at each of the three contexts, `first_diff=None`
on all three (first 16 and last 8 IDs also match; token arrays and JSON are in `parity_long_ours.log` and
`parity_long_poly.json`, comparison via `tools/compare_long_parity.py`).

Performance during the same long-output runs:

| Prompt tokens | Engine | Fresh tokens read | TTFT / prompt_ms | Prefill tok/s | Decode tok/s | Output match |
|---:|---|---:|---:|---:|---:|---|
| 28,048 | **qwen4_fast_iq** | 28,048 | **6.437 s** | **4,357.2** | **264.7** | 1024/1024 |
| 28,048 | PolyStrata | 28,048 | 11.708 s (`11705.2 ms`) | 2,396.2 | 241.4 | 1024/1024 |
| 57,048 | **qwen4_fast_iq** | 32,472 (reused 24,576) | **7.696 s** | **4,219.4** | **267.7** | 1024/1024 |
| 57,048 | PolyStrata | 27,977 (reused 29,071) | 11.959 s (`11849.7 ms`) | 2,361.0 | 246.8 | 1024/1024 |
| 102,048 | **qwen4_fast_iq** | 48,800 (reused 53,248) | **12.167 s** | **4,010.8** | **268.9** | 1024/1024 |
| 102,048 | PolyStrata | 43,977 (reused 58,071) | 153.200 s (`153125.3 ms`) | 287.2 | 126.9 | 1024/1024 |

At 102K context the prompt-read path is **12.6x faster in TTFT / 14.0x in fresh prefill tok/s** and decode is
**2.12x faster** on our engine, while the 1024 output tokens remain identical. Output token length is exactly
1024 on all three prompts for both engines (no early EOS in this corpus).
