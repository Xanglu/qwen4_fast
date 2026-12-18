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
`QWEN4_CPU_THREADS=8`, `QWEN4_MAIN_CPU=15`, `QWEN4_MAIN_PRIO=2`, `QWEN4_KV_POOL_SETS=2048` (KV page cache active; see Wave 11),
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

## Further RTX 3070 optimization: IQ1_S/IQ1_M stiles + resident prefill scratch (2026-12-16 evening)

After the first IQ2_S-abliterated comparison (`ours_26k_55k_hybrid*.log`, suffix fresh ~3.99K/3.87K tok/s,
profile total 826/944 ms), three further optimizations were applied to `csrc/engine_iq.cu` and the MoE
stile path:

1. **Extend the GPU-classifier `pf_pred` prefill path to non-stile GU layers** (IQ1_S/IQ1_M), so those
   six layers no longer use the host-synchronized non-pred path. `prep_sync` dropped from 112.4 ms to 0,
   suffix fresh rose to 4.87K/4.83K tok/s (`pred_ext_26k.log`, `pred_ext_26k55k.log`, exp011).
2. **Keep the large prefill scratch slab resident across requests** (default on when `kv_pool_sets <= 0`;
   env `QWEN4_KEEP_PF_SCRATCH=0` restores the old free/realloc behavior), plus skip `maybe_adapt_vram_cache`
   victim selection when `max_swaps == 0`. Without this, each request freed and re-allocated ~0.6 GiB of
   prefill scratch (20+ ms of WDDM allocation/page-fault overhead on top of 1.5 ms alloc + 2.9 ms free).
3. **Native `s8tc_stile` support for IQ1_S and IQ1_M MoE experts** (zero-byte-overhead 16x256 super-tiles:
   `s8tc_stile_iq1_s` = 800 B = 16 x `block_iq1_s`, `s8tc_stile_iq1_m` = 896 B = 16 x `block_iq1_m`), with
   host repackers, INT8 Tensor Core MMA branches in `stile_kbx_mma_1x8/2x8/4x8_smem`, dispatch/attrs, and a
   scalar CPU stile fallback. Per-layer profiling showed those six IQ1 layers were taking 6.9-8.3 ms per
   layer in `moe_g0` vs 3.8-4.8 ms for the stile layers; after the stile support all 40 layers run the fast
   INT8-TC stile kernels. (`moe_g0` 169.8 ms in the suffix profile, down from 189.7 ms; fill profile total
   4900.4 ms, down from 5077.3 ms.)

Final measured result on the same 2-turn cached-prefix shape (26000/55000 prefix -> 28048/57048 prompts,
fresh suffix 3472/3800 tokens, default engine flags `--mode hybrid --kv int4 --pf-chunk 4096
--vram-reserve-mb 768`, no profile in benchmark runs):

| Metric | Before (exp008/011) | After (exp013) |
|---|---:|---:|
| Fill 26K TTFT / prefill | 6.314 s / 4,118 tok/s | **4.880 s / 5,327.6 tok/s** |
| Fill 55K TTFT / prefill | 7.619 s / 4,022 tok/s (profile) | **5.850 s / 5,200.8 tok/s** |
| Suffix 26K TTFT / fresh prefill | 0.884 s / 3,927 tok/s | **0.681 s / 5,100.4 tok/s** |
| Suffix 55K TTFT / fresh prefill | 1.002 s / 3,791 tok/s | **0.747 s / 5,089.8 tok/s** |
| Suffix decode (max-new 8 / max-new 128 @26K) | 221.8 / 215.2 tok/s (d128) | **154.8 / 238.5 tok/s (n8); 255.0 tok/s (n128, suffix 5143.3 tok/s)** |
| Suffix profile total (26K, `--profile-prefill`) | 826.1 ms -> 684.1 ms | **655.6 ms** |
| `moe_g0` / `prep_sync` (suffix profile) | 176.7 / 112.4 ms -> 191.6 / 0 ms | **169.8 / 0 ms** |

Validation after the change:
- **Gate A edge parity:** `tools/parity_edge_fast.py` lengths `65,67,100,128,156,333,16501` x 16 tokens:
  `nospec == dflash2 == hybrid` **0-diff PASS** on all 7 (`parity_after_iq1stile.log`).
- **Long-output/large-context 1:1 parity re-run:** same raw prompts (28,048 / 57,048 / 102,048 tokens),
  greedy `--max-new 1024`, our hybrid int4 KV vs saved PolyStrata `parity_long_poly.json`:
  **3,072/3,072 output tokens identical** (`first_diff=None` at all three; `parity_long_after_iq1stile.log`,
  `tools/compare_long_parity.py` -> `ALL_1TO1: True`; also identical to our previous `parity_long_ours.log`).
- Benchmark suffix/fill output IDs unchanged (`427 303 7189 25 198 285 2702 1373` and
  `271 727 1817 36040 74830 11 3136 20759`), and max-new-128 first-16 suffix IDs unchanged.
- Receipts in repo: `final_profile_26k.log`, `final_pair_26k55k.log`, `final_n128_26k.log`,
  `parity_after_iq1stile.log`, `parity_long_after_iq1stile.log`; profile breakdown in
  `benchmarks/rtx3070_opencode_longctx_20261216/experiments.tsv` (exp011-exp013).

Note: the PolyStrata comparison tables above were measured on the same abliterated model/token IDs before
this optimization; PolyStrata itself was not changed, and the 3,072-token 1:1 parity output re-check above
confirms our outputs still match PolyStrata's saved greedy token streams. Our engine is now 5.10K/5.09K
tok/s on the fresh suffix (>5000 tok/s target) and 5.33K/5.20K tok/s on fill, while keeping 255 tok/s
long-output decode and exact token parity.

## Wave 2: async prefill VRAM-cache adapt DMA + optional exact-end prefix checkpoints (2026-12-16 night)

Further optimization after exp013 (suffix 5.10K/5.09K tok/s, profile 655.6 ms):

1. **Async prefill adapt swaps (`QWEN4_PREFILL_ADAPT_ASYNC=1`, default on):** `maybe_adapt_vram_cache`
   now issues the per-layer-bucket host->VRAM expert swap copies back-to-back on `stream_adapt` with
   per-bucket completion flags (routers already wait on those flags), instead of a synchronous 384-expert
   copy on the compute stream at the end of every prefill. This removed the ~13 ms `sync` stall from
   prefill TTFT while keeping the same 384 promoted hot experts before decode. Added `adapt_async_busy`
   tracking and `cudaStreamSynchronize(stream_adapt)` at the start of the next prefill / `reset_state` /
   next adapt call for safety.
2. **Optional exact-end prefix checkpoint (`QWEN4_PREFIX_CKPT_END=1`, enabled in
   `start_server_iq2s_abl.ps1`):** saves a hybrid prefix-cache slot at the exact prompt end (arbitrary
   64/4 alignment allowed via `allow_unaligned`), so the next multi-turn request restores the full previous
   prompt instead of only the previous `pf_chunk` boundary. In the 2-turn shape this reuses 26,000/55,000
   tokens and prefills only 2,048 fresh tokens. Default remains off for the benchmark/parity shape so the
   existing 1:1 long-output parity and >5K fresh prefill metric stay unchanged.

Final measurements with default flags (no profile, async adapt on):

| Metric | exp013 (before) | exp014 (async adapt) | exp015 (+end checkpoint, server) |
|---|---:|---:|---:|
| Fill 26K TTFT / prefill | 4.880 s / 5,327.6 tok/s | **4.870 s / 5,339.0 tok/s** | 4.878 s / 5,329.7 tok/s |
| Fill 55K TTFT / prefill | 5.850 s / 5,200.8 tok/s | **5.834 s / 5,215.2 tok/s** | 5.727 s / 5,063.6 tok/s |
| Suffix 26K TTFT / fresh prefill | 0.681 s / 5,100.4 tok/s | **0.661 s / 5,251.0 tok/s** | **0.479 s** / 4,275.0 tok/s (2,048 fresh) |
| Suffix 55K TTFT / fresh prefill | 0.747 s / 5,089.8 tok/s | **0.735 s / 5,172.1 tok/s** | **0.485 s** / 4,220.0 tok/s (2,048 fresh) |
| Suffix decode (max-new 128 @26K) | 255.0 tok/s | **240.8 tok/s** (suffix 5,212.5 tok/s) | **255.5 tok/s** (TTFT 0.476 s, suffix 4,302.2 tok/s) |

Validation:
- Gate A edge parity (`nospec == dflash2 == hybrid`, lengths 65,67,100,128,156,333,16501 x16):
  **0-diff PASS** on the async-adapt build (`parity_after_async.log`, `parity_logs_after_async/`).
- Benchmark output IDs unchanged: suffix `427 303 7189 25 198 285 2702 1373`, fill
  `271 727 1817 36040 74830 11 3136 20759`; max-new-128 first-16 suffix IDs unchanged.
- Non-4-aligned end-checkpoint test: prefix length 26,003 reuses 26,003 tokens (arbitrary pos), suffix TTFT 0.479 s vs 0.667 s default, identical first-16 suffix IDs (`unalign_1.log` vs `unalign_0.log`).
- Long-output/large-context 1:1 parity re-verified on the final async-adapt build: 3,072/3,072 tokens identical to PolyStrata saved streams (`parity_long_after_async.log`, `ALL_1TO1: True`).
- Note: exact-end checkpoint makes the fresh chunk 2,048 tokens instead of 3,472, so fixed per-request
  PCIe cold-expert prefetch/adapt cost is amortized over fewer tokens (fresh tok/s 4.22-4.28K) while
  wall TTFT drops from 0.66-0.74 s to **0.48 s**; the default engine flags keep 5.17-5.25K fresh tok/s.
- Receipts: `final2_pair.log`, `final2_n128_26k.log`, `final2_endckpt_pair.log`,
  `final2_endckpt_n128.log`, `parity_after_async.log` (in this directory),
  `benchmarks/rtx3070_opencode_longctx_20261216/experiments.tsv` (exp014-exp015).

## Wave 3: split-layout MoE stile staging + attention register/occupancy cleanup (2026-12-17)

Further optimization after exp015 (suffix fresh 5.25K/5.17K tok/s, profile 655.6 ms):

1. **Split aligned Q8 prefill layout for MoE X and intermediate:** prefill-only `x_qs`/`x_ds`
   (2 KiB-aligned contiguous `int8_t` rows + separate `half2` scales) alias the legacy
   `d_q8_2048`/`d_moe_inter_q8` slabs with zero extra memory. Stile4 GU/down and legacy
   non-stile `pf_wl` GU/down kernels stage 16/32-byte vectors with `uint4` instead of
   per-element `block_q8_1` gathers; HC-up fused/persist kernels can emit the split layout
   directly (`mixed_qs`/`mixed_ds`), fixing the split-output epilogue guard.
2. **Shared dynamic grid table (`SGRID` in `stile_kbx_mma_4x8_smem`) + early return:**
   the tile->expert/start/count lookup for `blockIdx.y` is loaded once into shared memory
   instead of being re-derived per cta, and blocks with `blockIdx.y >= n_tiles` exit early.
3. **Attention prefill_mixed `mlreg` `__launch_bounds__(128, 8)`:** `m/l` state kept in
   registers per thread (removed shared `s_m/s_l`), while keeping the original 16-step
   sequential `psum` shuffle order (the butterfly reorder was verified to break exact
   long-context prompt fill IDs and was not kept).
4. **GDN WY prep balanced triangular MMA assignment:** 4 warps each own 2 column tiles and
   loop over all 4 row tiles (max 20 MMAs/warp vs 8-32 before) with the same per-output
   accumulation order (bit-exact).

Final measurements with default flags (no profile, async adapt on):

| Metric | exp014/015 (before) | exp016 (after) |
|---|---:|---:|
| Fill 26K TTFT / prefill | 4.870 s / 5,339.0 tok/s | **4.762 s / 5,459.5 tok/s** |
| Fill 55K TTFT / prefill | 5.834 s / 5,215.2 tok/s | **5.710 s / 5,327.8 tok/s** |
| Suffix 26K TTFT / fresh prefill | 0.661 s / 5,251.0 tok/s | **0.648 s / 5,361.9 tok/s** |
| Suffix 55K TTFT / fresh prefill | 0.735 s / 5,172.1 tok/s | **0.724 s / 5,245.7 tok/s** |
| Suffix n8 decode tok/s | 150.0 / 227.0 | **149.2 / 223.7** |
| 26K suffix profile total | 655.6 ms | **642.3 ms** (with profile env) |
| `moe_g0` / `qsa_attn` (suffix profile) | 169.8 / 103.9 ms | **158.7 / 100.0 ms** |

Validation:
- Gate A edge parity (`nospec == dflash2 == hybrid`, lengths 65,67,100,128,156,333,16501 x16 on
  `iq2s_abl`): **0-diff PASS** (`parity_after_split.log`, `parity_logs_after_split/`).
- Long-output/large-context 1:1 parity: 3,072/3,072 tokens identical to PolyStrata
  (`parity_long_after_split.log`, `tools/compare_long_parity.py` -> `ALL_1TO1: True`).
- Suffix/fill output IDs unchanged: suffix `427 303 7189 25 198 285 2702 1373`, fill
  `271 727 1817 36040 74830 11 3136 20759`.
- Receipts: `fix2_pair.log`, `fix2.log` (in this directory),
  `benchmarks/rtx3070_opencode_longctx_20261216/experiments.tsv` (exp016).


## Wave 4: non-volatile MMA schedule, redux.sync epilogues, pre-biased INT8 KV + V fast path (2026-12-17)

Exact-math optimizations after exp016 (suffix fresh 5.36K/5.25K tok/s, profile 642.3 ms):

1. **Non-volatile MMA inline asm** (`mma_m16n8k32_s8`, `mma_m16n8k16_s8`, `mma_m16n8k16_f16`,
   `mma_m16n8k16_bf16`): lets ptxas schedule independent loads/dequant across MMA issue
   slots (hash-verified bit-identical in standalone MoE and attention benches).
2. **Warp `redux.sync` reductions** in every BF16/INT8 MoE/HC quant epilogue:
   `__reduce_max_sync` on non-negative float bits (== fmaxf for finite values) and
   `__reduce_add_sync` for exact integer `sum_q`/`sq` reductions (bit-identical outputs).
3. **Pre-biased INT8 KV cache** (`byte = q + 128`) written by the QKV store and compact
   boundary conversions, consumed by all INT8 attention paths (perm/mixed prefill,
   PACKED_I8 f16tc, split-KV decode, compact). Drops the XOR from every 4-byte dequant.
   Also fixed `__half2_raw{...}` construction in `qsa_i8x4_to_half2(_scaled)` that was
   generating two extra SHF+PRMT per half2 (replaced by direct reinterpret).
4. **Interleave-first V staging** in `k_qsa_gqa8_prefill_mixed_perm`: dequant/sign bytes are
   interleaved across the token pair before the magic-half conversion and scaled with a
   packed `half2(vsc0, vsc1)`; falls back to the original path for mixed/invalid pairs.
   Bit-identical outputs (hash-verified standalone + full engine parity).

Measurements (default flags, no profile, async adapt on):

| Metric | exp016 (before) | exp017 (after) |
|---|---:|---:|
| Fill 26K TTFT / prefill | 4.762 s / 5,459.5 tok/s | **4.694 s / 5,538.5 tok/s** |
| Fill 55K TTFT / prefill | 5.710 s / 5,327.8 tok/s | **5.595 s / 5,437.6 tok/s** |
| Suffix 26K TTFT / fresh prefill | 0.648 s / 5,361.9 tok/s | **0.641 s / 5,417.0 tok/s** |
| Suffix 55K TTFT / fresh prefill | 0.724 s / 5,245.7 tok/s | **0.709 s / 5,357.9 tok/s** |
| Suffix n8 decode tok/s | 149.2 / 223.7 | **149.5 / 226.7** |
| 26K suffix profile total | 642.3 ms | **638.3 ms** (with profile env) |
| `moe_g0` / `qsa_attn` / `hc_in` | 158.7 / 100.0 / 17.2 ms | **155.5 / 97.4 / 15.8 ms** |

Validation:
- Gate A edge parity (`nospec == dflash2 == hybrid`, lengths 65,67,100,128,156,333,16501 x16 on
  `iq2s_abl`): **0-diff PASS** (`parity_after_opt4.log`, `parity_logs_after_opt4/`).
- Long-output/large-context 1:1 parity: 3,072/3,072 tokens identical to PolyStrata
  (`parity_long_after_opt4.log`, `tools/compare_long_parity.py` -> `ALL_1TO1: True`).
- Suffix/fill output IDs unchanged.
- Receipts: `fix3_pair.log`, `fix3.log` (in this directory),
  `benchmarks/rtx3070_opencode_longctx_20261216/experiments.tsv` (exp017).


## Wave 5: QSA indexer/topk + GDN WY prep + attention V-store swizzle (2026-12-17)

Further bit-exact optimizations after exp017 (suffix fresh 5.42K/5.36K tok/s, profile 638.3 ms):

1. **Indexer score grid sizing**: `n_sp = clamp(256 / n_q8, 8, 128)` clamped by
   `need = ceil(n_groups/32)` instead of the old 64/128 cap. Fewer blocks reload the
   Q fragments (`a_reg`) and each block loops over more group slices; every score is
   still computed by the same single-warp dot/scale/shuffle, so outputs are identical.
2. **Warp-shuffle bitonic topk sort**: the 9-stage/45-barrier shared-memory bitonic sort
   of `s_topk[512]` is replaced by a register sort using `__shfl_xor_sync` for all
   `j < 32` stages and ping-pong shared buffers for the 10 `j >= 32` stages (10 barriers
   instead of 45). Output group IDs are bit-identical.
3. **GDN WY prep full-128-column T-application**: X is stored as `[token][128 dims]`
   (using the previously unused second half of `s_x[64][128]`), each warp reuses the
   T-fragment across 4 column tiles, and the two `dh` passes are merged (half the
   barriers and 4x fewer shared T loads). Bit-identical output hash.
4. **Attention `sVp` swizzle**: 16B chunk index `chunk ^ ((chunk >> 3) & 7)` makes V
   stores and PV loads bank-conflict-free (removed the 2-way/8-lane store conflicts).
   Bit-identical output.
5. **Reverted build-time cuBLAS algorithm-pick experiments** (`N=8192 K=2048 -> pick 5`,
   etc.): those changed FP16 accumulation order and broke the exact fill prompt IDs
   (`271 727 1817 36040 ...` lost `36040`) even though the suffix IDs happened to match.
   Kept the original picks.

Final measurements with default flags (no profile, async adapt on):

| Metric | exp017 (before) | exp018 (after) |
|---|---:|---:|
| Fill 26K TTFT / prefill | 4.694 s / 5,538.5 tok/s | **4.660 s / 5,579.3 tok/s** |
| Fill 55K TTFT / prefill | 5.595 s / 5,437.6 tok/s | **5.566 s / 5,466.1 tok/s** |
| Suffix 26K TTFT / fresh prefill | 0.641 s / 5,417.0 tok/s | **0.631 s / 5,503.3 tok/s** |
| Suffix 55K TTFT / fresh prefill | 0.709 s / 5,357.9 tok/s | **0.705 s / 5,388.2 tok/s** |
| Suffix n8 decode tok/s | 149.5 / 226.7 | **149.9 / 225.7** |
| 26K suffix profile total | 638.3 ms | **625.1 ms** (with profile env) |
| `qsa_idx_topk` (score+topk) | 20.9 ms | **13.7 ms** |

Validation:
- Gate A edge parity (`nospec == dflash2 == hybrid`, 7 lengths x16 on `iq2s_abl`): **0-diff PASS**
  (`parity_after_opt5.log`, `parity_logs_after_opt5/`).
- Long-output/large-context 1:1 parity: 3,072/3,072 tokens identical to PolyStrata
  (`parity_long_after_opt5.log`, `ALL_1TO1: True`).
- Fill/suffix IDs unchanged.
- Receipts: `fix5_pair.log`, `fix5.log`, `parity_after_opt5.log`,
  `parity_long_after_opt5.log`, plus `benchmarks/rtx3070_opencode_longctx_20261216/experiments.tsv`
  (exp017 row committed here as well, exp018).


## Wave 6: shared-memory layout / bank-conflict fixes (2026-12-17)

Bit-exact shared-memory layout optimizations after exp018 (suffix fresh 5.50K/5.39K tok/s):

1. **GDN WY `state_and_out` kernel** (standalone 0.967 -> 0.785 ms/layer, -18.8%):
   - `s_K` is stored in natural `[token 64][dim 132]` layout with a single vectorized
     `uint2` global load + `uint2` shared store per lane (replacing a 4x scalar
     `STS.U16` transpose with 4-way bank conflicts); the state-update B fragments pack
     the two tokens from `s_K[t][kr]` / `s_K[t+1][kr]`.
   - `s_S` stride 136 halves (row coefficient 4 banks -> all 32 lanes conflict-free for
     both the Q/K S-layout writes and the U/Q MMA B-fragment loads).
   - `s_Ut` stride 72 halves (row coefficient 4 banks -> conflict-free M_qk x U_tilde
     B-fragment reads).
2. **MoE stile4 GU/DN epilogue scratch**: XOR-swizzled column
   `r ^ (((t >> 1) & 3) << 3)` makes the `c -> shared` transpose stores conflict-free
   while keeping the coalesced epilogue reads conflict-free (standalone hash identical;
   IQ3_S GU 2.585 -> 2.411, IQ2_XXS 2.493 -> 2.366, IQ2_S 3.06 -> 2.984 ms).
3. **HC-up fused/persist**: `s_acc` padded from `[4][8][32]` to `[4][8][36]` to remove
   4-way write conflicts (standalone 0.419 -> 0.405 ms/call, hash identical).

Final measurements (default flags, no profile):

| Metric | exp018 (before) | exp019 (after) |
|---|---:|---:|
| Fill 26K TTFT / prefill | 4.660 s / 5,579.3 tok/s | **4.606 s / 5,644.9 tok/s** |
| Fill 55K TTFT / prefill | 5.566 s / 5,466.1 tok/s | **5.499 s / 5,532.2 tok/s** |
| Suffix 26K TTFT / fresh prefill | 0.631 s / 5,503.3 tok/s | **0.623 s / 5,569.8 tok/s** |
| Suffix 55K TTFT / fresh prefill | 0.705 s / 5,388.2 tok/s | **0.698 s / 5,444.7 tok/s** |
| Suffix n8 decode tok/s | 149.9 / 225.7 | **148.6 / 224.6** |
| `gdn_wy_state` (26K suffix profile) | 27.3 ms | **22.8 ms** |

Validation:
- Gate A edge parity (`nospec == dflash2 == hybrid`, 7 lengths x16 on `iq2s_abl`): **0-diff PASS**
  (`parity_after_opt6.log`, `parity_logs_after_opt6/`).
- Long-output/large-context 1:1 parity: 3,072/3,072 tokens identical to PolyStrata
  (`parity_long_after_opt6.log`, `ALL_1TO1: True`).
- Fill/suffix IDs unchanged.
- Receipts: `fix7_pair.log`, `fix7.log` (in this directory),
  `benchmarks/rtx3070_opencode_longctx_20261216/experiments.tsv` (exp019).


## Wave 7: attention load hoisting + packed V layout + MoE IQ2 sign decode (2026-12-17)

1. **QSA prefill attention** (`k_qsa_gqa8_prefill_mixed_perm`, standalone 9.10 -> 7.93 ms/layer, -12.9%):
   - Fast warp-uniform path (`__all_sync`) loads all four V rows (p and p+4) and all four K
     blocks/rows before dequantizing, exposing memory-level parallelism; bit-exact fallback
     handles partial/mixed chunks. Hoisted loads without changing arithmetic order.
   - New `uint4 sVp4[4][130]` layout packs the two token pairs (p, p+4) for each dim pair
     into one 16-byte entry with a conflict-free `pair ^ ((pair>>3)&7)` swizzle; PV reads drop
     from 16 LDS.32 to 8 LDS.64 per iteration (writer remains 4x STS.128, conflict-free).
   - `sS_part` stride 10 (from Wave 6 working-tree change).
2. **MoE sign decode** (IQ2_XXS / IQ2_XS / IQ3_XXS stile4):
   - Replaced `unpack_ksigns` + `__vcmpne4` sign-mask expansion (~14 inst/sign) with a direct
     parity-adjusted nibble fed to `iq_sign4_apply_fused`; exhaustively verified byte-identical
     over all 256x2 (v, wh) pairs and random grid words.
   - Standalone bit-identical hashes: GU/DN IQ2_XXS 2.411/1.368 -> 2.311/1.293 ms;
     IQ2_XS 3.119/1.653 -> 2.989/1.571; IQ3_XXS 2.446/1.337 -> 2.324/1.264.

Final measurements (default flags, no profile):

| Metric | exp019 (before) | exp020 (after) |
|---|---:|---:|
| Fill 26K TTFT / prefill | 4.606 s / 5,644.9 tok/s | **4.539 s / 5,728.0 tok/s** |
| Fill 55K TTFT / prefill | 5.499 s / 5,532.2 tok/s | **5.352 s / 5,684.3 tok/s** |
| Suffix 26K TTFT / fresh prefill | 0.623 s / 5,569.8 tok/s | **0.607 s / 5,721.1 tok/s** |
| Suffix 55K TTFT / fresh prefill | 0.698 s / 5,444.7 tok/s | **0.674 s / 5,638.4 tok/s** |
| `qsa_attn` (26K suffix profile) | 101.0 ms | **84.5 ms** |
| `moe_g0` (26K suffix profile) | 154.9 ms | **150.6 ms** |
| Profile total | 626.6 ms | **609.1 ms** |

Validation:
- Gate A edge parity (`nospec == dflash2 == hybrid`, 7 lengths x16 on `iq2s_abl`): **0-diff PASS**
  (`parity_after_opt7.log`, `parity_logs_after_opt7/`).
- Long-output 1:1 parity: 3,072/3,072 tokens identical to PolyStrata
  (`parity_long_after_opt7.log`, `ALL_1TO1: True`).
- Fill/suffix IDs unchanged.
- Receipts: `fix10_pair.log`, `fix10.log`; `experiments.tsv` (exp020).


## Wave 8: softmax shared scratch + 32-bit KV indexing + MoE sXq pair layout (2026-12-17)

1. **Attention softmax**: the 16-step sequential `psum` (needed for bit-exact `s_l`) now runs only
   on the 2 `kk==0` lanes per warp via 4x `LDS.128` from a 512 B `sPf[8][16]` scratch, replacing
   16 warp-wide `SHFL.IDX` + 16 `FADD`. To keep occupancy at 8 blocks/SM, `sS_part` moved from
   `[4][16][10]` (2560 B) to a conflict-free XOR-swizzled `sSpr[4][16][8]` (2048 B), freeing
   exactly the 512 B for `sPf` with identical total shared memory (11,360 B/block).
2. **Attention K/V addressing**: 32-bit `kv` indices + hoisted row/scale base pointers and
   `half2` K-scale pair loads; standalone 7.93 -> 7.32 ms/layer, hash `9758c08b23a3ce83` unchanged.
3. **MoE stile4 activation staging**: `sXq[64][72]` stores each 32-byte K block as
   `{i0,i4,i1,i5}/{i2,i6,i3,i7}` so each MMA lane's `b0,b1` is one `LDS.64` (`uint2`) instead of
   two `LDS.32`; bank-conflict-free at stride 72. Bit-identical GU hashes across all quant types;
   standalone GU/DN -2..5% (IQ2_XXS 2.221/1.246, IQ3_S 2.290/1.255, IQ2_S 2.921/1.548 ms).

Final measurements (default flags, no profile):

| Metric | exp020 (before) | exp021 (after) |
|---|---:|---:|
| Fill 26K TTFT / prefill | 4.539 s / 5,728.0 tok/s | **4.500 s / 5,777.3 tok/s** |
| Fill 55K TTFT / prefill | 5.352 s / 5,684.3 tok/s | **5.265 s / 5,778.9 tok/s** |
| Suffix 26K TTFT / fresh prefill | 0.607 s / 5,721.1 tok/s | **0.602 s / 5,771.3 tok/s** |
| Suffix 55K TTFT / fresh prefill | 0.674 s / 5,638.4 tok/s | **0.663 s / 5,727.7 tok/s** |
| `qsa_attn` (26K suffix profile) | 89.4 ms | **81.1 ms** |
| `moe_g0` (26K suffix profile) | 150.6 ms | **147.5 ms** |

Validation:
- Gate A edge parity (`nospec == dflash2 == hybrid`, 7 lengths x16 on `iq2s_abl`): **0-diff PASS**
  (`parity_after_opt8.log`, `parity_logs_after_opt8/`).
- Long-output 1:1 parity: 3,072/3,072 tokens identical to PolyStrata
  (`parity_long_after_opt8.log`, `ALL_1TO1: True`).
- Fill/suffix IDs unchanged.
- Receipts: `fix13_pair.log`, `fix13.log`; `experiments.tsv` (exp021).


## Wave 9: stage2 fast path + topk partial-max fusion + GDN pair-permuted layout (2026-12-17)

1. **QSA stage2** (`k_qsa_splitkv_stage2_gate_q8`): prefill always uses `n_splits=1` with
   `out_q8=nullptr`, so a fast path skips the shared split-weight setup, two barriers and
   loops; exact same `val = (O/l)*sigmoid(gate)` and bf16->half rounding. 4.3 -> 2.9 ms.
2. **Indexer score/topk**: `k_qsa_idx_score_s8tc_batched` now tracks per-token max over valid
   groups per warp and writes `lmax_part[q*4+wid]`; `k_qsa_topk_512grp_iq` reduces those
   partials (float max is associative) instead of re-reading all scores for pass 1.
   15.2 -> 13.8 ms.
3. **GDN WY prep/state pair-permuted layout**: `W_chunk`, `U_tilde`, `Q_scaled`, `M_qk` store
   each 16-bf16 chunk in transformed pair order `dst = ((src_pair & 3) << 1) | (src_pair >> 2)`,
   matching the MMA fragment's (k0..k7, k8..k15) pairs. State kernel U/C/M fragment loads
   become single `uint2` (8 B) loads; prep writer/reader maps pairs with `wy_perm_dcol`.
   Standalone state 0.787 -> 0.623 ms/layer (hash `4ff912a048a21783` identical); engine
   `gdn_wy_state` 22.7 -> 17.9 ms.

Final measurements (default flags, no profile):

| Metric | exp021 (before) | exp022 (after) |
|---|---:|---:|
| Fill 26K TTFT / prefill | 4.500 s / 5,777.3 tok/s | **4.485 s / 5,796.6 tok/s** |
| Fill 55K TTFT / prefill | 5.265 s / 5,778.9 tok/s | **5.262 s / 5,782.0 tok/s** |
| Suffix 26K TTFT / fresh prefill | 0.602 s / 5,771.3 tok/s | **0.601 s / 5,776.1 tok/s** |
| Suffix 55K TTFT / fresh prefill | 0.663 s / 5,727.7 tok/s | **0.664 s / 5,721.0 tok/s** |
| Profile total (26K suffix) | 599.6 ms | **587.6 ms** |

Validation:
- Gate A edge parity (`nospec == dflash2 == hybrid`, 7 lengths x16 on `iq2s_abl`): **0-diff PASS**
  (`parity_after_opt9.log`, `parity_logs_after_opt9/`).
- Long-output 1:1 parity: 3,072/3,072 tokens identical to PolyStrata
  (`parity_long_after_opt9.log`, `ALL_1TO1: True`).
- Fill/suffix IDs unchanged.
- Receipts: `fix16_pair.log`, `fix16.log`; `experiments.tsv` (exp022).


## Wave 10: GDN state shared s_S/s_Ut pair layout + decode sign decode (2026-12-17)

- Within `k_pf_gdn_wy_state_and_out_iq`, `s_S` (stride 144 bf16) and `s_Ut` (stride 80 bf16)
  now store 16-element chunks in the same pair-permuted order as the global WY tensors so
  the U/C/S MMA fragment loads become conflict-free `uint2` (LDS.64) loads.
  Standalone state 0.618 -> 0.588 ms/layer (hash `4ff912a048a21783` identical); engine
  `gdn_wy_state` 17.9 -> 16.7 ms.
- Applied the same parity-adjusted nibble sign decode to the decode stile 1x8 helper.

| Metric | exp022 (before) | exp023 (after) |
|---|---:|---:|
| Fill 26K TTFT / prefill | 4.485 s / 5,796.6 tok/s | **4.471 s / 5,815.5 tok/s** |
| Fill 55K TTFT / prefill | 5.262 s / 5,782.0 tok/s | **5.242 s / 5,803.7 tok/s** |
| Suffix 26K TTFT / fresh prefill | 0.601 s / 5,776.1 tok/s | **0.596 s / 5,828.2 tok/s** |
| Suffix 55K TTFT / fresh prefill | 0.664 s / 5,721.0 tok/s | **0.658 s / 5,776.3 tok/s** |
| Profile total (26K suffix) | 587.6 ms | **585.9 ms** |

Validation: Gate A edge parity 0-diff PASS; long 1:1 parity 3072/3072 ALL_1TO1 True
(`parity_after_opt10.log`, `parity_long_after_opt10.log`, `parity_logs_after_opt10/`).
Receipts: `fix17_pair.log`, `fix17.log`; `experiments.tsv` (exp023).


## Wave 11: Decode CPU AVX-512 IQ1 + KV page cache enable + VRAM policy/staging (2026-12-17)

Uncommitted batch completing the PP pass plus the decode pass:

- **Prefill/PP**: indexer score float2 epilogue + topk v9 (`s_bins[16384]`, `s_whist[8][256]`, warp-prefix two-pass) + pair score layout + RoPE float2 table + GDN prep paired staging + vectorized save_halo + parallel PLE conv; MoE IQ2_XS/IQ2_S integer weighted-sum scale trick; `CUDA_MODULE_LOADING=EAGER`; GPU prefix-cache mirror (latest slot 73 MiB VRAM, D2D restore/save, lazy host flush); HC-up fused FP16 copy; GDN/indexer/MoE layout micro-optimizations.
- **Decode**: AVX-512 exact CPU stile kernels for IQ1_S/IQ1_M (verified bit-exact vs scalar over random tiles/tokens); removed forced GPU staging of IQ1 layers; skip trailing adapt promotion after final generation step; enable KV page cache (4096 4-token pages/layer, 90 MiB) and keep it allocated across prefill; free prefill scratch during decode when KV pool is active (restores VRAM headroom under loaded Windows desktop/WDDM); coalesce non-phase scratch buffers into one slab; decode cold-expert staging kernel unrolled x4; CPU MoE pool phase-2 starts per-expert once its 16 gate/up blocks complete (no global phase barrier) and caches converted Q8 rows per expert; doorbell sequence wrap guard.

Latest direct measurements (`fix66.log`, desktop GPU loaded ~0.8 GiB VRAM so PP is contention-limited; `fix61.log` clean-desktop PP):

| Metric | fix61 (clean desktop PP, pre-VRAM-fix decode) | fix66 (latest binary, loaded desktop) |
|---|---:|---:|
| Fill 26K TTFT / prefill | 4.384 s / 5,931.2 tok/s | 4.835 s / 5,378.0 tok/s |
| Fill 55K TTFT / prefill | 5.105 s / 5,960.1 tok/s | 5.670 s / 5,365.3 tok/s |
| Suffix 26K TTFT / fresh prefill | 0.581 s / 5,974.0 tok/s | 0.676 s / 5,139.5 tok/s |
| Suffix 55K TTFT / fresh prefill | 0.638 s / 5,960.2 tok/s | 0.734 s / 5,173.6 tok/s |
| Decode max-new8 @26K fill/suffix | 216.8 / 241.0 tok/s | **206.1 / 254.0 tok/s** |
| Decode max-new8 @55K fill/suffix | 255.5 / 298.6 tok/s | **264.0 / 270.5 tok/s** |
| Long-parity n=1024 decode | — | **371.3 / 376.5 / 365.4 tok/s** |

Validation:
- Gate A edge parity (`parity_edge_fix66.log`, 6 lengths x16 on `iq2s_abl`, pool on): **0-diff PASS**.
- Long-output 1:1 parity: 3,072/3,072 tokens identical to PolyStrata (`parity_long_fix66.log`, `ALL_1TO1: True`).
- Exact IDs unchanged (fill `271 727 1817 36040 74830 11 3136 20759`, suffix `427 303 7189 25 198 285 2702 1373`).
- Receipts: `fix60.log`, `fix61.log`, `fix66.log`, `parity_edge_fix66.log`, `parity_long_fix66.log`, `parity_long_fix66_compare.log`; `experiments.tsv` (exp025).


## Wave 12: KV prefetch dedupe + CPU stile prefetch + Windows QoS/wait backoff (2026-12-17)

- `k_qsa_kv_cache_prefetch_iq`: one block per selected group rank k (512 blocks) looping over
  B verify tokens instead of dim3(512,B)=4096 blocks/layer; documented tag/in-flight protocol
  and loop-end barrier. 36 regs, STACK:0.
- `stile_rows16_avx512`: `_mm_prefetch` first two tiles and next-2 tiles in all 7 IQ branches.
- Windows CPU pool workers: `THREAD_PRIORITY_HIGHEST` + `ThreadPowerThrottling` execution-speed
  opt-out; `k_hybrid_wait_cpu_iq`: `__nanosleep(64)` backoff after 32 probes.

Latest clean saved run (`fix67.log`, desktop GPU loaded ~0.85 GiB VRAM, free decode VRAM 0.84-0.86 GiB):

| Metric | fix66 (previous) | fix67 (this commit) |
|---|---:|---:|
| Fill 26K PP | 5378.0 tok/s | 5400.4 tok/s (contention-limited) |
| Fill 55K PP | 5365.3 tok/s | 5391.8 tok/s |
| Suffix 26K PP | 5139.5 tok/s | 5175.1 tok/s |
| Suffix 55K PP | 5173.6 tok/s | 5175.2 tok/s |
| Decode max-new8 fill/suffix @26K | 206.1 / 254.0 tok/s | **206.6 / 260.1 tok/s** |
| Decode max-new8 fill/suffix @55K | 264.0 / 270.5 tok/s | **262.9 / 305.3 tok/s** |
| Long parity n=1024 decode | 371.3 / 376.5 / 365.4 tok/s | **378.6 / 381.3 / 373.0 tok/s** |

Validation: edge parity 0-diff PASS (`parity_edge_fix67.log`), long parity 3072/3072
`ALL_1TO1: True` (`parity_long_fix67.log`), exact fill/suffix IDs unchanged, `cuobjdump`
STACK:0 on modified kernels. Receipts: `fix67.log`, `parity_edge_fix67.log`,
`parity_long_fix67.log`, `parity_long_fix67_compare.log`; `experiments.tsv` exp026.


## Wave 13: Two-chunk decode cold-expert staging pipeline (2026-12-17)

- Router writes two GPU-staging chunk counts in `d_doorbell_exp_seq[2]`/`[3]` using
  `QWEN4_STAGE_SPLIT` (default 8, clamped 0..PF_STAGE_CAP=32).
- `k_stage_uva_cold_iq` templated on chunk count pointer + `s_begin`; `stream_copy` records
  `ev_stage_half` after chunk 0 and `ev_stage_join` after chunk 1.
- Main stream waits `ev_stage_half`, launches staged GU/DN for chunk 0 (pointer offset 0), waits
  `ev_stage_join`, launches chunk 1 (`d_gpu_cold_ids + S`, count ptr +3); static topology is
  CUDA-graph safe. A/B at 26K suffix: verify_sync 27.60/27.75 ms (split32) vs 27.14/27.20 ms
  (split8) ~1.5-2% step gain.
- Validation: edge parity 0-diff (`parity_edge_fix68.log`), long parity 3072/3072 `ALL_1TO1: True`
  (`parity_long_fix68.log`), exact IDs unchanged. `fix68.log` decode n8 215.9/252.1 @26K and
  269.3/298.3 @55K (desktop loaded; PP contention-limited 5382/5138/5370/5155). Receipts:
  `fix68.log`, `parity_edge_fix68.log`, `parity_long_fix68.log`; `experiments.tsv` exp027.


## Wave 14: Hit-rate-aware adaptive VRAM swap throttling (2026-12-18)

- In `maybe_adapt_vram_cache`, after the per-step decode hit tally, if
  `vram_hits / tot_lookups >= 0.75`, cap `max_swaps` at 32 (env `QWEN4_ADAPT_HIT_THROTTLE=0`
  disables). Cache warmup (hit < 75%, e.g. fill prompt 47-74%) keeps 192/64 swap rates; stable
  suffix decode (hit 77-86%) stops wasting PCIe bandwidth on 192-expert churn.
- n=128 @26K A/B: baseline fill/suffix 292.9/351.6 tok/s vs throttle 297.3/379.3 and
  296.1/374.6 tok/s.
- `fix72` (max-new8 pair): PP 5566.7 / 5310.3 / 5544.0 / 5325.7; decode **218.3 / 263.0 @26K**,
  **277.8 / 311.1 @55K**; long parity n=1024 **407.7 / 407.4 / 398.8 tok/s** (desktop loaded).
- Validation: edge parity 0-diff (`parity_edge_fix72.log`), long parity 3072/3072 `ALL_1TO1: True`
  (`parity_long_fix72.log`), exact IDs unchanged. Receipts: `fix72.log`, `parity_edge_fix72.log`,
  `parity_long_fix72.log`; `experiments.tsv` exp028.


## Wave 15: Native Windows RTX 3070 GDDR6 prefill 6.5k + decode 300 (2026-12-18)

- Fused GDN conv1d+SiLU into `k_pf_gdn_wy_prep_iq` + `k_pf_gdn_conv_commit_state_iq`; HC-up L2
  streaming; QSA prefill hi4 VRAM mirror + 4-head/CTA QKV/store + fused q_gate/attn_o finalize;
  progressive per-layer prefill expert adaptation (cap 48, `k_prog_stage_copy_ops` grid x=32);
  balanced chunk + end-checkpoint defaults on.
- Final default pair (`wave15_pair.log`): fill 26K **6,513.3 tok/s** (3.992 s), fill 55K
  **6,275.9 tok/s** (4.621 s); decode n8 **311.2 / 323.2 tok/s** @26K fill/suffix and
  **308.0 / 330.4 tok/s** @55K. Confirm (`wave15_pair_confirm.log`): fill 6,479.6/6,243.3,
  decode 309.2/323.0/302.5/327.7.
- Validation: Gate A edge parity 0-diff PASS (`wave15_parity_edge.log`), modes nospec == dflash2
  == hybrid 0-diff (`wave15_nospec.log`, `wave15_dflash2.log`, `wave15_hybrid.log`), long parity
  3,072/3,072 `ALL_1TO1: True` (`wave15_parity_long.log`, `wave15_parity_long_compare.log`) with
  long n1024 decode 444.2/444.0/434.4 tok/s. New/modified kernels STACK:0
  (`wave15_cuobjdump_key.txt`). Receipts and tuning logs in `benchmarks/polystrata_compare_20261216/`;
  `experiments.tsv` exp029.
