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
