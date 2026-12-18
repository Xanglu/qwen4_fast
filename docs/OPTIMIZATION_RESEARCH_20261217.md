# `qwen4_fast_iq` Optimization Research Log (2026-12-17)

Living engineering note for the native Windows RTX 3070 8 GB engine. Goal: preserve exact
quality/parity while pushing prefill and decode speed. Keep this updated before/after each
optimization batch.

## 0. Ground rules and workflow

- **Hardware**: RTX 3070 8 GB (46 SMs, `sm_86`, 102400 B smem/SM, PCIe 4.0 ~25 GB/s),
  Ryzen 7 7800X3D (8 cores/16 threads, AVX-512 VNNI), 31.2 GiB RAM, Windows 11/WDDM, CUDA 13.2.
- **Model**: Qwen4-35B-A3B `GSQ-RCO-IQ2_S-abliterated` (`iq2s_abl/qwen4_iq.q4iq`):
  40 layers = 30 GDN linear-attention + 10 QSA sparse-attention (Top-2048 in 4-token groups,
  16 Q / 2 KV heads, head_dim 256), 256 experts top-8, MOE_INTER 512, mixed IQ1_S/IQ1_M/
  IQ2_XXS/IQ2_XS/IQ2_S/IQ3_S/IQ3_XXS expert quant types, DFlash2 Q4_0 drafter.
- **Non-negotiable gates**
  - Gate A: `nospec == dflash2 == hybrid` exact greedy token IDs, 0 diff.
  - Exact prompt/response IDs:
    - fill: `271 727 1817 36040 74830 11 3136 20759`
    - suffix: `427 303 7189 25 198 285 2702 1373`
  - Long parity vs PolyStrata `C:\Users\Jacob\.polystrata_bench\parity_long_poly.json`
    (3 prompts, 1024 tokens each = 3072/3072, `ALL_1TO1: True`).
  - Never silently trade accuracy/quality; no FP accumulation reordering; no cuBLAS algorithm
    changes or BF16->FP16 math changes (broke exact fill IDs earlier).
  - Native Windows only; never kill desktop apps; stop server before GPU benchmarks/tests.
  - No GPU use while user requests pause; server currently **stopped** for that reason.
  - **Research subagents are read-only** (no file edits, no builds, no GPU commands, no code
    written by them). All code changes are made by the main agent.
  - **Always use free research models**: `opencode/muse-ember-1.1-free` or
    `opencode/deepseek-v4.1-flash-free` (verified cost 0.0). Never use paid variants.
- **Key paths**
  - Engine: `csrc/engine_iq.cu`, `csrc/cpu_moe_iq.hpp`, `csrc/kernels_iq_sm86.cuh`,
    `csrc/kernels_iq_w4.cuh`, `csrc/kernels_moe_stile.cuh`, `csrc/kernels_moe_api.hpp`,
    `csrc/kernels_moe.cu`, `csrc/prefix_cache.cuh`, `csrc/model_format_iq.hpp`.
  - Bench: `tools/bench_longctx_turns.py` (defaults `QWEN4_KV_POOL_SETS=2048`).
  - Parity: `tools/parity_edge_fast.py` (defaults pool 2048), `tools/compare_long_parity.py`,
    IDs `build-win/parity_long_ids.txt`.
  - Server launcher: `C:\Users\Jacob\.qwen4_fast\start_server_iq2s_abl.ps1`
    (updated `QWEN4_KV_POOL_SETS='2048'`, backup `.bak_20261217_pool`).
  - Ledgers: `benchmarks/rtx3070_opencode_longctx_20261216/experiments.tsv`,
    `benchmarks/polystrata_compare_20261216/SUMMARY.md`.

## 1. Committed baseline and measurements

- HEAD: `5900ef1 perf(win): PP 5.93K-5.97K + decode AVX512 IQ1, KV page cache, VRAM/staging fixes (254-376 decode)`
- `33d8ee2`: previous committed baseline (decode 151.4/227.3 n8, PP ~5.84K).

| Run | Description | PP fill 26K | PP fill 55K | PP suffix 26K | PP suffix 55K | Decode n8 fill/suffix 26K | Decode n8 fill/suffix 55K |
|---|---|---:|---:|---:|---:|---:|---:|
| `fix61` | clean desktop, pre last VRAM/staging batch | 5931.2 | 5960.1 | 5974.0 | 5960.2 | 216.8 / 241.0 | 255.5 / 298.6 |
| `fix66` | latest committed binary, desktop ~0.8 GiB VRAM loaded | 5378.0 | 5365.3 | 5139.5 | 5173.6 | 206.1 / 254.0 | 264.0 / 270.5 |
| `parity_long_fix66` | n=1024, 3 prompts vs PolyStrata | 5496.6 | 5207.2 | 5454.6 | - | **371.3 / 376.5 / 365.4** (suffix/prompts) | - |

- Desktop GPU contention currently reduces PP measurements ~10% (loaded Chrome/Discord/OpenCode);
  always note desktop VRAM/free headroom when recording numbers, and cite only saved logs.
- Free VRAM during decode after VRAM fix: ~0.78 GiB. During suffix prefill with pf scratch
  reallocated: ~0.18-0.21 GiB (tight; watch WDDM paging under desktop growth).
- Validation at `5900ef1`: edge parity 0-diff (`parity_edge_fix66.log`), long parity ALL_1TO1
  True (`parity_long_fix66.log`), server `/health` + chat verified (182.3? short prompt `2+2 -> 4`).

### 1.1 What is in `5900ef1`

Prefill/PP batch + earlier decode work:
- Indexer score float2 epilogue; topk v9 (`s_bins[16384]`, `s_whist[8][256]`, warp-prefix
  two-pass); pair score layout; RoPE float2 table; GDN prep paired staging; vectorized
  save_halo; parallel PLE conv.
- MoE IQ2_XS/IQ2_S integer weighted-sum scale trick (one I2F+FMA per row/block).
- `CUDA_MODULE_LOADING=EAGER` set in `main()` when unset (removes 3.8 ms first-touch QSA/L3
  stalls, adds ~1.4 s startup).
- GPU prefix-cache mirror (latest slot 73 MiB VRAM; D2D restore/save, lazy host flush).
- HC-up fused FP16 copy (`k_hc_up_mix_q8_fused` optional `mixed_half`, exact BF16-rounded);
  env `QWEN4_HC_HALF=0` disables.
- Decode:
  - AVX-512 exact stile kernels for IQ1_S/IQ1_M in `cpu_moe_iq.hpp` (verified bit-exact vs
    scalar across 30 random tiles/tokens m=1..8); `cpu_slow_layer` forcing removed.
  - Skip trailing adapt promotion after final generation step (removes ~8 ms short-response tail).
  - KV page cache enabled: 2048 sets / 4096 slots per QSA layer = 90 MiB VRAM; prefetch
    `k_qsa_kv_cache_prefetch_iq`; tags cleared at each `release_prefill_scratch`/reset.
  - VRAM/scratch policy: KV pool kept across prefill (only freed if free VRAM < 760 MiB before
    allocating prefill scratch); prefill scratch freed at end of prefill when KV pool active ->
    decode free VRAM ~0.78 GiB; non-phase scratch buffers coalesced into one slab (`alloc_scratch_set`).
  - Decode cold-expert staging `k_stage_uva_cold_iq<UNROLL>` default 4 (`QWEN4_STAGE_UNROLL`
    supports 1/2/4/8); 40 regs STACK:0.
  - CPU MoE pool phase-2 starts per-expert after 16 phase-1 blocks complete
    (`exp_p1_done[ce]`), no global phase barrier; per-thread `loc_q8` cache across 32 units/expert;
    doorbell sequence wrap guard.

### 1.2 Uncommitted / pending GPU validation (do not forget)

Current working tree has these edits on top of `5900ef1` (compiled CPU-only; **not yet GPU-tested**):
1. `csrc/kernels_iq_w4.cuh` + `csrc/engine_iq.cu`: `k_qsa_kv_cache_prefetch_iq` restructured from
   `dim3(512, B)` (4096 blocks/layer) to `dim3(512, 1)` with per-block loop `b=0..B-1`; shared
   `s_claim` guarded by `__syncthreads()` at loop end. Compiled: 36 regs, STACK:0, 4 B shared.
2. `csrc/cpu_moe_iq.hpp`:
   - `h_prefetch_tile` + `_mm_prefetch` next tiles in all 7 IQ branches of `stile_rows16_avx512`.
   - Windows worker QoS: `SetThreadPriority(HIGHEST)` + power-throttling opt-out in
     `pin_current_thread_cpu` (guarded `THREAD_POWER_THROTTLING_CURRENT_VERSION`).
   - `k_hybrid_wait_cpu_iq`: `__nanosleep(64)` backoff after 32 busy probes.
   - Build 16:05:42 succeeded; `k_hybrid_wait_cpu_iq` 8 regs STACK:0; KV prefetch 36 regs STACK:0.
3. Server is stopped (stopped to obey "no GPU for now"); latest binary copied to root and
   `build-win/qwen4_fast_iq.exe`, but untested.

## 2. Rejected / do-not-repeat list

- cuBLAS algorithm-pick changes (changed FP accumulation / broke exact fill IDs).
- BF16->FP16 GEMM changes; any arithmetic reordering that changes rounding.
- QKV G8 token-grouping (standalone bit-exact across hashes, but caused hybrid/dflash2 engine
  divergence; kernel removed).
- MoE NG16 tile128 (4.14 vs 3.46 ms, occupancy 2/spills).
- `cp.async` raw/stride68/single/double/half-sub8 pipelines; prefetch L1/L2; raw layout;
  epilogue scale-shuffle/FULL-break; score 16-token v11 (0.862 vs 0.658 ms); shared-B 256-thread
  v13 (0.868); stage2 grouping; packed score stride; IQ1_M integer trick; PLE VRAM staging;
  MoE direct-global X; attention occupancy-9/no-rescale; hc_up hybrid/persist/loop/shared staging;
  `cpustate` stride changes; IQ2_XXS unroll4.
- `QWEN4_STAGE_BLOCKS` sweep: 5 blocks best (220.7 tok/s; 6 regresses); `__ldcs` on staging
  source regressed (211-212 vs 220 tok/s) -- keep plain loads on stage copy.
- SMT CPU threads: 16 threads catastrophic (57 tok/s; log_smt16 13.7 tok/s on old profile);
  use physical cores (8, or 7 test only).
- Thin Matrix Multiplication (`github.com/izulin/thinmatmul`): asymptotic constants too large
  for our shapes; memory-bound not bilinear-rank-bound.
- Lossy/approximate ideas: PSR router biasing, SPICE approximate misses, LuckySpec/AcceptMoE
  pruning, SliceMoE/APRO-MoE MSB-only, AdaptiveSpec margin rule -> break Gate A; opt-in lossy
  mode only with KLD/accuracy validation, never default.
- MonoMoE weight-major reordering risks FP parity; high effort; skip for now.
- Training-based drafters (EAGLE-3/Medusa/JetSpec/DForkTree trained heads) require training
  data/heads not available; monitor only.
- HiSparse/PulseInfer: mostly capacity/long-context; our prefetch must stay same-stream before
  attention (consumer reads page unlocked); cannot move to `stream_aux`.
- CPU offline unpacked-int8 repack (IsoMoE/T-MAC): doubles host RAM (~11+ GB) and duplicates
  blobs; defer unless CPU becomes bottleneck after cost-based split.

## 3. Research findings catalog (10 subagents + V4.1 Flash)

### 3.1 MoE cold-expert / CPU+GPU co-execution (Muse Ember memo 1 + follow-up)

Verified current mechanics: hybrid router picks ~50% of cold experts by count for GPU staging
(`k_router_topk8_group_hybrid_iq`, `cpu_moe_iq.hpp`), rest CPU doorbell; CPU picks token-count-
ascending experts; overflow past `PF_STAGE_CAP=32` spills to CPU; staging kernel on `stream_copy`
overlaps hot MoE; adapt swaps run async on `stream_adapt` over same PCIe.

Ranked ideas:
1. **Cost-based GPU/CPU split (HeteroMoE arXiv:2611.40668; Apex arXiv:2610.23006)**:
   balance PCIe staging bytes (~25 GB/s) vs CPU AVX-512 time using token histogram and blob sizes;
   fixed 50% ignores B, reuse counts, per-layer quant (IQ3 ~2x IQ1 bytes). Est. 0.5-2 ms/step;
   start with zero-code `QWEN4_GPU_COLD_PCT`, `QWEN4_CPU_HOT_EXPERTS` sweep; router-only change;
   both paths bit-exact.
2. **Chunked / two-half staging pipeline**: split GPU cold list into 2 chunks; chunk 1 PCIe
   transfer overlaps chunk 0 staged GU/DN compute; reuse single `d_pf_stage[0]` (slots disjoint);
   pointer-offset launch on `d_gpu_cold_ids+S`; router writes `d_expected_seq[2]=chunk0`,
   `[3]=chunk1`; add `ev_stage_half`; `QWEN4_STAGE_SPLIT` env default 8. Est. 0.5-1.5 ms/step;
   graph-safe; exact.
3. **Cross-step staged-expert retention** in idle `d_pf_stage[1..7]` buffers (direct-mapped,
   layer/expert/seq tags) — measure next-step cold-set overlap first; est. 2-4 ms if overlap high;
   highest correctness risk (stale tag -> wrong weights), so tag validation must be airtight.
4. **CPU pool**: phase barrier removal done; next: hoist loc cache done; consider wait/scatter on
   `stream_aux`, `__nanosleep` backoff (done pending test), adapt flag `__ldcg` loads, remove
   dead `p1_arrived` reset. SMT 16 threads rejected.
5. **Adapt swap contention**: test `QWEN4_ADAPT_SWAPS` 32, period 4 / plateau stop; watch hit %.
6. **SpecMD least-stale eviction (arXiv:2602.03921)**: MoE access is layer-sequential; victim key
   in `maybe_adapt_vram_cache` currently pure EMA; change to `(staleness / layer distance, EMA)`,
   protect upcoming `pf_pred_exp`. Est. 2-8% off staging; low effort host-only; reproduction
   arXiv:2608.07911 warns replay semantics overstate recency-only policies.
7. **SpecPrefetch / MoE-CORE (arXiv:2607.24787, 2610.01950)**: predict next-layer experts from
   current hidden state / history and prefetch during attention/GDN; must budget 25 GB/s; est.
   0-10% decode; measure step overlap/Jaccard first; placement-only parity-safe.
8. **Decode staging kernel**: unroll×4 done (default); small win `g==prev_g` skip; `__ldcs` on
   source rejected; CPU copy-engine per-layer impossible in graph (device-computed expert IDs).
9. **Adaptive horizon / EVICT / SpecFit**: see speculative section.

### 3.2 Attention, KV cache, speculative decoding (Muse Ember memo 2 + follow-up)

- QSA decode breakdown (T=8 verify, profile): attention ~6 ms/step; QSA GQA kernel
  `k_qsa_gqa8_f16tc_iq<3>` with `n_splits=16` B=8 tokens; indexer score+topk ~0.1 ms/layer after
  KV page cache; GDN layers ~0.11 ms/total 3.3 ms; prefetch kernel was 4096 blocks/layer
  (now rewritten 512×looping B, pending validation).
- **T=16 chained DFlash verify (largest lever)**: avg_accept=8/8 saturates T=8; chain two
  `graph_df_draft` bodies (anchor := `d_df_block[7]`), assemble 16 tokens `[a,d1..d7,e1..e7,e7]`,
  verify with existing `graph_t16_*`, direct commit path for `n_acc>8` (`commit_verify_state_body`
  supports 1..128; commit graphs only 1..8). Env `QWEN4_DF_T16=1`, promote `max_verify_T=16`
  for >=7 GiB, **force `use_tree=false`** (default tree_active would route to tree graphs and
  skip df16); gate on accept-8 streak; keep draft ctx_len/DF KV unchanged v1 (chunk 2 conditioned
  on ctx + own block only; acceptance on tokens 9..15 to be measured); if poor, inject chunk1
  draft K/V into `d_df_k/v_cache` ring. +~18-22 MiB VRAM; est. +15-35% tok/s; parity exact
  (draft only). Risks: tree_active default, first B=16 exercise on 8 GB tier, mega-graph bypass
  host waits, `n_acc=15` commit edge.
- **Parallel topk (decode B=8)**: current `k_qsa_topk_512grp_iq` = 1 block × 512 thr per token
  (8 blocks total) doing 3 serial scans over up to 65536 groups + bitonic sort. Proposed:
  `k_qsa_topk_lmax_part_iq<<<16,B>>>` + `k_qsa_topk_hist_part_iq<<<16,B>>>` using free
  `d_qsa_lmax` (256 KB; header 1 KB + 8×16×256×4=128 KB), then merge 16 passive partials in
  existing topk kernel and force rescan-collect path to preserve exact threshold tie-break;
  skip phases if `valid_g<=512` (short context). Est. 0.2-0.4 ms/step at 64K groups; low parity
  risk if set/order bit-identical.
- **KV page cache/prefetch**: pending rewrite (512 blocks looping B) audited safe; skip tag
  atomic if `g==prev_g` optional; `stream_aux` overlap invalid (consumer unlocked same-stream);
  next idea: dedupe union list across tokens/more blocks if copy cost still high.
- **KV sizing envs**: `QWEN4_KV_VRAM_TOKENS` (16384 default = 170 MiB INT8 prefix; 32768 costs
  190 experts / ~170 MiB, improved 26K decode before pool but hurt 55K); `QWEN4_KV_POOL_SETS`
  (2048 sets/4096 slots = 90 MiB default; 1024/4096 tests pending; 4096 costs +90 MiB);
  `QWEN4_KV_PREFIX_I8=0` (INT4 prefix same bytes, different dequant path; verify Gate A).
- **GDN recurrence occupancy**: `__launch_bounds__(256,2)` at `k_gdn_recurrence_iq`; test
  `(256,3)`/`128` thr variants (pure scheduling, keep STACK:0), est. 0.2-0.5 ms/step.
- **QSA attention**: double-buffer raw K/V tile with `cp.async` (`BitDecoding` HPCA'26
  arXiv:2503.18773 evaluated Ampere) — raw INT4 tiles only 2×2KB vs +17KB dequantized; test
  occupancy; est. 0.1-0.3 ms/step. Paired-token shared-KV attention (FlashMLA “crossover”
  adapted): merge two tokens' sorted Top-512 lists, load/dequant each tile once, keep separate
  per-token m/l/acc; per-token order preserved -> exact if careful; est. 0.5-0.9 ms/step if
  Top-512 overlap >65% (measure overlap first); smem +4.2 KB/regs risk. Token-batched shared-KV
  for all 8 tokens would reorder online softmax -> rejected for Gate A.
- **`QWEN4_ATTN_SPLITS` default 16**: changing splits regroups FP math -> forbidden unless split
  is a function of position bucket and parity re-proven.
- **Scorer grid cap**: when `pos_ptr==nullptr`, launch `min(256, ceil(ngroups/32))` blocks;
  existing extra blocks early-return, identical scores (no gain under device pos/graph).
- **GDN conv fusion**: deferred (cross-block transpose; ceiling ~0.1 ms/step). Chunkwise-WY
  GDN for B=8 reorders FP -> rejected.
- **Lookup/tree**: multi-candidate prompt-lookup grafting (top-2/3 matches into Lattice-DDTree)
  est. +10-30% on lookup-hit code-edit steps; adaptive verification horizon AMTP
  (arXiv:2610.28619) + DLoop (arXiv:2610.07659) est. 5-15%; EVICT/SpecFit subtree cost selection
  (arXiv:2605.00342, 2610.15417) and HybridSpec router-boundary length (arXiv:2611.04055) for
  later; Zero-Entropy Speculation (arXiv:2612.25280) exact 1.15x over DFlash-2 (fix random bits,
  condition draft tree, prune via certificates) — at temp=0 degenerates to greedy; est. +8-14%
  decode, medium effort, needs reading paper first. Twig (2608.01651) / SpecLA (2607.16673)
  tree GDN recurrence verification for T=16-32 trees; DForkTree PMI re-anchoring (2611.12356)
  draft-only but needs PMI stats/trained data -> low priority.

### 3.3 Low-level sm_86 kernel / GEMM / GEMV (Muse Ember memo 3 + follow-up)

Verified baseline:
- Dense decode B=8: `matmul_iq` BT=1 -> `k_s8tc_packed_16r_sk4` (128 thr, 40 regs, 2 KB smem,
  STACK:0), `sk8` (256 thr, 40 regs) for N<=512/K>=4096, `64r` (48 regs) for K=256; MMA is
  `mma.sync.aligned.m16n8k32.s8`; weight loads direct-register LDG via `unpack_s8tc_tile`; no
  `ldmatrix`/`cp.async`/software pipelining; blk loop plain runtime.
- Stile GU: `__launch_bounds__(256,3)`, 80 regs, 12.3 KB smem, `#pragma unroll 1` kbx loop.
  Stile DOWN: `__launch_bounds__(128)`, 40-50 regs, 8.3 KB static smem, no carveout set on decode
  (prefill pf_stile4 has carveout=100).
- Grids (46 SM): hot GU/DN = 368 (mult 8), staged GU = 138 (mult 3), staged DN = 460 (mult 10),
  env sweepable. ~28 launches/layer -> ~1100 graph nodes/step.
- No `cp.async`/`evict_first`/`_mm_prefetch` before our pending CPU prefetch patch.

Ranked:
1. **Dense s8tc GEMV tiered**: Tier 0 `#pragma unroll 2` on sk4/sk8 + `prefetch.global.L2` at
   loop top (cannot reassociate FP); Tier 1 split `unpack_s8tc_tile` into `load_raw` (q+scales)
   and `expand` (LUT/nibbles), preload next raw tile during MMA, use `__ldcs` only on q loads
   (each tile read once); regs 40→44-46; occupancy 100%→92% (128 thr) / 83% (256 thr); add
   launch bounds only if STACK:0; est. 0.3-0.9 ms/step (~3-10% GEMV).
2. **Stile MoE cold pointer hints**: pass nullable `in_vram` mask to decode stile launchers;
   apply `__ldcs` only to q loads of UVA-cold experts (VRAM hot stays normal); add next-work and
   next-tile L2 prefetch; est. 3-10% on cold-heavy decode; zero regs for prefetch. Test DN
   carveout=100 / GU bounds(256,2) only if STACK:0.
3. **llama.cpp PR #31533 few-row MMQ cp.async rings** (Nov 2026): per-warp cp.async double
   buffering, no syncthreads in K-loop, fragment-layout activations, fixed-order warp reduction;
   1.42x at 8 cols on 3090 Ti; supports IQ3_S deterministic -> parity-safe reference. Our weights
   single-use; incremental 5-15% verify decode; high/medium effort, register pressure.
4. **CPU AVX-512 stile**: pending `_mm_prefetch` patch; reject offline unpacked repack for now;
   Zen4 gathers (81 uops) are bottleneck; register permute LUT stretch goal; Windows worker QoS
   pending.
5. **Windows/CUDA platform**: `cudaMemcpyBatchAsync` for prefill cold staging + make doorbell D2H
   async on stream_copy (CUDA 13.2); 2 MiB large pages for mapped host allocation (medium risk,
   fallback; ~0 decode gain expected); graph node patching via
   `cudaGraphExecKernelNodeSetParams` + stream priorities (startup/<1% runtime); `cudaMemcpyAsync`
   batch restrictions.
6. **Graph-node micro-fusion**: fuse `k_hybrid_wait_cpu_iq` spin into scatter prologue; tiny
   tail commits; ~0.1-0.3 ms/step ceiling.
7. **All exact/layout changes validate via cuobjdump STACK:0 + Gate A + temp>0 rejection
   equivalence.**

### 3.4 Prefill / memory / host systems (Muse Ember memo 4)

- Prefill profile (2048-token suffix, fix54): total 577.6 ms; moe_g0=138.6, qsa_attn=84.8,
  gdn_qkvz=73.6, ffn=30.9, gdn_wy_prep=24.7, gdn_out=24.2, qsa_gemms=23.1, hc_combine=18.2,
  hc_in=17.5, gdn_wy_state=16.7, qsa_idx_topk=12.8.
- **Batch cold-expert DMA + drop per-layer `stream_copy` sync** (est. 3-10 ms/chunk): prefill
  issues per-expert `cudaMemcpyAsync` runs + 5 tiny metadata copies per batch, then host-syncs
  `stream_copy` every layer; `cudaMemcpyBatchAsync` (CUDA 13.2, zero uses today) + event-query
  spin on buffer-0 reuse; bit-exact. Files `engine_iq.cu` around 3792/4504/4653-4695/4778-4781.
  Note: current line numbers shifted slightly; search by function names.
- **Sweep `QWEN4_PF_PRED_P` (existing env)**: predicted prefetch currently prefetches all
  non-resident experts (expert-id order, not hit-count); sweep 128/160/192/224/256, log hit rates;
  bit-exact; est. 0-20 ms/chunk.
- **KV outer staging for >16K**: `stage_kv_layer` copies `[cap,end)` per QSA layer on compute
  stream; move to `stream_copy` and kick at layer top, join by event before attention; est.
  2-4 ms/chunk at 55K; bit-exact.
- **VRAM budget**: expert cache vs KV pool (90 MiB) vs mirror (73 MiB) vs scratch (~0.59 GiB pf
  scratch freed during decode). `--vram-reserve-mb` 768; sweep only with decode risk check.
- **CPU pool tiny misses in predicted path**: measure `QWEN4_PF_DEBUG` miss-token distribution
  first; route <=8-token misses to CPU if >=20% of miss tokens.
- **Host affinity/QoS**: server/bench use `QWEN4_CPU_THREADS=8`, `MAIN_CPU=15`, `MAIN_PRIO=2`;
  pin workers highest priority (pending); test 7 vs 8 threads.
- **Scratch slab**: risk maintainability dual size/offset lists; consider host asserts (free).
- **QSA prefill K/V overlap on aux**: conditional only if scratch split available (needs 48 MiB
  second W scratch ≈40 experts); SMs saturated; defer.
- **Server**: delta prompt streaming, TCP_NODELAY, single engine lock are appropriate; startup
  cost is PLE preload/graph capture, not per-turn TTFT.

### 3.5 Literature / architecture-level ideas (Muse Ember memo 5 + broad sweep)

- **Persist learned expert placement** across runs (serialize EMA/selected hot set; load before
  placement) — est. +3-8% on short generations, low effort, parity neutral; must include full
  checkpoint state if persisted across prefix restore.
- **Enable small prefix-cache slots in server mode**: server launcher passes `--prefix-cache-slots 8`
  already; kV pool 2048; verify restore works under multi-turn/OpenAI API.
- **Multi-candidate prompt-lookup grafting** (top-2/3 matches into DDTree) for code-edit workloads;
  est. +10-30% on lookup-hit steps; draft-only.
- **Next-draft overlap**: draft next block on aux during verify when accept=8 predicted; risky
  SM/PCIe contention; probe idle gaps first.
- **Speculative KV/lookup** tuning via AIMD `pl_win` already exists (8->16->32->64->128).
- **Zero-code sweeps** first: `GPU_COLD_PCT`, `CPU_HOT_EXPERTS`, `STAGE_BLOCKS`, `STG_GU/DN_MULT`,
  `PF_PRED_P`, `KWEN4_ADAPT_*`, `KV_POOL_SETS`, `KV_VRAM_TOKENS`, `CPU_THREADS` (only 7/8).
- **Lossy separate-mode only**: expert-budget constrained verification / HOBBIT low-bit fallback /
  slice-MoE / quantization compression -> never default (would fail Gate A); opt-in with
  `tools/eval_kld.py` if ever.
- **Not worth it**: FlashInfer/vLLM/TensorRT-LLM adoption (JIT/Python/serving oriented, WDDM/8GB);
  EAGLE-3/Medusa retraining (no data, DFlash2 accept saturated); continuous batching (architecture
  rewrite, single-stream latency focus); bigger linear draft T=16+ without tree cost model
  (unique cold experts grow linearly); full-GPU residency impossible on 8GB; Thin MatMul theory.
- **V4.1 Flash Free new findings (2026-12-17)**:
  - Zero-Entropy Speculation arXiv:2612.25280 (exact 1.15x over DFlash-2; MZE non-exact ignore).
  - GPU-resident in-graph expert-cache LRU: llama.cpp issue #29949 / commit `c81901a57`
    (64.7->93.5% hit, 3.5-4x on 24GB 7900XT); MethodOff arXiv:2612.21735 (zero-sync GPU LRU,
    parallel UVA promoter; UVA 2.09-2.44x faster than batched H2D DMA on RTX 5090).
  - Twig arXiv:2608.01651 / SpecLA arXiv:2607.16673 tree GDN recurrence verification (3.4-7.7x
    linear-attn tree verify, 82-99x less transient state).
  - Coda arXiv:2612.22688 log-structured page-aligned KV segments + layer-pipelined prefetch;
    1.30-2.79x over vLLM on PCIe H100 NVL, lossless.
  - RetroInferV2 arXiv:2612.25912 GPU-side CLOCK cache management + fused sparse attention;
    second-order score estimation changes Top-2048 risk -> monitor only.
  - OSDI'26 arXiv:2606.10493 CPU-GPU hybrid cloud SLOs: AVX-512 FP8 GEMV 4-5x vs BLAS;
    dual-batch attention-MoE overlap; format-specific CPU GEMV + overlap.
  - Ocyroe arXiv:2612.26162 split verification (unmasked prefix + masked tree suffix LSE merge;
    exact, +3-6% at >=32K).
  - KVStripe arXiv:2612.20395 per-step range map/layout gain (~10% goodput); exact.
  - llama.cpp PR #30966 cache-size/CPU-share autotuning (small cache favors CPU misses; large
    cache reverses).
  - FreeToken arXiv:2608.16157 edge-native 35B on 8GB laptop GPU residency policy (mine ideas).
  - Monitor only: Page Parcels 2612.21497 (codec needs OS support), PSR/SPICE/LuckySpec (parity
    loss), CoX-MoE AMX (no AMX), MMA multipath (multi-GPU), kernel page-cache tiering 2608.12103.
  - MoE cache eval methodology 2608.07911: replay semantics overstate recency-only policies
    27-29%; validate with per-step union vs capacity traces.

## 4. Ranked implementation backlog

1. **GPU validation of pending batch** (once allowed): rebuild/check diff, Gate A edge parity
   (`tools/parity_edge_fast.py`, iq2s_abl, lengths 65,67,100,156,333,16501, max-new16) + long
   parity 3072/3072 + clean pair max-new8 and long n=1024; verify KV prefetch dedupe perf via
   `--profile-decode`/stamps; `cuobjdump` STACK:0; commit (`Xanglu`), update ledger, restart
   server, verify `/health` + chat.
2. **Zero-code env sweep** (single server instance boot per config? Use bench harness; keep
   desktop contention noted): `QWEN4_GPU_COLD_PCT` {35,40,45,50,55,60}, `QWEN4_CPU_HOT_EXPERTS` {0,1,2,4},
   `QWEN4_STAGE_UNROLL` {1,2,4,8}, `QWEN4_STAGE_BLOCKS` {4,5}, `QWEN4_STG_GU/DN_MULT`,
   `QWEN4_PF_PRED_P` {128,160,192,224,256}, `QWEN4_ADAPT_SWAPS/PERIOD` {32/64/128, period 1/2/4},
   `QWEN4_KV_POOL_SETS` {512,1024,2048,4096}, `QWEN4_KV_VRAM_TOKENS` {16384,24576,32768} (watch
   expert count/free VRAM), `QWEN4_CPU_THREADS` {7,8}; record exact IDs every config.
3. **T=16 chained DFlash verify** (`QWEN4_DF_T16=1` design in §3.2) — implement carefully,
   preserve env-off bit-exact fallback; measure tokens 9-15 acceptance; add draft-KV injection
   if needed.
4. **Cost-based GPU/CPU cold split + SpecMD least-stale adapt eviction** (router/adapt host logic
   only; measure `QWEN4_CPU_LOG`/profile first).
5. **Two-chunk staging pipeline** (`QWEN4_STAGE_SPLIT`; exact, graph-safe; measure stage/compute
   overlap with profile).
6. **Parallel topk phase-1/hist + scorer grid cap**; verify byte-identical `d_qsa_topk` arrays
   unit-test style before Gate A.
7. **Dense s8tc GEMV tier-0 then tier-1 register double-buffering**; watch regs/STACK and
   occupancy; benchmark standalone shapes (2048x2048, 12288x2048, 512x2048) B=8.
8. **Stile MoE `in_vram` mask `__ldcs`/next-tile prefetch + down carveout=100** test.
9. **Observation/experiment candidates**: paired-token shared-KV attention (measure Top-512
   overlap first), `elytra`/Ocyroe split verify, Coda-style large KV segments, in-graph GPU LRU
   for expert cache (measure host sync cost first), AVX-512 stile prefetch/QoS pending. Zero-Entropy
   Speculation after T=16, Twig/SpecLA if T=16 tree mode; AMTP/DLoop adaptive horizon; HybridSpec
   router-boundary only if T=16/verify splitting still leaves large gains.
10. **Prefill follow-ups**: `cudaMemcpyBatchAsync` cold staging + async doorbell D2H; `PF_PRED_P`
    sweep; KV outer staging on `stream_copy`; persist expert placement server; monitor prefill
    with desktop contention.

## 5. Validation checklist / commands

- Stop server (only our serve.py/qwen4_fast_iq processes; never kill desktop apps):
  `Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'tools\\serve\.py' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }; Get-Process qwen4_fast_iq -ErrorAction SilentlyContinue | Stop-Process -Force`
- Build CPU-only: `powershell -NoProfile -ExecutionPolicy Bypass -File build-win\build_fast.ps1 -Target engine`
  then `Copy-Item -Force build-win\qwen4_fast_iq.exe qwen4_fast_iq.exe`.
- Resource check: `cuobjdump --dump-resource-usage build-win\qwen4_fast_iq.exe` (keep STACK:0
  on CUDA hot kernels; note new template instances).
- Bench pair: `python tools\bench_longctx_turns.py --engine build-win\qwen4_fast_iq.exe --model "C:\Users\Jacob\.qwen4_fast\models\iq2s_abl\qwen4_iq.q4iq" --ple-gguf "C:\Users\Jacob\Documents\Strata\Models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf" --expert-profile "" --prefixes 26000,55000 --suffix 2048 --pf-chunk 4096 --vram-reserve-mb 768 --max-new 8 --kv int4 --mode hybrid --json C:\Users\Jacob\.polystrata_bench\<name>.json --out C:\Users\Jacob\.polystrata_bench\<name>.log`
  - Harness sets env defaults: `QWEN4_CPU_SHARE=0`, `SCHED_SPIN=1`, `CPU_THREADS=8`,
    `MAIN_CPU=15`, `MAIN_PRIO=2`, `KV_POOL_SETS=2048`, `GPU_COLD_PCT=50`,
    `ADAPT_EARLY_SWAPS=192`, early/late period 1, `ADAPT_SWAPS=64`.
- Edge parity: `python tools\parity_edge_fast.py --engine build-win\qwen4_fast_iq.exe --model ...iq2s_abl... --ple-gguf ...Qwen4-35B-A3B-UD-Q6_K_XL... --dflash ...iq3_xxs\dflash2_q4.q4iq --tokenizer ...iq2s_abl\tokenizer-compat --expert-profile "" --lengths "65,67,100,156,333,16501" --max-new 16 --log-dir C:\Users\Jacob\.polystrata_bench\parity_<tag>`
- Long parity: run engine `--ids-file build-win\parity_long_ids.txt --max-new 1024 --mode hybrid
  --prefix-cache-slots 8 --tree-stop-p 0` with standard env (CPU_SHARE=0, CPU_THREADS=8,
  MAIN_CPU=15, MAIN_PRIO=2, KV_POOL_SETS=2048, GPU_COLD_PCT=50, ADAPT_*), then
  `python tools\compare_long_parity.py <log> C:\Users\Jacob\.polystrata_bench\parity_long_poly.json`
  -> expect 3072/3072 `ALL_1TO1: True`.
- Restart server at the end: `& "C:\Users\Jacob\.qwen4_fast\start_server_iq2s_abl.ps1"` then
  verify `/health` and a chat completion (`2+2 -> 4`).
- Update `experiments.tsv` + `SUMMARY.md`, copy receipts to `benchmarks/polystrata_compare_20261216/`,
  commit with `git -c user.name="Xanglu" -c user.email="Xanglu@users.noreply.github.com" commit`.

## 6. Research agent usage notes

- Runs used: 5 initial free? First 5 `opencode-go/muse-ember-1.1` (paid) before "free" rule was
  stated, then 5 `opencode/muse-ember-1.1-free` + 4 follow-ups on those free sessions + 1
  `opencode/deepseek-v4.1-flash-free`; **all future research sessions must use free models only**
  (`opencode/muse-ember-1.1-free`, `opencode/deepseek-v4.1-flash-free`), explicitly specified in
  every `subagent` call even for follow-ups, verified via `session_v2.model` cost 0.0.
- Subagent prompt template: read-only research; no file edits; no build; no GPU/engine/server
  commands; return mechanism + source link + integration point + estimate + effort/risk + parity
  impact + validation plan; include "monitor only" list.
- Keep this doc updated with measured results and decisions; newest entries at bottom of §4
  backlog or new dated sections as work proceeds.


## 7. Deep-dive verification of new papers (V4.1 Flash Free follow-up, 2026-12-17)

Research-only audit (free session, no edits/GPU). Corrections and updated assessments:

- **Important baseline correction**: board benchmark prompts saturate `avg_accept=8.0`, but a
  real-workload eval (`benchmarks/exp1_eval_jmeans_fp8.txt`) had `avg_accept` 3.4-5.4; expert
  cache in another doc benchmark was 3829/10240 (37.4%). Any T=16/tree speculation decision must
  be balanced against real accept length and verify cost (~1.6-1.9x), not only board saturation.
- **Zero-Entropy Speculation (arXiv:2612.25280)** — downgraded/mostly already present:
  verified exact sampler is exponential-race/Gumbel-max with fixed uniforms `z_t = argmax_i
  log(u_{t,i}/p_i)`; ZE certificate is `x_t = z_t for all t`; tree is best-first K=16 incl. anchor
  with draft scores `Phi_beta(q;u)` (beta=0.25). Reported 179.6 tok/s ZE vs 165.6 Verify-16 Tree
  vs 154.3 DFlash-2 on H100, 3229 prompts. **At temp=0 greedy, conditioning on u is vacuous**
  (`Phi_beta` collapses to `q_i^beta` ranking); ZE's real 8.5% edge over same-budget tree is a
  temp>0 effect. We already have best-first lattice tree, suffix grafting, `depth_decay`
  (~`tree_temp`/decay). Actionable residue only: K=16 best-first tree (needs 16-node
  `TreeSpecIQ`, 16-node GDN snapshot slots, T16 tree graphs; `graph_t16_*` exists only linear)
  and sweeping beta-like decay. Est. -5% to +12%, unproven; effort L, parity exact. No public
  code observed in abstract/HTML.
- **In-graph GPU expert LRU (llama.cpp issue #29949 / commit `c81901a57`; MethodOff
  arXiv:2612.21735)** — verified real but modest for us. llama patch keeps persistent i32 state
  `owner[n_expert]`, `slot_of[n_slot]`, `last_use`, `tick`; `k_lru_decide` single-thread
  deterministic, dedupes duplicate ids, requires `n_tokens*n_used <= n_slot`; `k_lru_fill`
  copies uint4 directly from pinned host memory in-kernel over PCIe; per pooled layer; graph
  edges order decide -> fill -> readers. Author reports 26.2 GB/s on 3090 (PCIe4 x16),
  47.6 -> ~50 t/s; issue still open, branch `lru-upstream-v3`; some Windows 2x3090 users fail
  to activate pools. MethodOff headline depends on approximate treecode attention (BIRCH;
  PPL 12.463 vs 12.491) -> not parity-safe; portable piece is UVA zero-copy + zero-sync GPU LRU
  (2.09-2.44x vs batched H2D in-graph microbench on RTX 5090; 85-90% hit). Our current swap path
  syncs host (L3266-3268) then re-uploads `h_exp_in_vram` + 80 KiB ptr mirror; in-graph decide
  could write `lw.d_exp_ptrs[l][e]` directly (same-size slots per layer). **Showstopper**: our
  expert slab is global across 40 layers, fills for layer 39 can overwrite slots needed by
  earlier layers unless fills precede all readers or bucket doorbell pacing is kept. Est.
  0.3-1.5% unless profile `_adapt_ms` proves >0.5 ms/step; effort M, risk medium (WAR hazards
  across streams), placement-only parity safe. Measure `_adapt_ms` first.
- **Twig (arXiv:2608.01651) / SpecLA (arXiv:2607.16673)** — verified Twig closed form Eq. (7):
  `B0 = D_P(QS_pre)`, `R = D_beta(V - D_P(KS_pre))`, `U = sum_{m=0..d} (-G)^m R`
  (ancestor-masked finite-Neumann expansion; nilpotent -> mathematically exact), value-tiled TC
  kernel, factorized token-scale state `S_new = P_a S_pre + (D_a K_a)^T U_a`, commits folded
  into one launch; claims 3.4-7.7x linear-layer tree verify, 82-99x less transient state, 2.03x
  vs tree baseline, SGLang CUDA-graph integration. SpecLA uses serial/tree-masked kernels + state
  recovery + delayed update; confidence-pruned/target-aligned **trained** drafter not actionable.
  Our GDN verify walks DFS nodes with 3 `branch_slot` snapshots (`gdn_anc`), tree depth serial
  today; Twig replaces with one masked pass. Memory savings irrelevant at 8 nodes/3 slots; with
  MoE dominating step on 8 GB, est. +1-4% end-to-end at T=8, more at T=16+. Parity: exact math
  but different FP association -> must run Gate A; effort L, risk medium.
- **Coda (arXiv:2612.22688)** — gain is multi-request concurrency, not us: 1.30-2.79x over vLLM
  by sustaining 1.25-5.13x concurrent requests; "at low concurrency performs similarly to vLLM";
  relies on Vegas approximation and only migrates ~3.5% of pages assuming evicted pages remain
  unimportant (approximate). **Transferable cheap trick**: `stage_kv_layer` currently stages host
  KV per layer on compute `stream`; issue layer `qi+1` staging on `stream_aux` while layer `qi`
  computes (spans already 256B-aligned contiguous ranges). Est. +2-5% long-context prefill,
  effort S, parity exact.
- **Ocyroe (arXiv:2612.26162)** low: split tree attention into unmasked prefix + masked suffix
  merged by LSE; claims <=4.19x lossless vs AR (Qwen3-4B/8B/14B). At 8 nodes mask 16-bit/8 queries
  negligible; revisit only with T=16-32.
- **OSDI'26 (arXiv:2606.10493)** monitor only: AVX-512 FP8 GEMV is E4M3->BF16 `vdpbf16ps` +
  post-scale, format-mismatched with our integer IQ codebooks (`cpu_moe_iq.hpp` already does
  int dot + float FMA with AVX-512 VNNI bit-exact); 815 GB/s is dual-socket; dual-batch
  attention/MoE overlap we already do (`cpu_pool.host_job_submit/wait`).

Updated recommendation from deep-dive: (a) measure `_adapt_ms` and stage-DMA wait; skip in-graph
LRU if <0.3 ms/step; (b) cheap Coda-style cross-layer KV staging on `stream_aux` for long prefill;
(c) only then consider K=16 best-first tree (ZE/Twig) with Gate A; validate all with Gate A ->
Gate B -> A/B logs in `benchmarks/`.


## 8. Additional paper sweep (V4.1 Flash Free, 2026-12-17)

More new papers found beyond §3/§7 (ranked for fit; research only, estimates marked):

1. **ReTree — arXiv:2612.26034 (Dec 2026; github.com/Adamlong3/ReTree)** — training-free
   greedy tree decoder: when target token is absent from a node's children, search sibling
   candidates using target logits already computed in the same ancestor-masked verify pass;
   recovery uses historical frequency gate (one-time calibration pass), current target
   probability-ratio gate, stop-token guard, continues along that branch within tree budget;
   request-local n-gram path prior changes sibling selection. Built/tested with DFlash + DDTree.
   Paper temp=0 K=16 Qwen3-4B/8B: +9.3-10.5% decode speedup, +11.8-12.9% mean accepted length
   vs DDTree (DFlash 4.68x / DDTree 4.81x over AR). Fit: tree verify graphs
   `graph_t8_tree_a/b_{dense,sparse}`, `commit_tree` path in `engine_iq.cu` decode loop, tree
   builder `k_dflash2_selector_tree`/`k_set_linear_tree_spec` in `kernels_dflash2.cuh`
   (~L1017-1128); needs per-node target argmax/logits retained and recovered branch commit;
   current `TreeSpecIQ` has 8 nodes and only 3 `branch_slot` GDN snapshots -> widening/recovery
   may need extra snapshots. Est. +2-6% decode at our K=8 / avg_accept 3.4-5.4 (paper K=16
   dense gain won't fully transfer); effort M, risk medium; parity exact if recovery selects
   only target-greedy-matching branches, verify at temp=0; validate tree-only first, Gate A +
   accept-length/tok/s A/B.
2. **Ferry — arXiv:2612.14885 (Dec 2026)** — lossless batched MoE offloading: lookahead cache
   (decayed history + next-step expert forecasts), online window-aware prefetcher adapting
   prefetch depth to compute/transfer overlap, expert transport pipeline overlapping transfers
   of losslessly compressed weights with GPU decompression; trained expert activation predictor
   (ShareGPT), shared GPU frame pool. Claims 1.18-2.95x decode vs vLLM/llama.cpp/DeepSpeed/
   MoE-Infinity/Diff-MoE, B=1..32, RTX 4090D/A40, Qwen3-30B-A3B/Mixtral/Switch-128, TTFT -34%.
   Fit: `maybe_adapt_vram_cache`, `cap_buckets`/`slot_owner`, `h_exp_in_vram`/`h_ptrs_mirror`,
   per-5-layer paced swap on `stream_adapt`; our cold experts in pinned host RAM + CPU pool.
   Est. +2-6% decode if victim/prefetch selection + overlap reduce PCIe waits; transport
   compression gains little on 2-4-bit IQ weights and adds decompressor; effort L, risk medium
   (predictor training/cache coherence); parity exact placement-only/decompression must be
   lossless; validate identical `d_exp_ptrs` sets, `_adapt_ms`/hit rate, Gate A.
3. **TideCache — arXiv:2611.26619 (Nov 2026)** — serving system for hybrid LLMs with
   heterogeneous KV/recurrent caches: transparent Cache Pool redistributes physical GPU pages
   among cache components without changing fixed virtual addresses; Cache Streamer uses compute
   windows of bounded-state layers to prefetch next global-attention layer's prefix into shared
   GPU slots, overlapping layer-wise transfers with compute. Fit: 30 GDN + 10 QSA layers; our
   `stage_kv_layer`/`ensure_kv_stage` currently stage on `stream`; `stream_aux` + events can
   prefetch next QSA layer KV during GDN compute; also relevant to `prefix_cache.cuh`. Est.
   +2-5% long-context prefill/decode when host KV staging on critical path; near 0 short ctx;
   effort M, risk low-medium (event order, WDDM residency), parity placement-only exact.
4. **Adapting Tree-Structured Speculative Decoding to DeepSeek-V4 — arXiv:2609.24698
   (Sep 2026)** — tree speculation for compressed-attention hybrid models: branch-aware causal
   verification, temporary branch-state isolation, accepted-path state refresh; DeepSeek-V4-Flash
   budgets D=5-8, higher accepted length than linear in all settings (D=8 ~2.83-3.41 vs 2.39-2.84),
   up to ~18.5% decode throughput; overhead grows with cross-branch state divergence. Confirms
   our `TreeSpecIQ` isolation design (`parent/depth/anc/anc` masks, `gdn_anc`, `ple_anc`,
   `branch_slot`), supports T=16+ tree scaling only if branch snapshots extended beyond 3 slots;
   blueprint, not drop-in; est. +1-4% after ReTree; effort L; parity exact only with isolated
   branch state + target verify.
5. **Premix — arXiv:2612.17776 (Dec 2026) & HiState — arXiv:2610.41508 (Oct 2026)** — hybrid
   prefix/state caching: Premix co-schedules KV cache and linear-attention recurrent-state
   checkpoints on RadixGraph accounting for dependency/recovery cost; HiState hierarchically
   retains hybrid prefix checkpoints to avoid evicting reusable prefixes/missing checkpoints in
   agentic workloads. Fit `HybridPrefixCache`/`prefix_cache.cuh`, KV page cache, GPU mirror,
   recurrent-state restore; upside multi-turn/prefix-reuse prefill, not cold decode; effort L,
   risk medium (restored state must be bit-compatible); monitor unless prefix-reuse dominates.

Monitor-only / not applicable: State/checkpoint compression lossy (WEAVE 2611.36893,
StateTier 2612.07603, LeapQuant 2609.38166, Joint KV/Recurrent-State Quant 2611.38968);
approximate sparse/verify (Glimpse 2611.39994, StrataFlux 2611.08363, SuffixReplay 2609.33477,
Layer-first KV loading 2612.05370 — our layer staging already close); routing/cache changes
altering outputs (CECAR 2611.20119, RIVET 2612.01990, Bevy 2611.04794, ValuSpec 2610.31338,
AdaTree 2611.38572); new drafter architectures requiring training (LinearSpec 2612.02985,
ReaDy 2610.20503, H-Spec 2609.24197, LongSpark 2609.37029, UBTree 2609.39972, DScale 2609.37532,
Packed-SS 2610.33379).


## 9. Third paper sweep (V4.1 Flash Free, 2026-12-17)

New 2025-2026 findings beyond §3/§7/§8 (agent note: some suggested repo filenames were
approximate; map concepts onto actual qwen4_fast_iq files below):

1. **ECHO — OSDI 2026** (`usenix.org/conference/osdi26/presentation/liu-guangda`): lossless KV
   cache offloading for native sparse attention. Graph-friendly cache manager does dynamic
   sparse-KV eviction/recall inside GPU graphs; exploits numerical predictability of indexer
   scores + sequential query processing for lossless intra-query prefetch (decode) and
   inter-query prefetch (prefill); pipelined fused kernel overlaps KV recall with indexer
   computation. Claims up to 2.1x generation throughput over SGLang/vLLM at long context.
   Fit: our QSA indexer kernels + KV page cache/prefetch (`k_qsa_idx_score_s8tc`,
   `k_qsa_kv_cache_prefetch_iq`, `prefix_cache.cuh`) — overlap host page fetch with score scan
   instead of synchronous prefetch after topk; avoids host syncs. Est. +3-8% long-context when
   page misses occur; ~0 short addresses already VRAM; effort M, risk medium (in-graph cache
   state); placement/DMA only -> parity exact.
2. **llama.cpp PR #33873 (`qwen4exp`) — bypass QSA lightning indexer when all pools fit
   `top_k`** (Dec 6 2026): when `n_pool - 1 <= indexer_top_k / kpool`, top-k retains every
   causal KV cell; PR builds direct causal mask and skips indexer Q projection/RMS/RoPE,
   lightning-indexer scoring, top-k and scatter on all 10 QSA layers while preserving raw/pooled
   key writes for exact transition past threshold. Reported lossless 64/64 token parity on
   Qwen4-35B-A3B; Snapdragon X2 decode 24.34->30.69 tok/s (+26.1%), prefill 75.25->89.11
   (+18.4%); RTX 5090 removes redundant QSA indexer launches. Fit: short-context QSA graph
   dispatch in `engine_iq.cu`; verify whether our dense/verify path already bypasses indexer
   for <=2048/4-token-group threshold (we use Top-2048 in 4-token groups); otherwise add
   all-pools-fit causal-mask fast path. Est. +2-6% for <=2048-token agentic decode/prefill;
   effort S/M, parity mathematically identical (validate Gate A at threshold crossing).
3. **llama.cpp PR #33774 — zero-copy host-mapped sparse main KV offloading** (Dec 5 2026):
   keeps QSA/indexer keys + recurrent/DeltaNet state in VRAM, places only large sparse-attn
   main KV in per-layer zero-copy host-mapped pinned memory; single-token decode emits compact
   `kv_rows` (<=2080 rows/layer) and does ONE coalesced PCIe gather into ~2 MiB VRAM scratch
   before flash attention, avoiding 7.6x slowdown from GQA heads repeatedly reading zero-copy
   mapped host memory over PCIe which bypasses GPU L2 on Windows WDDM; enables 256K-512K
   contexts on 8-16 GiB GPUs with full CUDA-Graph decode. Fit: our KV int4 host offload,
   `stage_kv_layer`/`ensure_kv_stage`, QSA sparse fetch buffers; coalesced per-layer gather to
   small VRAM scratch is essentially our KV page cache/prefetch design (or bulk gather for large
   topk on prefill). Est. +2-6% long-context if current gather scattered/WDDM-hostile; effort M,
   parity exact.
4. **HiDraft — arXiv:2612.14420 (Dec 9 2026)**: long-context speculative decoding with
   hierarchical drafter KV; training-free lossless; sliding-window drafter gets distant context
   via pages selected by target attention; hierarchical drafter KV keeps unselected pages in
   host DRAM and fetches selected pages while verification runs. Claims up to 2.6x faster than
   sliding window across 11 drafter-target pairs, raises DFlash2 mean speedup 2.82x->4.04x,
   DSpark +45% at 256K. Fit: our DFlash2 uses `DF_SLIDING_WIN=2048`; SuffixHint only cures
   suffix blindness; extend drafter attention (`kernels_iq_sm86.cuh` around `k_dflash_*`,
   drafter KV buffers in `engine_iq.cu`) to consume target-selected distant QSA pages with
   hierarchical host staging. Est. +2-7% long-context decode (8K-1M), ~0 at 1K; effort L, parity
   draft-only exact.
5. **llama.cpp PR #34310 — CUDA pipeline quantized MoE MMQ** (Dec 10 2026): two-stage `cp.async`
   pipeline overlaps weight/activation loads with matrix multiplies; expert-order tile
   scheduling reuses expert weights in L2; supports Q4_K/Q5_K/IQ4_XS `MUL_MAT_ID` incl fused
   gate/up SwiGLU; selects wider tiles from mean tokens/expert. Fit formats differ (we have
   IQ1/IQ2/IQ3) but load pipelining/expert-order tiling/fused gate+up maps to
   `kernels_moe_stile.cuh`/`kernels_moe_api.hpp`; port only load pipelining/tiling preserving dot
   accumulation order. Est. +2-6% MoE-bound decode/prefill if load latency exposed; effort M/L,
   risk register pressure/STACK, parity requires Gate A 0-diff.
6. **Efficient, VRAM-Constrained xLM Inference on Clients — MLSys 2026 Industry Track**
   (arXiv:2604.26334): lossless pipelined sharding (sub-layer CPU-GPU sharding, CPU offload,
   pipelined copy-compute, prioritized tensor placement, benchmark-profile-guided schedules;
   contention-aware profiling notes PCIe and CPU compete for memory-controller bandwidth;
   token-tier scheduler shifts work by token count). Claims up to 6.7x TTFT / 30x TPS vs
   aggressive baselines. Fit: scheduling ideas for `maybe_adapt_vram_cache`, prefill staging,
   CPU pool; token-tier policy (prefill compute-bound -> GPU; decode traffic-bound -> hybrid).
   Est. +1-4%, mainly TTFT; effort L/XL, parity placement-only exact.

Monitor-only / not applicable: OSDI'26 Strata (batch scheduler), DirectKV (NVLink-C2C), Kairox
(neuron-level GPU-CPU balancing), GraCE (PyTorch graph compiler); Dec 2026 arXiv XPool
2612.05921 (multi-tier sparse-KV PD pool), HeadStart 2612.06227 (trained probe/XL), BudgetSpec
2612.17739 (graph-aware verify budget cost model, minor), DSpruce 2612.25909 / DSparse
2612.19852 / PivotDraft 2612.18073 / DFusion 2612.23699 (new drafter heads/training), LIGER
2612.17562 (low-bit indexer ~98% recall -> approximate), ExpertFetch 2612.27039 (simulated
hardware), SpillKV 2612.24831 (RL-trained memory), PD Next 2612.26609 (disaggregated cluster),
Downshift 2612.18060 / PRO-KV 2612.19709 (precision/quant changes), 2612.17856 (H100 Qwen4
measurement reference only). llama.cpp extras: #34174 QSA KV mapped-file extension (disk
page-cache for 256K+, CPU get_rows/layer), #33019 gate/up MMVQ split (format-dependent; test
our IQ quants first), #35016/#35018 (in-graph CPU-share path slower than host lookup; stall
fixed by yield -> caution for in-graph expert-cache host calls).


## 10. T=16 DFlash implementation blocker (verified in source, 2026-12-17)

Before enabling `QWEN4_DF_T16` on the 8 GB hybrid tier: `forward_target_body` sets
`exact_path = (is_verify || B <= 64)`, and hybrid decode MoE is gated by
`use_hybrid_dec = hybrid_offload && exact_path && B <= 8 && ...`. For `is_verify` with B=16,
`use_hybrid_dec` is false, so the exact_path MoE branch runs ONLY hot VRAM experts and never
stages/computes cold experts (no else-if fallback because `exact_path` is true) -> on our
2864/10240-resident hybrid model B=16 verify would silently omit ~72% cold experts and corrupt
results. Also `k_router_topk8_group_hybrid_iq` uses 8 warps and `s_ids[64]/s_tw[64]` (B<=8),
`s_cold_*`/scatter launch 64 blocks assumes <=64 pairs, and `process_cold_job` has a B<=8
x_q8 conversion branch. Therefore T=16 requires either:
- extend hybrid decode MoE/router/CPU pool/scatter to B<=16 (warp handles 2 tokens or 512 threads,
  s_ids[128]/s_tw[128], scatter grid >=128, CPU B>8 path verify), or
- stage all cold experts for B=16 via a decoded path without CPU pool (still need router output
  and hybrid offsets), or
- keep T=16 off on hybrid_offload tier.
Linear T=8 chained DFlash on hybrid is blocked by this; do not blindly set max_verify_T=16.


## 11. Exhaustive 2026 sweeps round 1 (three free sessions, 2026-12-17)

All new vs §3/§7/§8/§9/§10; read-only research, no edits/GPU.

### 11.1 Kernel / systems (Muse Ember Free)
1. **llama.cpp PR #33331 (merged 2026-11-29)** — AVX-512 VBMI/VNNI `vec_dot` for
   IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S: IQ2 grids via scalar loads (Zen4 gathers slow under
   GDS mitigation), IQ3 grid via `vpermi2b` in-register tables, mask-register signs,
   `vpdpwssd`; bit-identical, 1.15-2.29x single-thread vs AVX2, OLMoE tg128 +38%. Fit:
   `stile_rows16_avx512` in `cpu_moe_iq.hpp` uses `_mm512_i32gather_epi32/epi64` for grid
   lookup (exact Zen4 gather bottleneck); replace gathers with in-register permutex tables;
   watch FP1 port contention (`vpshufd` vs `vpdpbusd`, ik_llama issue #2409). Est. CPU IQ3
   ~2x, IQ2 ~1.3x -> 2-6% decode when CPU branch critical. Effort M, risk register pressure
   in 16-row kernel; integer dots exact, float scale epilogue unchanged -> Gate A safe. Validate
   with scalar-vs-kernel random-tile test (m=1..8) + Gate A.
2. **CUDA conditional graphs / SGLang PR #46211 (2026-10-24)** — device-side SWITCH/ELSE
   graph nodes (`cudaGraphSetConditional`) select body from device condition (e.g. commit graph
   by n_acc without host sync/branch); SGLang captures full spec step (draft+verify+extend) as
   one graph via child-graph splicing. Fit: decode loop graph selection/staging between
   `graph_df_draft`/verify/commit. Est. 1-4% decode (WDDM host sync costly); effort M/L
   (host nodes forbidden in conditional bodies; doorbell wait is kernel spin OK); same
   kernels/order -> exact. Validate Gate A + host-sync count/step.
3. **Lossless entropy-coded weights (measure first)** — Shannon-bound ANS arXiv:2606.15789,
   MINE dtANS-LLM arXiv:2611.09424 (2.52x on RTX 4060 Ti at 2.24 bpw), ZipFusion Nibble
   arXiv:2610.33719. Tile-level ANS/Nibble decode into smem inside GEMM; first offline histogram
   actual IQ blobs + INT4 KV (already entropy-lean; expect <=10-20% not 5x BF16 headline);
   if >=15%, repack dense/hot decode experts + matching CPU decoder. Est. 2-5% TPOT if traffic
   -20%; effort XL; bit-exact by construction.
4. **ADAngel OSDI'26 oracle kernel dispatch table** — offline analysis of per-(shape,bit-width)
   strategies -> Oracle Policy Map, near-free runtime dispatch; claims 5.1x decode vs llama.cpp,
   1.17-2.38x prefill TTFT vs TRT-LLM. Fit: formalize existing env sweeps (`STG_GU/DN_MULT`,
   sk4/sk8 tier, tile widths) into measured table keyed by (quant,N,K,m-class) consulted by
   launchers; est. 1-5%; effort M for table/L for generator; partial-product reconstruction
   can reorder FP -> pin per-kernel accumulation order + Gate A.
5. **WDDM shared-segment pinned-memory guard** — Strata issue #3725 (2026-10-22), VFlow-UMA
   discussion #34137 (2026-12-08): every mapped pinned buffer counts against GPU shared segment
   (~RAM/2 ≈15.6 GiB here); pinning ~14.8 GiB OOMs at startup; over-pinning starves page cache
   (file reads 150 MB/s, decode 83->61-70). Fit: cap mapped host experts (`WinMmapUVA`/sizing in
   `engine_iq.cu`) e.g. <=12 GiB + startup warning; 0% steady state, prevents startup OOM/cliff;
   effort S, parity placement-only.
6. **CUDA 13.2 transfer/host features** — `cudaMemcpyWithAttributesAsync` (single transfer L2
   access-policy attrs), spin-wait dispatch mode for `cudaLaunchHostFunc`/graph host nodes, reduced
   per-context local memory on WDDM R595. Fit: prefill cold-expert staging copies mark streaming
   dst; <1% est., effort S, Gate A safe.
Monitor: llama PR #27402 IQ panel GEMM (PPL shift 0.24%, gate >=8 tok/expert), MoeSQ 2610.02241
(2:4 SpTC lossy/B200), BitPrefill 2611.26657 (ternary), PagedMoE 2611.03173 (SliceMoE family),
vLLM PR #60602 FP8 QSA KV (our INT4 smaller), Event Tensor/MPK megakernel compilers, TaxBreak
2603.12465 (diagnostic), CUTLASS SM120 repack #26704, Q4_K AVX-512 PR #34861 (draft is Q4_0/GPU),
SGLang PR #51055 (Python staging), WDDM paging simulator.

### 11.2 Spec decoding / KV / attention (Muse Ember Free)
1. **Windowed-MTP sink residue — arXiv:2607.21535 (Jul 2026 NVIDIA; SGLang PR #32673)**:
   StreamingLLM window + attention sink applied to draft only; training-free; +28-44% per-step
   cost reduction at 1M ctx on GDN-MoE/Mamba2 hybrids; 2K≈4K window optimal; acceptance peaks
   mid-window. We already use 2048 ring (`DF_SLIDING_WIN`) with no sink tokens -> add sinks +
   sweep window. Est. 0% <=2K, +0-3% >=32K; effort S-M, draft-only exact.
2. **Training-free verify-length scheduling — DSpark residue arXiv:2607.05147 (Jul 2026) +
   SGLang PR #28045 + EntMTP entropy signal arXiv:2606.27550**: semi-AR drafter needs training
   but confidence-scheduled verification (prefix-survival probs × profiled cost table) and
   SGLang startup-profiled `E[tokens|k]/cost(k)` are training-free; distinct from EVICT/AMTP.
   Fit: real workload accept 3.4-5.4, skip low-survival tail tokens saves verify cost. Est.
   +2-8% real-workload decode (0% board); effort M-L (per-length verify graphs, cost profiling);
   parity exact (same verify acceptance rule).
3. **DoSA certified indexer screening arXiv:2610.13990 (Sep 2026) + HPC-Ops Top-K
   arXiv:2609.08450**: seed-set threshold lower bound + per-candidate score upper-bound
   certificate rejects ~97% keys before full scoring; exact same Top-K by score (common tie
   order), 2.74x indexer vs SGLang, 1.94x TTFT @1M. Fit: our prefill scorer+topk only ~12.8/577
   ms at 26K but grows ~10x at 256K; scores sum nonnegative terms -> bound needs per-group key
   norms stored at KV append. Est. +5-15% prefill >=128K, 0-2% decode; effort L; parity
   exact vs true score Top-K, but our topk is bin-quantized with index tie-break -> screening
   must map to bin-space semantics or external PolyStrata long parity breaks (self Gate A still
   passes). Validate set-identity vs current kernel incl ties/zeros first.
4. **RIFT draft-KV refresh arXiv:2610.31098 (Oct 2026 NVIDIA)**: training-free RIFT-stat splits
   draft KV budget rho recent + (1-rho) prefill-selected distant tokens, refreshed during decode
   to fight decode staleness; >98% full-cache acceptance at 32K with 8K budget. Fit: upgrade
   DFlash2 pure 2048 sliding window with distant selected subset. Est. 0-5% long-context decode;
   effort M-L, draft-only exact.
5. **IndexCache-as-predictor residue arXiv:2603.12201 (Mar 2026)**: paper reuses Top-K across QSA
   layers (75% indexer removed, lossy); exact transferable piece = cross-layer selection
   similarity as host-KV page-prefetch predictor (exact indexer+topk still run; ECHO-like new
   predictor source from previous QSA layer selections during GDN compute). Fit:
   `k_qsa_kv_cache_prefetch_iq`, `stage_kv_layer`. Est. +0-3% >16K; effort M; placement-only exact.
6. **LiteTopK fused sample-filter-select arXiv:2607.11976 (Jul 2026; vLLM PR #60618, SGLang
   PR #46434/#49807)**: conservative variant exact-by-score Top-K (sample threshold lower bound);
   1.49x prefill @1M on B200. Fit: prefill batched scorer materializes scores then topk rescans
   3x -> fusion avoids materialization. Est. +2-6% prefill >=55K; effort L; parity caveat: tie
   rule differs and >256-wide bins can leave quota at -1 in candidate kernel -> set differs from
   deterministic bin+index; adopt only with explicit parity decision/audit.
Monitor/rejected: training-required drafters (AngelSpec/DFly 2607.25852, DSpark, DFly2
2611.34776, StrongDrafts 2608.30252, SparDA Forecast, LTD 2603.01639, Acceptance-Aware
2609.24150, Osprey 2609.09338, Soft-MTP 2610.38331, Uni-LaSpec 2611.01617, ForeSpark/APEX/D-Cut
schedulers); selection-changing/lossy (HISA 2603.28458, MISA 2605.07363, Dustin sparse verify
ICML'26 2606.24957, STS 2605.15508, vAttention ICLR'26, FASA/RESA/Tactic/SeerAttention-R/
ThinKV/AMS/SpectralKV/MoEZip/IceCache/LookaheadKV, Louver/DisSparse top-p, EMNLP'26 sparse
verification, verifier-skipping 2608.14787, quantized draft KV 2611.20565); hardware/multi-GPU
(SADDLE/PIM, SwiftSpec, Spexis, SMOOTH, SpecStream, Adaptive DHiSparse, SparseSpec/Vegas, FreeKV,
TreeInCall NPU, FlashMLA SM100/Ascend).

### 11.3 Systems / serving (V4.1 Flash Free)
1. **LeanSparse arXiv:2611.04671 (3 Nov 2026)**: native sparse attention serving on
   DeepSeek-V4-Flash; prefill streams layer histories through two reusable GPU buffers overlapping
   next-layer load with compute; decode coarse-to-fine indexer search (compact reps -> refine
   original indexer keys for candidates), separate reused indexer/KV caches; claims 2.95x
   concurrency/2.14x decode over HiSparse at 950K. Fit: `ensure_kv_stage`/`stage_kv_layer` single
   large `d_kv_stage` copy on stream -> two rolling buffers overlap layer qi+1 with qi compute;
   est. +2-6% long-context prefill/lower peak VRAM; effort M/L; rolling placement exact, coarse
   indexer exact only if top-k/tie order preserved.
2. **Fewer Expert Transfers Without Changing Routing arXiv:2611.15842 (11 Nov 2026; NeurIPS
   AXIOM workshop)**: Belady evict expert whose next use farthest in future with routing intact,
   no quality loss; real CPU->GPU copy measurements OLMoE-1B-7B/L40S: 2.1x fewer copies than LRU,
   within 3.5% of optimum; next 16 tokens demand recovers 96% of reduction (past-count 27%).
   Fit: `maybe_adapt_vram_cache` victim by lowest EMA -> add next-use distance; DFlash2 verify
   evaluates router top-8 across up-to-8-node draft block each step as short-horizon demand;
   keep paced stream_adapt buckets. Est. +1-4% decode if swaps stall; effort S/M, risk
   async WAR, placement-only exact. Validate Gate A + `_adapt_ms`/copy bytes/hit rate.
3. **Sieve arXiv:2612.11674 (7 Dec 2026)**: adaptive late materialization FP8 KV for sparse
   prefill; append prefill only 5-31% of 64K-208K context read, each entry selected by ~11
   queries; choose on-GPU union-of-selections vs whole-context conversion, hide conversion in
   dedicated warp group of persistent attention kernel. Fit: `stage_kv_layer` stages whole
   spilled range per QSA layer; apply union-vs-whole to INT4/INT8 host KV on append prefills to
   avoid staging untouched history; est. +2-6% long-context append prefill; effort M; values
   unchanged but dequant/reduction order & top-k ties must match.
4. **Norn arXiv:2611.32295 (24 Nov 2026)**: context-length-aware offloaded inference; offline
   profiling builds sublayer compute-assignment + weight/KV placement plans with switching points
   as context grows; operator-major chunked prefill avoids repeated weight transfers and auto
   chunk size; claims 16.8x over Pipelined Sharding. Fit: `maybe_adapt_vram_cache` has no
   context-length-indexed plan; add context-length switching table for VRAM expert/KV split and
   chunk sizing. Est. +2-5% long ctx; effort M/L; placement/transfer-only exact.
5. **DraftBridge arXiv:2612.23924 (15 Dec 2026)**: drafter-agnostic retrieval extension (DFlash
   tested): host draft prefixes become exact-match queries into prompt/committed output; retrieved
   continuations merge with host candidates into shared-prefix tree under common verify budget;
   skip host draft when retrieval available and drafting costly; 1.05-3.83x over unmodified hosts
   on CanItEdit/HumanEvalFix. Fit: `SuffixHintIQ` only grafts 6-11-gram suffix matches into 8-node
   tree; extend exact-match retrieval to prompt/committed output + multiple continuations in tree
   budget. Est. +1-4% code-agentic; effort M, proposals only exact.
6. **FOLD arXiv:2610.20392 (14 Oct 2026)**: training-free long-context speculative decoding;
   exact local positions, all distant entries as far memory at one shared position, sharpen
   attention within far memory and separate far memory weight; six drafter-target pairs up to
   256K, best 2.08x->4.22x over AR. Fit: DFlash2 `DF_SLIDING_WIN=2048`; implement far-memory
   attention in drafter without target-selected page staging; est. +2-5% long-context decode;
   effort M, draft-only exact.
7. **BraidKV arXiv:2612.16196 (10 Dec 2026)**: bandwidth-demand-aware KV placement for agentic
   serving; placement by required loading speed rather than reuse probability; split KV blocks
   across HBM/DRAM/SSD to keep concurrent loading ahead of prefill; predict loading budgets from
   tool calls; evict least-stall blocks; claims GPU stall -90.7%, better TTFT. Fit:
   `ensure_kv_stage`/`stage_kv_layer` + `HybridPrefixCache` + kv_vram_cap + page cache; use
   per-layer compute vs 25 GB/s to choose prefix vs host; est. +1-4% long-context prefill; exact.
Monitor: FlashOffloading 2611.07542 (Ascend/PD), KVSeal 2611.40469/LoomKV 2611.32954 (BF16/FP8
compression, already INT4/INT8), Interlace 2612.20381 (host KV lifetime/reclamation), Draft-tree
oracle 2612.18604 (8-node too small), TESS 2612.14213 (template draft, covered by SuffixHint),
TripleKV 2611.25112 (SSD prefetch), MFlashKV 2612.09588 (trained), SparseHBF 2612.15728/PACER
2612.02987 (HBF/flash hw), Rimuru 2610.40305 (serving allocator), TableTune 2610.38968/DRelay
2610.01439/RebaseKV 2611.35764/SpecSched 2612.19820/JS2 2611.38629 (batching/multi-agent/trained),
JustFit 2609.17475 (MLX), TileKV 2612.12029 (Intel AMX), BitExact 2612.14014 (slower), KVCC
2612.16243 (compiler, no kernel gain).


## 12. Exhaustive 2026 sweeps round 2 (three free sessions, 2026-12-17)

New vs §3/§7-§11 only:

### 12.1 Kernel / systems (Muse Ember Free)
1. **llama.cpp PR #33682 (merged 2026-12-04) + PR #34075 (2026-12-08)** — sparse flash-attention
   decode (QSA `n_kv_max` hint) previously fell back to dense vec kernel reading every KV cell
   for q8_0/q4_0 caches; add row converter so only listed rows dequantized before sparse MMA.
   Measured RTX 3090 sm_86 Qwen4-35B-A3B q4_0 tg256 @131K 50.7->96.1 t/s, @32K 94.2->113.2 t/s;
   KLD identical to master. Fit: audit every QSA decode path in engine_iq.cu/kernels for dense
   full-KV fallback vs top-2048 selected pages/page cache; convert-at-read for listed rows only.
   Impact 0% if paths already sparse, up to ~2x attention at >=64K if fallback exists (attention
   ~6 ms/step). Effort S audit/M new path; values identical but sparse-vs-vec reduction order
   can differ FP -> Gate A per path. Validate per-mode Gate A 32K/128K + attention profile.
2. **CompileIQ / `--apply-controls` per-kernel tuning (CUDA 13.3, blog 2026-05-26)** — CTK 13.3
   Advanced Controls Interface: evolutionary search emits .acf passed to nvcc/ptxas per kernel;
   NVIDIA cautions ACFs rarely generalise, expect 2-3% on optimized kernels (15% marketing).
   Fit: hot TUs `kernels_moe.cu` separable; header-inlined kernels would need TU split/ptxas pass;
   requires 13.3 toolchain (we have 13.2). Est. 1-4% if anything; effort M; compiler controls can
   change FP contraction -> per-kernel Gate A + cuobjdump STACK:0 mandatory.
3. **Breakable CUDA Graphs for prefill — SGLang blog (2026-08-17)** — capture graph-safe regions
   as segments, run incompatible/host-dependent ops eagerly between; padding/reuse across shapes;
   claims 1.70x prefill vs eager (Python/Triton launch overhead). Fit: our graphs cover decode
   only; prefill chunks launch eagerly with host-dependent staging/adapt/KV ops as break points.
   Est. 1-3% prefill (C++ launches amortize better); effort L; exact if segment order unchanged.
4. **Mosaic ATC'26 (arXiv:2605.07719, 2026-05-08)** — CPU-GPU budget/granularity selection doesn't
   apply to model-native sparse attention, but CPU-GPU splitting does: split selected KV work
   across devices, compute partial (m,l,O) over host-resident INT4 QSA pages on AVX-512 CPU pool
   in parallel with GPU attention over staged pages, merge by LSE rescaling. Est. +2-6% decode
   >=32K where host staging critical; ~0 short ctx; effort L; CPU pool saturated by MoE experts,
   partial-softmax reorders FP -> Gate A risky. Measure host-staging wait share at 55K/128K first.
5. **CUDA 13.3 `cudaStreamBeginRecaptureToGraph` (release 2026-07-29)** — recapture stream
   directly into existing source graph, updating node params in place (topology must match);
   refresh graph params on shape changes without destroy+instantiate cycles. Fit: our many
   per-length/per-accept graphs; startup/setup only, ~0% steady; effort S/M (CTK 13.3); exact.
Monitor: ISCA'26 OASIS/Omni-LUT/EVA (LUT/VQ accelerators, EVA family=T-MAC), ATC'26 TensorBridge
(FP4->FP8 no FP8 TC on sm_86), HPCA'26 LiLo (Intel IAA), EuroSys'26 eLLM partial-KV recompute,
NSDI'26 Libra/FastServe/JITServe, SOSP'26 Janus/LLM-42 multi-request, ONNX Runtime #34417
AVX-512 MatMulNBits W4A16, llama.cpp #31855 pool_1d, #34787 BF16 GDN fusions (unused paths),
#35003 PRQ formats, ICLR'26 MicroMix (Blackwell MXFP), MLCEngine MegaVerify (tooling), CUDA Tile
C++ 13.3 (rewrite risk).

### 12.2 Spec / KV / attention (Muse Ember Free)
1. **Predictive-prefetch signals — DittoCache ATC'26 (doi:10.1145/3828523.3857042; LiteCache
   ancestor arXiv:2511.14510) + EarlySelectKV EMNLP'26 (2026.emnlp-main.229)**: DittoCache reuses
   head's previous Top-K set when cosine(query_t, query_cached)>tau (approximate, rejected); exact
   residue is using per-head cosine signal (adjacent-query Top-512 overlap avg 73% on
   DeepSeek-V4-Flash CSA layers) as confidence gate for predictive page prefetch while real
   indexer/topk governs attention. EarlySelectKV uses proxy queries from earlier hidden states to
   precompute selections early (training-free, +12.4% in their TRT-LLM offloaded routing). Fit:
   `k_qsa_kv_cache_prefetch_iq`/`stage_kv_layer`; idx_q already computed; issue predicted-page
   copies on stream_copy during scoring, exact prefetch still runs after topk. Est. 0-3% >16K
   where pool misses occur; placement-only exact; effort M; risk wasted DMA + WDDM pinned budget.
2. **Wave-quantized split sizing — omlx PR #4496** — key-split rule sizes splits so blocks-per-wave
   fill 46 SMs under 4096-key cap instead of landing just past core multiple; 7-21% on their
   verify attention. Fit: fixed n_splits=16 launches 256 blocks at B=8; choose splits from
   position-bucket (valid_len) formula only, never B-dependent (B=1 vs B=8 FP regrouping breaks
   Gate A) targeting total blocks ~ k*46*occupancy. Est. 0-3% decode attention; effort S-M;
   requires full Gate A + long parity re-proof.
Monitor/rejected: JetFire ATC'26 (approx hybrid-memory attention), Mosaic budgeting, UNIQUE
(EMNLP'26), ReSA (ACL Findings'26), Seer PQ-cluster retrieval, S4R subspace KV, SamKV AAAI'26,
A3 KV fusion; trained drafters SD2 AAAI'26 (2511.09844), SpecFormer, HCSpec, DART, SPEED, LongSpec,
NOSA, D3D (2611.06425), PTD/Goose/ASPIRE/Bi-SSD, Talon, DIAA; Chorus AMX, eLLM EuroSys'26
(doi:10.1145/3767295.3803570), HyperInfer IEEE TC Dec'26, CoPI PIM (2612.23679), DroidSpeak NSDI'26,
Libra/Symphony/RMC/WLM/Prism/CacheSched/KVLite/Octopus/MoE-Lego/ELDR/ATP, HiLLM/HyPIM/NOVA/
Gossamer/EdgeXpert (MICRO'26), MoE-Balance DAC'26, M-LoRA IJCAI'26; MLX/Metal PRs (n/a sm_86:
SGLang MLX #32451, MLX #5155/#4734, mlx-lm #2027/#2112 row-loaded-once ≈ paired-token idea,
SpecMoE).

### 12.3 Systems / serving (V4.1 Flash Free)
1. **In-graph MoE cache — llama.cpp PR #33963/#34267 (merged 9 & 16 Dec 2026)** — device-side
   cache assign/fill + host-call CPU-share operators inside CUDA graph, removing per-layer host
   sync/readback; reports +13.4-26.1% decode at 2-12 GiB caches on Windows RTX 5090 and Qwen4-35B-A3B
   RTX 5060 Ti field test. Fit: `maybe_adapt_vram_cache`, async hit path, decode call, poll_wait.
   Est. +10-20% decode if WDDM syncs dominate; shared-CPU share only +~4% over host lookup, share=0
   faster in their test. Effort high; **NOT default-safe**: open issue #34508 (12 Dec 2026) reports
   corrupted Qwen4-35B-A3B+Dflash/MTP output with `LLAMA_MOE_CACHE_IN_GRAPH=1` (KLD 0.0231; 94.56%
   top-1) -> must prove operator/fusion equivalence + Gate A + KLD before use.
2. **ClassLRU eviction — llama.cpp PR #31233 (merged 6 Nov 2026)** — 8-class decaying CRF/LRFU
   hybrid cache policy; +6-7% decode, -8% expert uploads vs SLRU; Belady hit 93.8% vs 86.5%. Fit:
   victim/EMA logic in `maybe_adapt_vram_cache`; host-only residency policy; est. 0-4% decode +
   small upload reduction on 8GB RTX 3070; effort low/risk low; exact parity expected. Validate
   A/B n8/n1024 with `QWEN4_ADAPT_*`, hit rate/step, Gate A.
3. **SplitVerify — arXiv:2611.39543 (29 Nov 2026, Microsoft)** — partitions each layer's
   speculative-verification attention between CPU and GPU over host-offloaded KV; CPU reads host
   KV 6-12x faster than PCIe; cost model selects split; "exact" means full attention not necessarily
   bit-identical FP; paper up to 2.5x over SpecStream at 128K. Fit: host KV staging and QSA
   verification attention; CPU pool contends with cold-MoE. Est. 0 short ctx, useful >16K; effort
   high/risk high; partial-softmax/FP reorder -> Gate A may fail.
4. **TreeWY — arXiv:2608.20961 (21 Aug 2026)** — snapshot-free GDN tree verification via
   tree-structured WY transform of gated delta rule; one triangular solve evaluates draft nodes,
   commit reconstructs accepted state, pseudo-value matrix replaces per-node recurrent states.
   Fit: `k_gdn_recurrence_iq` TREE_MODE branch snapshots `s_branch_S[3][16][128]` (L3672) +
   save/restore; covers 30 GDN layers. Est. 0-3% current decode, possible smem relief/wider trees;
   effort high/medium; FP-reorder parity risk; validate Gate A tree vs nospec temp=0.
5. **WriteScope/InplaceKVCache — arXiv:2609.14507 (13 Sep 2026)** — physically partitioned
   4-region KV format fixes CPU/GPU residency at write time, splits along sequence, runs CPU
   attention in place over its share, selects CPU share via roofline + online feedback
   (1.5-2.5x A100, 1.4-1.7x V100 >=8K). Fit host INT4 KV/page cache + CPU pool; conflicts with
   staged-copy model; long-context only; effort high/risk high (CPU contention, partial-softmax).
6. **DoMoE — IJCAI 2026 (DOI 10.24963/ijcai.2026/657)** — offline domain-specific expert routing
   tables from historical tokens + online embedding similarity; prefetches likely experts before
   layers with on-demand fallback; 1.32x avg throughput, 1.22x hit ratio. Fit `pf_pred_exp` and
   cache demand; est. 0-5% decode if prefetch accuracy improves; routing unchanged -> exact parity;
   effort medium.
7. **How Predictable Is Expert Routing in MoE Models? — arXiv:2612.13265 (8 Dec 2026)** — 18 MoE
   models: ~90% next-token expert activation predictable, falling to ~17% after 64 steps; trained
   predictor recovers half next-step gain; modeled 12-14% decode savings for single-user slow-link
   caching. Analysis/prefetch horizon: favor short-horizon prefetch; exact parity; low effort.
Monitor/not default-safe: Ostinato 2611.11533 (static cross-layer pool), DALI 2602.03495, Mira
2609.38090 (trained/lossy), HybridGen 2604.18529 (CXL), XM-Sparse 2611.22280, KVDrive 2605.18071
(SSD), UniCache SIGMETRICS'26 (prefix eviction), Saguaro 2603.03251, SSV 2605.19893, CommitMoE
(AAAI'26 changes routing), PSR 2610.34721, Speculating Experts 2603.19289, MoEWeaver 2612.13719,
llama.cpp #34172.


## 13. Exhaustive 2026 sweeps round 3 (three free sessions, 2026-12-17)

New vs §3/§7-§12 only:

### 13.1 Spec / KV / attention (Muse Ember Free)
1. **CurveK throughput-curve draft-length estimation — arXiv:2612.05252 (3 Dec 2026, Alibaba)**:
   estimates batch throughput curve directly from verifier-returned accepted-token depths per
   position and picks k at peak; training-free, no verifier change, vLLM-validated incl mixed.
   Fit: single-request adaptation for `graph_df_draft`/verify dispatch in `engine_iq.cu` —
   histogram accepted depths per step, choose verify length in {1,2,4,8} by expected tokens /
   measured cost curve fitted online; distinct from DSpark/SGLang PR#28045 (no startup profiling,
   no confidence signal). Est. 0% board, +1-5% real-workload decode (accept 3.4-5.4); effort M
   (per-length verify graphs exist B<=8; host-cheap/device-flag decision); parity exact (only block
   length varies). Validate real eval tok/s/accept vs fixed T=8 + Gate A.
2. **SpecExtend cross-model retrieval for draft KV — Findings ACL 2026 (2026.findings-acl.2153)**:
   training-free; draft model evicts/selects its KV using target model attention scores (cross-model
   retrieval) + hybrid tree attention for verify; up to 2.84x on 16K summarization. Distinct from
   HiDraft (§9 target-selected pages fetched during verify) and RIFT (§11.2 budget split by
   draft-side SnapKV): selection signal from target scores, draft keeps own compressed subset.
   Fit: DFlash2 drafter KV ring (`DF_SLIDING_WIN=2048`) — periodically rebuild drafter-visible set
   = recent window U target-QSA-selected distant pages (target topk groups already computed per
   QSA layer; aggregate on host/device). Est. +0-4% decode >=32K, ~0 at 1K; effort M-L; draft-only
   exact; validate accept-length A/B 32K/128K vs window and HiDraft-lite + Gate A.
Monitor-only: trained drafters SoloSpec 2612.23239 (LoRA self-drafter + LiteTree), DMTP
2611.37561+vLLM #71185 (native-MTP-first-token+DFlash2), OnlineSPEC ICML'26, SV companion-model
verify-length, Budget-Decides-Drafter 2612.04869 (temp>0); semantic/selection-changing SemanticSpec
EMNLP'26, FastKV ACL Findings'26, Olifant INLG'26, AgentSpec EMNLP'26, NOSA, MiniMax MSA2
2612.07395; GDN/linear variants Solar Delta Attention 2612.08728, Ark 2612.06276, Corrected Fisher
2612.12939, Kimi Delta Attention AMX 2612.12960, DeltaFlow 2612.06791, Unwrite 2612.04321,
capacity theory 2612.03155/2612.18631; serving/hardware UnifiedSparse 2612.15197, ECPrefix DAC'26,
WISP SIGMETRICS'26, vLLM Qwen4Exp DFlash2 tree-verify #72746 + aux-hidden #72364 (SM120/server,
validates TreeSpec design), vLLM DFlash context-limit KV-slot bugfix #71874 (audited our ring
writes window-bounded, no clamp onto live slots), vllm-ascend #23825/#25839, llama.cpp GDN
conv/prologue fusions #33868 (+3.3% tg128; largely already fused in our conv1d/recurrence prologue;
residual norm_gate launch can't fold trivially due cross-vtile RMS).

### 13.2 Kernel / systems (Muse Ember Free)
1. **llama.cpp PR #26079 (merged 2026-08-18)** — mvq->MMQ switch point was fixed compile-time
   batch 8; mvq re-decodes weights per output column while MMQ decodes once, optimal crossover
   depends on per-quant decode cost -> per-HW/per-quant switch points (K-quants gain; IQ2_XS/Q4_0
   don't). Fit: `matmul_iq` tier dispatch keys sk4/sk8/64r on (N,K) only, not gtype; add quant
   type dimension; IQ1 cheap (LUT), IQ3_XXS/S expensive; measure crossover per gtype B=8 on sm_86
   for dense shapes (2048x2048, 12288x2048, 512x2048). Est. 0-3% dense GEMV time; zero if current
   tiers optimal; effort S env-gated table; only adopt tiers proven bit-identical per gtype.
2. **llama.cpp PR #33791 (merged 2026-12-06)** — when IC*KH*KW<=85 pack several output positions
   per block (`threadIdx.y`) instead of one position/block with idle threads; their qwen4exp
   PLE-conv im2col 7.9ms->0.39ms per 2048-token ubatch, pp32768 +4.5%, identical PPL. Fit audit
   first: our `k_ple_dilated_conv_add_prefill_iq` is already direct 256-thread conv, not im2col;
   applies only if PLE conv block utilization poor; likely 0% but up to ~4% prefill if pattern
   exists; effort S-M, exact (packing positions doesn't change per-output reduction order).
Monitor/duplicates: llama #33707 SIGMOID->SCALE->HC_POST fusion (already essentially done in
`k_hc_combine_and_norm_injf32`), #32520/#33427 kv_rows vec + convert-only-used-rows (same family
as §12.1-1), magic-number accumulator seed (our IQ2 integer scale trick already covers much),
ExLlamaV3 residual INT8 GEMV (lossy vs Gate A), Selective Partial Sum Reuse 2612.22645 (HPPC
cache hardware), PolyQ 2607.14618 (new weights, KLD territory), DAC'26 accelerators (AMBER/FuseDot/
NVLLM/TernaInfer), CUDA 13.4 (Sep 2026) memory-pool IPC on WDDM/cuMemGetLocationInfo/green-context
graph nodes/cgroup limits (single-process no UVM/MPS), Intel AMX/NUMA blogs (no AMX/single CCD),
ROCm/ATOM/TurboQuant (ROCm/lossy KV), ORT #34450 WebGPU DP4A.

### 13.3 Systems / serving (V4.1 Flash Free)
1. **SGLang PR #48379 (4 Nov 2026) "qsa: copy only the context rows a prefill reads"**: marks per
   layer packed context rows referenced by any top-k entry and copies only those rows via masked
   UVA transfer; unread rows stay unwritten -> bit-identical (debug verifies row set). Fit:
   compute mask from `topk_arg` before `stage_kv_layer(qi, stage_end)` in engine_iq.cu and copy
   only selected host rows into staged KV. Est. 1-5% long cached-prefix prefill, more when PCIe
   staging dominates; effort S-M, exact by construction; validate Gate A + staged-row diff + A/B
   cached-prefix extend.
2. **SGLang PR #55246 (4 Dec 2026) Qwen4 SM120 sparse-GQA prefill, GDN 8-col tiles, QSA pool
   decode**: 16Q/2KV/head_dim256 sparse-GQA kernel one warp per query-row/KV head, m16n8k16 tiles,
   64-wide K/V slices, 16 warps/SM; reports bit-identical output to Triton sparse GQA at
   BLOCK_N=16; 8-column GDN value tiles reported bit-identical and ~24% faster for 4-8-token
   verify (~1% step). Fit: tile ideas for `k_qsa_gqa8_prefill_mixed_perm`/`_i8_perm` and GDN
   verify kernels; SM120 source port to sm86. Est. 1-4% long prefill; 0.5-1% decode; effort M-L;
   verify FP order vs our accumulation; Gate A + zero STACK.
3. **FrontierReplay arXiv:2611.26020 (19 Nov 2026)**: split-free exact prefix caching for hybrid
   models; logs short window of recurrent-layer inputs while prefill runs uncut, then cross-layer
   state-only replay kernel builds exact checkpoints at predictable structural boundaries
   (6-37x cheaper per token than recompute, no host sync); frontier-aware retention. Fit:
   HybridPrefixCache checkpoints at pf_chunk/exact end; add exact mid-chunk GDN/PLE-state
   checkpoints at turn/branch boundaries via state replay. Est. +1-4% end-to-end more prefix hits/
   fewer recomputes; effort L; parity exact (replay arithmetic must match).
4. **vLLM PR #54637 (merged 31 Aug 2026) GDN all-mode prefix caching**: clips prefill chunks to
   64-token grid; dense checkpoint retention; dual read/write state anchors; prev_last_scheduled_idx
   write-anchor tracking fixes stale SSM read after draft rejection across Mamba boundary. Fit:
   audit HybridPrefixCache 64-token save/restore, save_checkpoint, speculative rejection paths;
   ensure read/write anchors + PLE side-state backup consistent with DFlash. Est. correctness
   hardening + 0-2% avoided recompute; effort M; validate Gate A across draft rejection + restored
   prefix boundary.
5. **Myla arXiv:2612.13878 (8 Dec 2026)**: resource-constrained MoE inference treating CPU as
   first-class compute; hardware-guided expert-granular GPU residency; reuse-aware prefill chooses
   CPU execution vs streaming expert weights to GPU; decode keeps weights stationary; fused CPU
   kernels + layer-granular coordination. Fit: stage_cold_batch/CPU-share logic in engine_iq.cu
   (~4610-4835) and cpu_moe_iq.hpp; replace size-only CPU selection with token-reuse/PCIe cost
   model. Est. 2-8% cold prefill when PCIe-bound; decode largely unchanged; effort M; exact if
   expert math/order unchanged.
6. **Apto arXiv:2611.01859 (1 Nov 2026)**: self-adaptive CPU-GPU hybrid MoE on shared PCs;
   CPU/GPU claim experts from opposite ends of dual-ended queue, adapting split to contention
   without predicting; affinity-aware scheduling + cancellable tail racing. Fit: augment static
   cpu_share split/host doorbell for Windows desktop contention. Est. large under colocated load,
   0-3% standalone; effort M-L; parity deterministic expert results if accumulation order fixed;
   validate Gate A repeated under CPU load + schedule nondeterminism.
7. **ReplaySSM arXiv:2610.13778 (9 Oct 2026)**: represents SSM state as periodic checkpoint plus
   recent-input buffer, avoids most state writes, makes speculative rollback a buffer-pointer
   operation, enables output-only verification without intermediate states; lower-precision
   checkpoint variant rejected for Gate A. Fit: GDN decode/verify state updates + preconv_save/
   branch snapshots; exact high-precision checkpoint+buffer only. Est. 0-2% decode + simpler
   rollback/state traffic; effort M-L risk high; validate Gate A tokens/states; never quantized
   variant default.
8. **PageWeaver arXiv:2610.11201 (8 Oct 2026)**: KV-guided query unions for sparse attention;
   groups queries by selected-page affinity via bounded GPU search; ID-aware two-CTA kernel keeps
   each query's support/output ownership; 1.70x FP8 union-call speedup on H200, 3.3-7.7% online
   regrouping on selected 64K captures. Fit: group query IDs in `k_qsa_gqa8_prefill_mixed_perm`/
   `_i8_perm` around per-query top-k page sets + host-staged KV. Est. 1-4% long prefill; effort L;
   support-preserving but tile reduction order can change FP -> Gate A + exact top-k set check.
Monitor-only: llama #34959 (2-token QSA row-list unions approximate vs our exact top-k), #34386
(our conv handles arbitrary B), #33946 (layer-wise host-expert prefill exact but needs recurrent
replay); SGLang #50156 (PLE hugepages/stream-ordered side-state backup; Windows THP caveat),
#55251 (deterministic tie fallback); vLLM #72099 (ROCm); ORT v1.32.0 (format not IQ); KTransformers
#2085/#2302; MLX #1486; SlackTier 2611.13413; cuDNN Linear Attention 2611.36424; Flash-GDN2
2612.14177; Twindex 2611.25078; IndexerStage 2611.28625; MLIPS 2610.27438; AttnEx 2612.01233;
Multi-layer Indexer 2611.03768; Expert Tiering 2612.15161; Virtualizing KV 2612.21735; Recompute
or Restore 2611.15126; Async Attention 2612.13771; LumoTree 2609.23900; Tideway 2611.14848; Lease
2612.21489; Tail-Replay 2608.30310; PrefixChain 2611.40264; AutoCache 2612.03651; RankServe
2611.31869; InferGen 2612.18018.


## 14. Exhaustive 2026 sweeps round 4 / closure (2026-12-17)

- **Spec/KV/attention (Muse Ember Free)**: no new actionable exact-parity items on sm_86.
  Monitor-only new: Penumbra shadow-key mass certificates (arXiv:2612.23910, approximate sparse
  attention), Convoy group screening/rent-or-buy anchors (arXiv:2612.23940, sketch-router exact
  only; our QSA indexer exact INT8-TC has no sketch router), Evolving Sparsity (ACL 2026
  2026.acl-long.530, replaces indexer selection/lossy), BudgetDraft (arXiv:2606.00144, trained
  budget-robust drafter), Correctness Forensics for Batch Spec Decoding (EMNLP Findings 2026
  findings-emnlp.498, methodology only; single-stream Gate A covers invariants). Rechecked
  NAACL/COLING/AACL/ACL/EMNLP/COLM/AAAI/IJCAI/ICML/NeurIPS/ICLR/MLSys/OSDI/NSDI/ATC/EuroSys/SOSP/
  ASPLOS/ISCA/MICRO/HPCA/DAC/SIGMETRICS 2026, Jan-Dec 2026 arXiv including late Dec 2612.21-29,
  llama.cpp PRs through Dec, SGLang QSA SM90/120/HIP split-K PRs, vLLM SM120/PCP/Ascend/XPU PRs,
  TensorRT-LLM/NVIDIA/DeepSeek/MLX/omlx.
- **Kernel/systems (Muse Ember Free)**: **`NO_NEW_2026_PAPERS`**. Checked CUDA 13.4/13.5 archive
  (CCCLL 3.5 CUB DeviceBatchedTopK tie order differs; deterministic scan; `__sin2pif`; ACF PTX
  extension; 13.4 memory-pool IPC WDDM/cuMemGetLocationInfo/green-context graph nodes/cgroup
  limits not usable single-process no UVM/MPS), CUTLASS 4.4-4.9 (Ampere only SIMT GEMM + FA2; all
  grouped-GEMM/MoE advances Blackwell/Rubin TMA/TMEM/FP4), SC26 papers (DySpin/FastInfer/FluidGPU/
  MIST/DiffSpec/TIDE/BidKV/Triton backend — lossy, training, multi-GPU, wrong hw), HuggingFace 2026
  blogs (PocketServe, Inkling-2-Mini K_TILE widening generic), and re-verified prior venues/PRs.
- **V4.1 Flash Free systems/serving round 4**: failed with free-session quota/error ("OpenCode Go
  is active. Switch to an OpenCode Go model to keep going"); paid model NOT used per free-only rule.
  Backup systems/serving sweep launched on another free Muse Ember session.

**Closure status**: three free sessions now report either no new actionable items or
`NO_NEW_2026_PAPERS`; the 2026 literature sweep is effectively exhausted for this engine. Stop
further paper sweeps unless a new source/month appears or a specific implementation question needs
targeted reading.


## 15. Pending batch validated and committed (fix67, 2026-12-17)

Uncommitted batch from §1.2 (KV prefetch 512x1 B-loop, AVX-512 stile prefetch, Windows worker QoS,
wait-cpu backoff) passed:
- Gate A edge parity 6 lengths x16 on iq2s_abl, **0-diff PASS** (`parity_edge_fix67.log`).
- Long parity vs PolyStrata 3072/3072 **ALL_1TO1: True** (`parity_long_fix67.log`).
- Clean pair `fix67.log`: decode n8 **206.6/260.1 @26K**, **262.9/305.3 @55K** (improved from
  fix66 206.1/254.0 and 264.0/270.5); long n1024 decode **378.6/381.3/373.0 tok/s** (from
  371.3/376.5/365.4). PP 5400.4/5175.1/5391.8/5175.2 contention-limited (desktop ~0.85GiB VRAM;
  clean fix61 remains 5931-5974).
- `cuobjdump`: kv prefetch 36 regs STACK:0, wait_cpu 8 regs STACK:0, stage<4> 40 regs STACK:0.
- Ledgers updated (`SUMMARY.md` Wave 12, `experiments.tsv` exp026), receipts committed.
Next: continue ranked backlog with GPU available (parallel topk, two-chunk staging, cost split,
SpecMD/ClassLRU eviction, dense GEMV tier0, etc.).


## 16. Two-chunk decode staging pipeline implemented (fix68, 2026-12-17)

- `k_router_topk8_group_hybrid_iq` takes `stage_split` (env `QWEN4_STAGE_SPLIT`, default 8,
  clamped 0..PF_STAGE_CAP=32) and writes `d_expected_seq[2]=chunk0`, `[3]=chunk1` (4-uint
  allocation); `k_stage_uva_cold_iq<UNROLL>` takes `(cnt_ptr, s_begin)`; engine adds
  `ev_stage_half`, launches chunk0 then records half then launches chunk1/join on `stream_copy`.
  Compute stream waits half -> staged GU/DN for chunk0 (offset 0) while chunk1 stages -> waits
  join -> staged GU/DN for chunk1 (`d_gpu_cold_ids + S`, count ptr+3). Graph-safe, exact.
- A/B suffix verify_sync split8 vs split32: 27.14/27.20 vs 27.60/27.75 ms (~1.5-2% step).
- Validated: edge parity 6 lengths x16 0-diff, long parity 3072/3072 ALL_1TO1 True,
  `fix68.log` (desktop-loaded PP 5381.8/5138.4/5370.2/5155.2; decode n8 215.9/252.1 @26K,
  269.3/298.3 @55K). Committed with ledgers (`exp027`, SUMMARY Wave 13).


### 16.1 Post-fix68 notes (2026-12-17)
- GPU/CPU cold split sweep (`QWEN4_GPU_COLD_PCT`, 26K suffix, profile-decode): pct=50 best
  balanced (suffix verify_sync 27.28-27.69 ms, fill 31.2 ms); 60 ~27.58 ms suffix but fill
  worse 32.67 ms; 40 ~29.9 ms suffix; 35 ~30.1 ms suffix. Keep default 50.
- Dense s8tc GEMV `#pragma unroll 2` experiment (k_s8tc_packed_64r/16r_sk4/16r_sk8) compiled
  STACK:0 but showed no measured gain in pair benchmark (decode 205.1/255.3 @26K, 263.8/296.4
  @55K vs fix68 215.9/252.1, 269.3/298.3 under desktop contention); reverted to keep HEAD clean.
- HEAD after this batch: d67a080 (pending batch) + 6b2b2e4 (two-chunk staging). Server ready to
  restart via launcher with KV pool 2048.


## 17. Hit-rate-aware adapt swap throttling committed (fix72, 2026-12-18)

- Diagnosed from QWEN4_LOG_CACHE run (n=128): decode adapt swaps=192 every step even at 77-86%
  hit rate, competing with cold-expert staging PCIe (fill hit 47->86%, suffix 84% start).
- Added hit-rate-aware cap in maybe_adapt_vram_cache: if !from_prefill && vram_hits/tot_lookups
  >= 0.75, max_swaps=min(max_swaps,32); env QWEN4_ADAPT_HIT_THROTTLE=0 disables.
- A/B n=128 @26K: baseline 292.9/351.6 fill/suffix vs 297.3/379.3, 296.1/374.6 with throttle.
- fix72: decode n8 218.3/263.0 @26K and 277.8/311.1 @55K; long parity n1024 407.7/407.4/398.8;
  PP 5566.7/5310.3/5544.0/5325.7 (desktop loaded). Gate A edge+long parity PASS, IDs exact.
- Rejected experiments this session: dense GEMV #pragma unroll 2 (no gain), parallel topk
  (extra launches offset savings at 6.5K-13.7K groups; exact IDs but neutral/mixed -> reverted).


## 18. Windows RTX 3070 GDDR6 prefill 6.5k + decode 300 pass (2026-12-18)

Validated uncommitted batch on native Windows, RTX 3070 8 GB GDDR6 (`rtx3070-win-opt`):

- HC-up L2 streaming loads/stores in `k_hc_up_mix_q8_fused`; fused GDN conv1d+SiLU into
  `k_pf_gdn_wy_prep_iq` (raw FP16 qkvz, sequential register conv taps for v, exact BF16 rounding;
  new `k_pf_gdn_conv_commit_state_iq`; removed halo+separate conv launches and `d_wy_halo` scratch).
- QSA prefill: unified INT8-prefix/INT4-spill mixed kernel reads the prefill-only VRAM spill mirror
  (`PF_HI4_CAP=40960`) with corrected hi4 row indexing; 4-head/CTA `k_qsa_qkv_rope_store_kv_iq`
  (13 CTAs/token); fused q_gate+attn_o finalization in i8_perm/mixed kernels (skips splitkv stage2
  launch); GDN WY state packed `s_Kp[32][136]` fragment layout.
- Progressive per-layer prefill expert adaptation on the last prefill chunk: pinned mapped
  per-layer prompt-hit mirror (removed sync D2H), per-layer hot/cold slot swaps with default cap 48
  (`pf_prog_per_layer`), `k_prog_stage_copy_ops` D2D copy from prefill staging (`dim3(32, n)`,
  REG 32 / STACK:0), `ev_prog_adapt[l]` handoff so `stream_copy` prefetch does not overwrite stage
  buffers before copy completion; device tables synced once at prefill end; safe fallback to old
  post-prefill adapt when not staged. `QWEN4_BALANCED_CHUNK` and `QWEN4_PREFIX_CKPT_END` now default on.
- Progressive sweep receipts (`wave15_tune_cap24_gx32.log`, `wave15_tune_cap32_gx32.log`,
  `wave15_tune_cap40_gx32.log`, `wave15_tune_cap48_gx32.log`, `wave15_tune_cap48_gx32_rep2.log`):
  cap24 fill26K 6523.5 but first-turn decode 264.8 tok/s; cap32 line1 292.1; cap40 fill 6472.0
  and decode 310.4/301.3; cap48 gx32 fill 6528.4 and decode 312.9/303.4; repeats 6475-6515 fill
  and 308-313/302-303 decode. Defaults chosen: cap48, copy grid x=32.
- Final clean default pair (`wave15_pair.log`, no env overrides, pf-chunk 8192): fill 26K
  **6513.3 tok/s** (ttft 3.992 s), suffix 2048 fresh 4404.5 tok/s (0.465 s); fill 55K
  **6275.9 tok/s** (4.621 s), suffix 4370.7 tok/s (0.469 s). Decode n8 **311.2 / 323.2 tok/s**
  @26K fill/suffix and **308.0 / 330.4 tok/s** @55K. Confirm (`wave15_pair_confirm.log`):
  fill 6479.6/6243.3, decode 309.2/323.0/302.5/327.7. Exact IDs all lines: fill
  `271 727 1817 36040 74830 11 3136 20759`, suffix `427 303 7189 25 198 285 2702 1373`,
  55K prefix `1817 36040 74830 11 3136 20759 28 17`.
- Gate A modes parity on canonical prompts (`wave15_nospec.log`, `wave15_dflash2.log`,
  `wave15_hybrid.log`): nospec == dflash2 == hybrid 0-diff exact IDs. Edge parity 6 lengths
  (65,67,100,156,333,16501) x16 (`wave15_parity_edge.log`): 0-diff PASS. Long parity vs PolyStrata
  (`wave15_parity_long.log`, compare `wave15_parity_long_compare.log`): 3,072/3,072 tokens identical,
  `ALL_1TO1: True`; long n1024 decode **444.2 / 444.0 / 434.4 tok/s**, prefill 6326.3 / 6021.4 /
  5821.1 tok/s (ttft 4.434 / 4.816 / 7.730 s) at 28048 / 57048 / 102048 tokens.
- Resource check (`wave15_cuobjdump_key.txt`): all new/modified kernels STACK:0 --
  `k_prog_stage_copy_ops` 32r/0B, `k_pf_gdn_wy_prep_iq` 130r/33024B,
  `k_pf_gdn_conv_commit_state_iq` 16r/0B, `k_pf_gdn_wy_state_and_out_iq` 80r/31744B,
  `k_qsa_gqa8_prefill_mixed_perm` 56r/11360B, `k_qsa_gqa8_prefill_i8_perm` 56r/11552B,
  `k_qsa_qkv_rope_store_kv_iq` 35-37r/6336B, `k_hc_up_mix_q8_fused` 58-75r/13824B,
  `k_hc_down_silu_q8_inj_sk8` 34r/0B, `k_qsa_topk_512grp_iq` 39r/29900B. Unchanged pre-existing
  MoE s8tc stile template instances retain their baseline 8-32B epilogue stack.
- Rejected/reverted this pass: shared-expert dual N=1024 gate/up GEMM (non-bit-identical outputs,
  921,347/1,048,576 differ at M=2048 maxdiff 0.4375; Gate B violation); QSA sP width/carveout
  attempt (no gain); KV_POOL_SETS=0 keep-scratch (fill 6536 but suffix decode 221 tok/s); combined
  slab+phase-union allocation (cudaFree worsened 7->20 ms); per-op cudaMemcpyAsync D2D progressive
  adapt (slower than SM copy kernel); parallel QSA topk (61->78 ms); router topk sorted rewrite
  (neutral, restored HEAD kernel). Full BF16 KLD/accuracy eval unavailable locally; Gate B guarded
  by Gate A + known IDs + PolyStrata long parity.
