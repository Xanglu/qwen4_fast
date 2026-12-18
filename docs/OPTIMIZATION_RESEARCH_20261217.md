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
