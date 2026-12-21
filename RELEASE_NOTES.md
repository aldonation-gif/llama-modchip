# Release Notes - llama-modchip (v4.2.0)

> **Quick Links:** [Overview (`README.md`)](README.md) · [Multi-Node Cluster Guide (`docs/MULTI_NODE_CLUSTER.md`)](docs/MULTI_NODE_CLUSTER.md) · [LUT-VQ3-64 & MaxQ-v4 Quality Gate (`benchmarks/QUALITY_GATE_VQ3_64.md`)](benchmarks/QUALITY_GATE_VQ3_64.md) · [Technical Architecture (`ARCHITECTURE.md`)](ARCHITECTURE.md) · [Windows Port & Hybrid Pack (`windows/README.md`)](windows/README.md) · [Fractal-MoE Quality Gate (`benchmarks/FRACTAL_MOE_QUALITY_GATE.md`)](benchmarks/FRACTAL_MOE_QUALITY_GATE.md) · [`RouteCrack 2.0` Techniques (`speculative/ROUTECRACK_TECHNIQUES.md`)](speculative/ROUTECRACK_TECHNIQUES.md) · [Engineering FAQ (`FAQ.md`)](FAQ.md)

---

## Engine source in the repository — `llama.cpp @ d106dbe71` (`b13564`) + `llama-modchip v4.2.0` + AVX2/AVX-VNNI CPU optimizations

**Highlights:**
1. **Plain tree, kept also as patch layers:** the engine is the plain-file [`llama.cpp/`](llama.cpp/) tree (upstream `ggml-org/llama.cpp @ d106dbe71` / `b13564` with the `llama-modchip v4.2.0` code merged in), built as it is: [`scripts/build_zen5_llama.sh`](scripts/build_zen5_llama.sh), [`install.sh`](install.sh), [`windows/build_patched_engine.ps1`](windows/build_patched_engine.ps1), [`fedora/nemotron.sh`](fedora/nemotron.sh), [`apple-silicon/build-dsv4-engine.sh`](apple-silicon/build-dsv4-engine.sh) and [`flake.nix`](flake.nix) build that tree out of source (no clone, no `git apply`). The same tree is also kept as layers in [`patches/`](patches/fork/README.md), like llama-modchip: its `llama-modchip-v4.2.0.patch` and `modchip-rpc-cluster.patch` byte-identical to its release (on `0e66caddc` / `b13449`), `patches/fork/0000` the upstream bump to `b13564` merged with them, `patches/fork/0001`..`0005` this fork's own changes by area (CPU kernels, other `ggml`, model/graph, server/common/tools, tests: 53 files). [`scripts/fork_patches.py`](scripts/fork_patches.py) `check` rebuilds the tree from upstream and the patches and compares the hashes, `export` writes this fork's patches again after a change of the tree. A new llama-modchip release or upstream pin then only replaces its own layer, and the conflicts left are the places where both touch the same code. `install.sh` compiles this tree by default; the downloadable `v4.2.0` release binary (`--prebuilt`) is the upstream patch build without these optimizations. `build_zen5_llama.sh` keeps OpenMP on for Linux (libgomp barrier cost is the same as the ggml threadpool) and turns it off under MinGW/MSYS, where libgomp barriers block in the kernel (~40 us per graph node, 3x slower decode).
2. **Upstream `f35cbcac1` -> `d106dbe71` (`b13564`) and the llama-modchip docs after `v4.2.0`:** 64 upstream commits, most of them for the GPU backends (OpenCL/Adreno, CUDA, Vulkan, Metal). For this tree: the pre-tokenizer regex match outputs initialized, the GPT-4o/Tekken case splitting (not used by `Qwen4`), `mtmd` image embeddings handed straight to the batch, the exact GELU without the `1 + erf` cancellation, the MoE cache warmup at load (`LLAMA_MOE_CACHE_WARMUP=0` turns it off), the KV cache recreated when auto flash attention resolves to disabled, the `Quark` model and the `NemoChonk` recurrent rollback. Merge choices: the Metal `TQ1_0` matmul now comes from upstream (`VQ3_64` stays off Metal); `inkling2` shares its one SWA input like upstream and keeps the CPU mix views. From llama-modchip: the README TL;DR and limits, the opt-in security models doc and the Darwin reverse-engineering Colab notebook. The llama-modchip `test-moe-cache-cpu` hit/miss checks start from an empty cache, so the test turns the warmup off. `Qwen4-35B-A3B` `UD-IQ4-KS1L`: the same greedy text as the previous engine on the 9K-token prompt (4 interleaved runs) and on the 600-token code prompt with 256 generated tokens (4 runs); `GSQ-RCO-Q3_K-L` with KV `q4_0` the same text as before. Three CPU fixes found by running `test-backend-ops` against the CPU reference path (all three bugs predate this merge): the `MODCHIP_IM2COL_ROWS` row split of `IM2COL` (taken when there are fewer input channels than threads) wrote F32 values into an F16/BF16 output, past its end; vision encoders take it for the RGB patch convolution, so `Qwen4-35B-A3B` with its `mmproj` described a test image (rectangle, circle, bar) as vertical stripes, and now describes it correctly (this one came with the `f35cbcac1` merge, when upstream made `IM2COL` one template for all output types; engines built before it give the same correct answer). The multi-column `MUL_MAT`/`MUL_MAT_ID` kernels and the BF16-weight tinyBLAS path wrote F32 rows into a BF16 output (new upstream test cases); they now run only for an F32 output. The `GATED_DELTA_NET` scratch was sized for `MIN(threads, heads)` while the kernels check it for all threads (an assert with fewer heads than threads, e.g. the `GDN_PROLOGUE` cases); it is sized for all threads again, as upstream does. None of them changes the `Qwen4` text output (same hashes before and after); `test-backend-ops` on the CPU: 29749/29749. Speed not compared (these runs were on battery). `test-llama-archs` 166/166, `test-quantize-fns`, `test-moe-cache-cpu` and `test-batch-alloc` pass.
3. **`llama-modchip v4.2.0` merged** (with its multi-node RPC cluster patch), all of it, also the parts not used on this host: the CPU-RAM MoE cache for models streamed from disk (`--moe-cache-cpu-mib`, `O_DIRECT`, `classlru`/`tinylfu`/`lru`, prefill bypass), the `SF1Bit` EOS/EOM/control token pins in the Stage-2 exact scoring (after this tree's LUT Stage 1; `MODCHIP_SF1BIT_PIN=0` turns them off), `--sf1bit-lmhead` as a context parameter, the `DFlash`/`DSpark` draft heads without `SF1Bit`, the hardened RPC cluster (`GGML_RPC=ON`, `./modchip cluster`, PSK auth, `GGML_SCHED_MAX_BACKENDS 32`), the Linux cgroup memory limit in the CPU backend, the non-temporal stream state restored around `MUL_MAT_ID` and reset after each node, the `SealKV` attention with an external mask, `llama-bench`/`common` options, and the docs and scripts. Kept from this tree where both changed the same code: the tiled FlashAttention (int8 paths, fused softmax; llama-modchip's and upstream's `-inf`-safe mask add and the tile-row bounds were merged into it) and the F32 GatedDeltaNet kernel (upstream's BF16 GDN reference path is added for BF16 inputs, and the CPU backend accepts them again). The upstream `test-backend-ops` split now carries the llama-modchip cases (`FRACTAL_64`/`VQ3_64`, shared-before-`MUL_MAT_ID`). `Qwen4-35B-A3B` `UD-IQ4-KS1L` and `GSQ-RCO-Q3_K-L` (KV `q4_0`): the same greedy text as the installed engines on the 9K-token prompt and on a 600-token code prompt with 256 generated tokens; summed graph compute time equal to the upstream-merge build and to production (`22.45` / `22.42` / `22.50 s`); decode `11.43` vs `11.39 t/s` of the upstream-merge build (production `11.63`: the draft context sharing the compute buffers of its target, from upstream, costs about 1.5%; `LLAMA_SHARE_COMPUTE_BUFFERS=0` gives `11.67 t/s` and the 0.5 GB back).
4. **Upstream `84bfd4ac4` -> `f35cbcac1` (`b13500`):** 232 upstream commits, among them the server disk prompt cache (`--cache-disk DIR`: the prompts dropped from the RAM cache and, at a clean exit, the cached and idle-slot prompts are saved there and read back after a restart; it works together with the HARP prompt index: `Qwen4-35B-A3B`, a 9.1K-token conversation continued after a restart reads 25 tokens instead of 9156, `4.4` instead of `158 s`, same text, 455 MiB on disk), the shared compute buffers of a draft context and its target (with the MTP head: private memory `7256` -> `6734 MB`), the pre-tokenizer regex engine that replaces `std::regex` (here as fast as before: 41K tokens in 40-43 ms), the memoryless `qwen4exp` graph used by DFlash drafts, the `qwen4exp` attention output gate applied to the strided gate view (one copy less per attention layer), Hadamard-folded weights for `qwen4exp`, `PTQ1_0` (type 143), BF16 `SSM_CONV` and the creation of the memory in the model classes. Kept from this tree where both changed the same code: the tiled and row-path FlashAttention (upstream's quantized/asymmetric tiled path is not taken) and the GDN kernels (F32 q/k/v; upstream's BF16 GDN path came in with the `llama-modchip v4.2.0` merge, see above). `Qwen4-35B-A3B` `UD-IQ4-KS1L`, 9K-token prompt + 64 tokens: same text as before, prefill `61.4` / `62.0` vs `60.8` / `62.1 t/s`.
5. **Upstream `3a4d30417` -> `84bfd4ac4` (`b13268`):** 120 upstream commits, among them the direct depthwise conv for the `qwen4exp` PLE conv (BF16 kernels on the CPU, f32 activations instead of an im2col + bf16 `mul_mat`), the `qwen4exp` QSA selection through K/V row lists (`ggml_flash_attn_ext_rows`), the hyper-connection norm kept on the layer's device, the scheduler grown in place, the server service mode and `/models/unload?wait=1`, the Responses tool-call completion fix and jinja tuple literals and indent filter. On CPU hosts without AVX-512 the QSA selection stays on the `n_kv` mask that the CPU flash attention reads row by row (`MODCHIP_QSA_MASK`: `0` = the upstream row lists, `2` = the mask on every CPU host): with the row lists the prefill of a 4K-token prompt went from `51.5` to `37.9 t/s` on the i7-1255U. `Qwen4-35B-A3B` `UD-IQ4_XS` against the previous tree: prefill of a 9084-token prompt with MTP + ngram drafts unchanged (`51.9`/`55.8`/`58.5` -> `52.9`/`54.9`/`56.2 t/s`, interleaved runs of the two release builds); KLD vs BF16 `0.0921` -> `0.0924` and `0.0658` -> `0.0653` on two eval sets, within noise; the BF16 model's own perplexity is slightly lower with the direct PLE conv.
6. **`llama-modchip v4.0.0` / `v4.0.1` / `v4.1.0` and upstream `56354d960` -> `3a4d30417` (`b13148`):** 107 upstream commits (among them BF16 `DSV4` `hc_pre`/`hc_post`, the MoE cache looked up and filled within the graph, `deepseek41` prompt processing, a separate host weight copy for each split, `MUL_MAT` chunks padded to the rows of one vec-dot call, the GroveMoE adjugate expert ids taken after the weights, UI work) and the v3.5 -> v4.1 modchip changes: `--sparse-relu2` (ReLU / ReLU^2 FFNs without a gate only, off by default; `Qwen4` and `Inkling-2` do not use it), `--nt-stream-max-b` (`LLAMA_NT_STREAM_MAX_B`, default `1`: weights are streamed with non-temporal hints only for single-token matmuls, before up to 4 tokens, 8 for `MUL_MAT_ID`; on the i7-1255U the 2-6 token MTP verify batches decode at the same speed with `1` and `8`), the `SF1Bit-OCB` LM head, the page-cache release after a repack (Linux only), the opt-in `MODCHIP_SLIM_TRUNK` (requantizes weights at load: off, not bit-identical) and the per-layer `expert_count`. The v4.1 fused KDA replay is AVX-512 only, so this tree keeps its AVX2 row-split GDN replay. Merge choices: the dynamic P+E `MUL_MAT` chunk is padded like the even split, the fused `DSV4_HC_POST` + `RMS_NORM` + `MUL` calls the F32 instance of the new `hc_post` template, and the `Inkling-2` relative bias keeps its fused CPU op (the unfused path takes the upstream node order). The build scripts pin the prebuilt UI of `b13129`, the newest one in the HF bucket (6 small UI commits after it). Same greedy text as the previous tree on `Qwen4-35B-A3B` with MTP (300- and 4K-token prompts, 15 server runs) and the same speed within noise (interleaved runs: decode `9.29` / `9.76 t/s`, prefill `45.3` / `45.7 t/s` on the 300-token prompt; `11.29` / `11.36-11.41 t/s` and `54.1` / `51.6-54.2 t/s` at 4K).
7. **`llama-modchip v3.4.0` / `v3.5.0` and upstream `489b7443e` → `56354d960` (`b13041`):** the v3.3 → v3.4 modchip changes (pure-CPU `qwen4exp` `--loop-adapter` with the hybrid-idx loop-pass memories, the PR #33873 QSA bypass, the `ggml_gallocr_needs_realloc` leaf check, `--mtp-vocab-trim`, the multi-slot SealKV fix) applied to this tree, then 28 upstream commits (named tools for the Anthropic API in the server, the media marker fix, `qwen4exp` control vectors, pipelined direct I/O in the MoE cache, native `F8_E4M3` on Metal, CUDA / HIP / Vulkan / SYCL / Hexagon work, UI). The `qwen4exp` MTP draft head uses a `d2t` draft vocabulary when the model has one, then an explicit `--mtp-vocab-trim N` (`0` = full head), else the default 98,304-token draft vocabulary of this tree. The build scripts pin the prebuilt UI of `b13034` (no UI change after it). Same output as the previous tree on `Inkling-2-Mini` and on `Qwen4-35B-A3B` with MTP; without MTP v3.4 picks the output row before the last attention layer's `wo` projection, so the first generated token's probabilities move by up to `0.018` logprob (same token, the following tokens identical). Same-session A/B against the previous tree on `Qwen4-35B-A3B` (295-token prompt, medians of 8): decode without MTP `9.18` → `9.41 t/s`, with MTP `13.05` → `13.17 t/s`, prefill `56.8` → `58.2 t/s` (MTP server) and `60.4` → `60.8 t/s`. Then the v3.4 → v3.5 modchip changes: `--sf1bit-lmhead off|mtp|both|Km:Kt` (`LLAMA_MODCHIP_SF1BIT`, default `off`; the 1-bit sign-screened LM head, here with unaligned loads in place of its aligned AVX loads and also applied to the trimmed-vocabulary `qwen4exp` MTP head; on the i7-1255U `mtp` gives no gain, `13.2` vs `13.3 t/s` with MTP), the `RouteCrack 2.0` arbiter and stem updates and the cached `MUL_MAT_ID` ids fix (skipped expert slots zeroed); upstream #33802 (detokenized length without int32 overflow), #33884 (jinja `value_compare` honours the operator) and #34101 (context checkpoints thinned to the newest one of every min-step span); `MODCHIP_IDX_TYPE=<type>` sets the type of the indexer key cache (default: the K cache type). Greedy text identical to the previous tree with MTP.
8. **Upstream rebase `017c3a785` → `489b7443e`:** brings the upstream recurrent-state replay for speculative rollback (`ggml_gated_delta_net_ext`: the GDN op replays the kept pending tokens, no per-token state snapshots), the in-place recurrent state read, per-tensor weight/input scales for `mul_mat`, the FlashAttention attention bias and the `mtmd` `no_realloc` change.
9. **CPU decode/prefill optimizations for AVX2 / AVX-VNNI hosts without AVX-512** (tuned on an Intel Core i7-1255U, `Qwen4-35B-A3B` `UD-IQ4_XS`), each behind a `MODCHIP_*` switch (`=0` off; unset/`1` on for AVX2 hosts without AVX-512; `=2` on everywhere):
   - **GatedDeltaNet:** state split per (head, 32-row block) taken dynamically, the two passes of consecutive tokens fused, dynamic blocks in decode, a denormal-safe path that keeps the float arithmetic exact, and the new state written straight into the recurrent cache row (the `GATED_DELTA_NET` + `CPY` pair is one op, `MODCHIP_GDN_STATE_DST`).
   - **Short convolution:** `SSM_CONV` + `SILU` fused (blocks of 16 tokens), computed from the token-major input both for the `CONCAT` window and for the speculative replay window (the replay window is built as `CONCAT(TRANSPOSE(window), TRANSPOSE(x))`, so the conv reads `x` in place, and the history row is stored from the window and `x` with two `CPY` instead of a column copy; `MODCHIP_CONV_CONCAT_FUSE`), a small-`T` path, multi-threaded `IM2COL` and a fused depthwise conv for the PLE.
   - **Matmul:** AVX-VNNI panel GEMM for `q4_K`/`q5_K`/`q6_K`/`iq4_xs` (8 and 16 rows), q8_0 `1xK` decode kernel, rows-first chunking and few-column chunking, activations packed once per matmul, bf16 matmul with activations rounded once, dynamic row groups in the tiled MoE experts, and a q8 cache for the prefill activations: an F32 `src1` larger than a q8 cache slot (64 KB) is quantized and panel-packed into one of 4 threadpool slots, kept until a node writes into it, so later matmuls on the same input skip both (`MODCHIP_MM_Q8_LARGE`; the Q/gate/R/sink projections of an `Inkling` layer read one input: 352 -> ~150 quantizations per 455-token ubatch); `quantize_row_q8_0` computes the scales of 8 blocks with one `divps` pair and one `cvtps_ph` instead of two scalar divisions per block (`MODCHIP_Q8_0_DIV8`: E-core 0.48 -> 0.32 ns/float, same bytes); tinyBLAS f32/f16/bf16 (AVX2) runs the tiles of a job over K in chunks of 512 when k >= 1024, so the A rows of a chunk stay in L1 across the tiles (`MODCHIP_SGEMM_KBLK`: Inkling router logits 69.9 -> 64.4 ms per 455-token prompt, same values); the AVX2 q8_0-style panels (`q8_0`, `iq4_nl`, `mxfp4`; dense and MoE) do the 1–2 columns left over by the 16-row x 3-column micro-kernel on both 8-row weight packs in one pass, each block sum split over two dpbusd chains and added in int32, instead of two 8-row strips that waited on one or two chains (`MODCHIP_PANEL_TAIL16`: `Inkling-2-Mini` chat prompt (69 + 257 + 4-token ubatches) 50–85 ms less per ~7.9 s prompt, same values). The i-quants with grids get kernels of their own: 1xN kernels (2–4 columns) for `iq3_s`/`iq3_xxs`/`iq2_xs`/`iq2_s`, bit-identical to the `vec_dot` (`MODCHIP_IQ3_MULTI`), and AVX-VNNI panels for `iq3_s`/`iq3_xxs`/`iq2_xxs`/`iq2_xs`/`iq2_s`/`iq1_m` that unpack the grid entries to biased int8 once per 8 rows and 256 values, then run the K-quant panel kernel (`MODCHIP_IQ_PANEL`, `MODCHIP_IQ_PANEL_MIN`); the grid lookups use 64-bit lane extracts instead of a store and reload of the indices (`MODCHIP_IQ3_GRID`), and `vpgatherdd` on the P-cores of a hybrid CPU, where it is faster, chosen per thread at each `MUL_MAT_ID` task from the processor's efficiency class (`MODCHIP_IQ_PGATHER`, Windows). Same values in every mode. On ISTA's `GSQ-RCO IQ3_S` of `Qwen4-35B-A3B` the 8K prefill matches `UD-IQ4_XS` (`~53` vs `51–54 t/s`), while decode with MTP stays 9% behind (`11.9` vs `13.0 t/s`): on the E-cores the grid lookups make the IQ3 experts compute bound (`152` vs `96 ms` per verify graph), whereas `IQ4_XS` is bound by memory bandwidth. An F32 weight whose values are all bf16 (in `Qwen4-35B-A3B` the 41 MoE routers `ffn_gate_inp`, 86 MB) is also kept as bf16, and matmuls with 1–8 columns read that copy, each dot in the order of the path it replaces (the 4 chains of `ggml_vec_dot_f32`, or one chain per output of the tinyBLAS f32 tiles): half the bytes (`MODCHIP_F32W_BF16`; `3` runs the stock path and compares every value: 0 differences over 1.1M values). At 4K tokens of context the router matmuls of a one-token decode step go from `3.5` to `1.9–2.0 ms` (two runs each), for 43 MB of RAM; same greedy text at 4K and 35K. The MTP draft head of `Qwen4-35B-A3B` now uses the 1-bit sign screen of `--sf1bit-lmhead` by default (K 128, `MODCHIP_MTP_DRAFT_SF1BIT`; the target still verifies every draft with its full head, so the output does not change), and the screen of one-token calls reads the sign bits as nibbles that index 16-entry tables of partial sums with `vpshufb` (`MODCHIP_SF1BIT_LUT`; the row sums are the same integers, `3` compares every one: 0 differences over 9.8M rows). The draft head goes from `5.7` to `1.1 ms` and a draft step from `11.5-13.5` to `8.7-9.7 ms`; with the same drafts and the same accepted tokens, 4K decode went from `8.34` to `8.71 t/s` (three interleaved pairs, all faster). The K-quant panels (`q4_K`/`q5_K`/`iq4_xs`, dense and MoE experts) take batches from 2 activation columns instead of 5, `q6_K` from 2 when K <= 1024 and from 5 otherwise instead of 9, as measured at the sustained 15 W limit of the i7-1255U (2-4 columns: -10..-38%, experts -15..-30%; `MODCHIP_KQUANT_PANEL_MIN`: `1` = the old thresholds, `2`-`64` = that value; `MODCHIP_KQUANT_PANEL_MIN_ID` for the experts only), the dense panels walk the rows of a chunk in blocks of 96 so a block stays in L2 while the panel walks K (`MODCHIP_PANEL_ROWBLK`, `0` = whole chunk; same values), and rows-first chunking applies only to batches of more than 64 columns: `Qwen4-35B-A3B` MTP decode `18.1` -> `20.0 t/s`, KLD unchanged within noise (0.0862 vs 0.0856). The 1-bit draft head no longer takes a q8 activation cache slot: it quantizes its input into its own buffer, so the slot stayed unfilled and the next matmul on the same input (the special-token head) read stale values; with a `q8_0` MTP-head attention the drafts collapsed (accepted drafts on the same text: 66, fixed: 98). In prefill the experts of a type with a panel stay on the flat panel path at any row count, instead of the per-expert tiled path from 256 rows up (`MODCHIP_MMID_PANEL_BIG`): with real routing at ubatch 2048, 11 of 256 experts get 29% of the rows, and the expert matmuls go from `222` to `~295` GMAC/s; `Qwen4-35B-A3B` prefill of a 9084-token prompt at `-ub 2048` `58.6` -> `68.3 t/s` (`-ub 512`: `66.5`, unchanged); KLD within noise (0.0856 -> 0.0870 and 0.0667 -> 0.0670 on two eval sets). The `iq4_xs` / `q4_K` / `q5_K` packs of the 16-row panel transpose the 4-bit codes of 8 rows with one 4x4 dword transpose and expand them after, instead of expanding 4 rows to bytes and transposing two 128-bit halves (`MODCHIP_KQ_PACK_T`; same packed bytes over 60,000 random packs): single-core `iq4_xs` panel -4% on an E-core, `iq4_xs` expert matmuls -1.5% in the server, total prefill unchanged within noise. `q3_K` and `q2_K` get 2-, 3-, 4- and 8-column kernels (bit-identical to `vec_dot`; the `q3_K` signs cost one `maddubs` per 32 values) and 16-row AVX-VNNI panels with transposed packs and the sub-block scales applied as int16 with `vpdpwssd` (bit-identical to the float version), `q2_0` a rewritten 1xK kernel (now bit-identical to `vec_dot`) and a plain and a prepacked panel; all three take the panel from 2 columns, and a single `q2_K` column goes through its 1xK kernel (-7%). The 1xK K-quant kernels (`q2_K` .. `q6_K`) are inlined with the column count known at compile time instead of called with stack accumulators (`q4_K` 1x2 2.5x faster where no panel applies). E-core time per row and column at K 2048, one column / panel at 2 / panel at 64 columns: `q3_K` `195` / `123` / `50.1 ns`, `q2_K` `113` / `94.5` / `55.6 ns`, `q2_0` `227` / `151` / `55.2 ns` (`iq4_xs`: `175` / `93` / `48.2 ns`). The ISTA `Qwen4-35B-A3B-GSQ-RCO-Q3_K` (3.5 bpw, mostly `q3_K`/`q2_K` experts) then reads a 9K-token prompt at `61.1 t/s` (`UD-IQ4-KS1L`: `59.7`) and decodes at `12.3 t/s` with MTP (`13.3`) in 3.9 GB less RAM; the decode gap comes from its `q8_0` dense weights, not from the kernels. In `qwen4exp` the hyper-connection "up" matmul (256 inputs rounded with one 8-bit scale, then a gate on every element of the block input) can take two-level activations: what the rounding keeps and the rest go through the same matmul along the token axis and the results are added (`MODCHIP_HC_UP_ACT2=1`, off by default: it changes the output and costs prefill time; KLD against BF16 `0.1538` -> `0.1447`, pass time `81.6` -> `88.9 s`, set 1, 3 chunks, f16 KV). The cheaper fix of the same error, adopted in `UD-IQ4-KS1L`, is that weight in `q8_0`.
   - **`iq2_k`/`iq2_ks`/`iq2_kl`, `iq3_k`/`iq3_ks`, `iq4_k`/`iq4_ks`, `iq5_k`/`iq5_ks`, `iq6_k` weight types** with the block layouts of [`ik_llama.cpp`](https://github.com/ikawrakow/ik_llama.cpp) (MIT): quantizers with imatrix, `vec_dot`, AVX-VNNI panels for dense and MoE matmuls, `llama-quantize` names and per-tensor `--tensor-type` use. The type numbers (46–55) belong to this tree: such a GGUF loads only here. On the i7-1255U `iq4_ks` experts run the prefill at the speed of `iq4_xs`; in decode `iq4_ks` is about 1% slower as a whole model. `Qwen4-35B-A3B` with the QKV gate, the attention queries and the output head in `iq4_ks` (codes refined on activations) and the hyper-connection up projections in `q8_0`, against `UD-IQ4_XS` on the same engine: prefill of 9084 tokens `+2%`, MTP decode about `+3%` (three interleaved series: `+4.2%`, `+10.9%`, `+1.8%`), KLD vs BF16 `0.0378` -> `0.0369` on code and `0.0676` -> `0.0674` on mixed text, perplexity on mixed text `+0.7%`. Models without these types take the same paths as before (same KLD to the last digit).
   - **Fusions:** MoE weighted expert sum (also when the graph allocator puts its output on the memory of the expert outputs or of the router weights: the sums go to the work buffer and are copied after a barrier, `MODCHIP_MOE_SUM_SCRATCH`; on `Inkling-2-Mini` this happened in 24 of 48 layers, `MUL` + `ADD` op time `~172` -> `~87 ms` per 455-token ubatch), `DSV4_HC_POST` + `RMS_NORM` + `MUL`, gate `MUL` + `ADD`, `TOP_K` + `TOP_K_MASK` of the indexer.
   - **Graph:** nodes with zero elements are skipped by the CPU backend (no op call, no barrier; `MODCHIP_SKIP_EMPTY=0` turns it off).
   - **Tools:** `llama-imatrix` checks the op of a node before it reads the node's first source: some nodes of the `qwen4exp` graph have none, and it crashed on `Qwen4-35B-A3B` (BF16 and `UD-IQ4_XS`). The BF16 imatrix (16 chunks of 4096 tokens) now covers 634 weights, `output` and the PLE and hyper-connection projections included. `MODCHIP_MM_EXACT_ACT=<regex>` (a diagnostic, slow, off unless set) computes the `MUL_MAT` / `MUL_MAT_ID` of the quantized weights whose name the regex finds with the F32 activations as they are, against the rows dequantized by `to_float`, so no activation is rounded to 8 bits and every output value is one `ggml_vec_dot_f32`, the same however the tokens are grouped; `MODCHIP_MM_EXACT_ACT_SIM=native|<bits>:<block>[:<outliers>]` (for the weights `MODCHIP_MM_EXACT_ACT_SIM_RE` names) rounds the activations on that path as a scheme would, to score it before its kernel exists, and `MODCHIP_MM_EXACT_ACT_LOG=1` lists each quantized weight with what was done with it. On `Qwen4-35B-A3B` the 8-bit activations are the whole batch dependence of the output (`-ub 256` vs `-ub 512` KLD `0.061` -> `0.000000` with exact activations) and 7.7% of the KLD against BF16 (`0.1538` -> `0.1420`), nearly all of it in the hyper-connection "up" matmul. `llama-imatrix` with `MODCHIP_IMATRIX_DUMP=<dir>` also appends the f32 input rows of the weights whose name matches `MODCHIP_IMATRIX_DUMP_RE` to `<dir>/<name>.x` (and the expert ids of `MUL_MAT_ID` to `<name>.ids`), for quantizers that need the inputs and not only their squares (GPTQ-style refinement of the codes with the scales fixed, used for the `Qwen4-35B-A3B` mixes).
   - **Attention / indexer:** GQA FlashAttention for 2–8 token batches, dead KV columns skipped in the tiled FA, one-head tail tasks, blocked `LIGHTNING_INDEXER`; in the tiled FA, QK and PV on the valid rows of the last query tile only (`MODCHIP_FA_TILE_ROWS`) and scale + mask + row max in one pass with a vectorized max, then the exponentials of 4 rows at a time (`MODCHIP_FA_FUSED_SOFTMAX`); in the GQA decode FA, the `q8_0` V rows of a block of columns accumulated with the accumulators in registers (`MODCHIP_FA_DEC_VBLOCK`), each group of 8 int8 loaded by its own `vpmovsxbd` and the scales broadcast from memory instead of a 16-byte load + `psrldq` (`MODCHIP_FA_DEC_VLOAD`: `Inkling-2-Mini` decode FA at ~2K tokens of context `12.1` -> `11.6 ms` per token, same values) and the tasks numbered with the KV head fastest, so the short last KV chunk ends the dynamic schedule (`MODCHIP_FA_DEC_ORDER`: `Inkling-2-Mini` decode FA at ~1.2K tokens of context `11.1–11.4` -> `10.0–10.2 ms` per token). In the tiled FA softmax the masked (`-inf`) lanes give 0 directly instead of sending the whole vector to the slow path of `ggml_v_expf`, whose underflow to 0 cost a microcode assist per vector, and the sums of 4 rows end in one shuffle tree (`MODCHIP_FA_EXP_NINF`; the GQA decode FA exponentiates its masked lanes on 0 instead of the clamp value, so no denormal is formed). The online-softmax rescale factors and the sink factors of all rows of a tile (and of all heads of a decode block) come from one vector `expf` computed in double with one final rounding, which falls back to the library `expf` near a rounding midpoint: the same floats as the mingw-w64/msvcrt `expf` on every input of [-104, 0] (`MODCHIP_FA_EXACT_EXP`, on by default only with that C runtime; `Inkling-2-Mini` prefill FA `475–484` -> `410–440 ms` per 455-token prompt, decode FA at ~2.1K tokens of context `12.1–13.0` -> `11.7–11.9 ms` per token). The Hadamard rotations of a quantized KV cache (the FWHT behind the hinted `mul_mat`) run the stages inside each block of 8 values in one register and keep a row of 64 in registers on AVX2 hosts, instead of scalar passes over memory for the first three stages (`MODCHIP_FWHT_AVX2`: `Inkling-2-Mini` 192 rotations per 455-token prompt `81–88` -> `43–46 ms`, same values). In the `qwen4exp` QSA layers the prefill FA reads, for each query row, only the KV cells its mask keeps (the indexer selects at most 2051 cells) instead of every 64-cell tile of the context, once the last row of the ubatch sees at most 60% of the cells (`MODCHIP_FA_QSA_ROWS`; `2` runs both kernels and compares every row bit for bit): the FA time per 512-token ubatch stays at ~1.3 s instead of growing with the context (6.0 s at 18K tokens), so the prefill of an 18K-token prompt goes from `42.8` to `53.4 t/s`, 35K from `37.8` to `51.6 t/s` and a 98K-token prompt from `28.5` to `53.1 t/s` (`3454` -> `1852 s`, measured with the indexer changes below in both runs); the 4K prefill does not change. Same values (0 different floats over 308 FA calls in check mode, same greedy text). In the `qwen4exp` indexer the pooled keys are read from the KV cache by the indexer itself, each `q8_0` row converted once per block of keys when a token first needs it, instead of a `GET_ROWS` into an F32 copy of all of them (`MODCHIP_LI_LAZY`: decode at 35K tokens of context, `GET_ROWS` + indexer per verify step `6.9` -> `3.7 ms`); the indexer takes the row indices of the skipped `GET_ROWS` as a source, so the graph allocator keeps their memory until it runs (before, a 9084-token prompt could abort on the `GET_ROWS` row assert); the blocked indexer scores 2 tokens x 4 keys per step with the 8 dot reductions and the head sums in vector registers (`MODCHIP_LI_TILE`) and its key blocks go to the threads from a shared counter, so the P-cores take more of them (`MODCHIP_LI_DYN`); the fused top-k mask finds its threshold, the k-th largest score, among the scores above a bound taken from every 8th score instead of with `nth_element` over the whole row (`MODCHIP_TOPK_SEL`: `124` -> `19 us` per 24.6K-score row). At 35K tokens the indexer of a prefill ubatch goes from `364` to `295–330 ms` and the top-k from `88–95` to `53–67 ms` (two runs); same values (same perplexity per chunk, same greedy text at 4K and 35K). For batches of at most 8 tokens (the decode and MTP steps) the indexer takes blocks of up to 64 keys instead of 16, so its threads take the shared counter a quarter as often (`MODCHIP_LI_DEC_BLOCK`: at 35K tokens of context the indexer of a one-token decode step `2.61–2.75` -> `2.47–2.49 ms`, two runs each; same greedy text at 4K and 35K). With 10 threads it then reads the `q8_0` keys at ~20 GB/s (`0.17 ms` per layer for 24.6K keys in a standalone run), close to the memory bandwidth. The `qwen4exp` QSA row path and the lightning indexer of a prefill ubatch also run in int8 on the `q8_0` cache rows as they are stored (AVX-VNNI, one `vpdpbusd` per 32 products): the Q·K products with the queries rounded to 8 bits (`MODCHIP_FA_QSA_QK8`), the P·V sums with 14-bit weights (`MODCHIP_FA_QSA_PV8`), rounded per class of cells of the same binary size and added exactly, so that the result does not depend on where the cells are in the cache (with `MODCHIP_FA_QSA_PV8_1P` the classes 5 or more binary orders under the row's largest use one 7-bit weight), and the indexer scores (`MODCHIP_LI_I8`). Unlike the other switches these change the output, by no more than a change of `-ub` does (KLD between the two outputs `0.031`, against `0.034` between `-ub 512` and `-ub 256`): KLD against BF16 on two eval sets (4K-token chunks, `-ub 512`) `0.0944` -> `0.0922` and `0.0650` -> `0.0645`, both within the error. `Qwen4-35B-A3B` prefill of an 8K-token prompt `59.2` -> `62.1 t/s` (median of three interleaved rounds), within noise at 2K; with the first version of the P·V sums `+9.0%` at 35K (`55.7` -> `60.7 t/s`) and `+10.6%` at 98K (`53.4` -> `59.1 t/s`). Batches of 9–63 query rows (the verify of the n-gram drafts: up to 8 rows take the GQA decode FA, 64 and more the tiled FA) went to the per-head `one_chunk` path, which converts K and V again for every row and head; with the `kq_mask_qsa` masks they now take the same row path once the last row sees at most 60% of the cells (`MODCHIP_FA_QSA_MID`). After a 9K-token prompt the FA of a verify graph goes from `684–742` to `81–86 ms` and the decode with MTP + n-gram drafts from `14.8` to `20.9 t/s`, same greedy text, prefill unchanged (`62.7` / `63.0 t/s`); in a synthetic check the error against f32 is the same as on the old path (`7.46e-3` / `7.38e-3`). The int8 paths of the GQA decode FA (K and V rows) and of the QSA row path (`MODCHIP_FA_QSA_QK8`, `MODCHIP_FA_QSA_PV8`) also take `q4_0` and `nvfp4` K/V rows, and `nvfp4` is a KV cache type (`-ctk nvfp4 -ctv nvfp4`, the KV format `Qwen4` was trained with; with `MODCHIP_IDX_TYPE=q8_0`, and for `nvfp4` `LLAMA_ATTN_ROT_DISABLE=1`). The `q4_0` nibbles are the unsigned VNNI operand as they are, with 8 times the query sum taken off; `q4_0` scales can be negative, so P·V takes their absolute value and flips the nibbles; the `nvfp4` values become 2 x E2M1 + 12 once per row, with the sums kept per 16 values for their scales. Against f32 K/V of the same values the error is that of `q8_0` (`7.4e-3`, the int8 rounding of the queries). With the ISTA `Q3_K` model, 12 chunks of 4K tokens: KLD code / set 2 `q8_0` `0.0896` / `0.1447`, `q4_0` `0.0921` / `0.1463`, `nvfp4` `0.0919` / `0.1478`; decode with MTP `13.1` / `13.6` / `13.0 t/s`, 9K prefill equal, decode after the 9K prompt `17.7` / `16.2` / `18.2 t/s`; the cache of the 10 QSA layers goes from 10.9 to 5.8 KB per token (5.7 -> 3.0 GB at 512K tokens).
   - **MTP / sampling / server:** draft head on a 98,304-token vocabulary (draft only, the verify uses the full head), deferred MTP catch-up, top-k straight from the logits, token probabilities without 248k serial `expf`, no sampler clone per verify, radix `ARGSORT`, `ROPE` cache over the rotated dims only, `SET_ROWS` split for few rows. While the target reads the prompt, the `qwen4exp` draft context decodes the same tokens through the MTP block only to fill its cache; a draft ubatch with no output row now builds just its K, V and indexer key writes, without the indexer scoring, the Q projection, the attention, the FFN and the head (`MODCHIP_MTP_KV_ONLY`): the time outside the model graphs during a 9084-token prompt goes from `4.8 s` to ~0 and the prefill from `57.6` to `59.3 t/s` (three interleaved pairs; ~3% at 35K tokens), with the same drafts (126 of 162 accepted in all six runs) and the same output. The drafts of a request no longer depend on the request before it: the draft context built its row of position 0 from the last hidden state of the previous request (`MODCHIP_MTP_H0_ZERO` zeroes it), and it dropped the rows of the last prompt batch, so its KV missed the last positions of every prompt (the `Drafts may degrade` warning; `MODCHIP_MTP_DEFER_TAIL` keeps them). Other drafts give verify batches of other sizes, which move the target by float noise, so at a near tie two identical greedy requests could give different texts; now they give the same drafts and the same text. Draft quality on 16 forced continuations of ~210 tokens does not change (`1803` accepted of `2082` -> `1800` of `2066`).
   - **Prompt reuse by text:** a model that samples writes some words with other tokens than the tokenizer gives for the finished text. When a client sends that text back, the first such word ended the common prefix, and a model with recurrent layers, whose state cannot be cut, read the whole message again (15–24K tokens, 4–6 minutes after a long reasoning answer in OpenCode sessions with `Qwen4-35B-A3B`; 5–9% of the model time). The server now puts the cached tokens in place of the new ones wherever both spell the same bytes, with equal control tokens, before it selects the slot; the text of the prompt does not change (`MODCHIP_PROMPT_TEXT_ALIGN=0` turns it off, on every CPU). 3.9K-token message with 19 such words: `3893` -> `24` tokens read, `78` -> `1.1 s`. It covers the idle slots and the prompts saved in `--cache-ram` (back to a 3.9K-token conversation after another one: `3893` -> `24` tokens read, `70` -> `1.2 s`), not prompts with images or audio.
   - **Windows I/O:** asynchronous and mapped PLE gather with a persistent worker and next-ubatch prefetch. In the `qwen4exp` MTP decode the PLE rows of each token of the coming verify batch (the last sampled token, then each draft token once it is chosen) are read into the reader's row cache on that worker while the next draft step runs, so the gather of the verify batch finds them there instead of reading them before the first PLE layer (`MODCHIP_PLE_PREFETCH_DRAFT`, `llama_ple_prefetch_tokens`): at 4K tokens of context, over 128 generated tokens the verify gathers miss `112` rows instead of `1207` and the wait at the first PLE layer goes from `14–34` to `1–7 ms` in total (three runs each); with slow reads that wait reached ~25 ms per verify step. Decode speed: no difference measurable in these runs (their spread is larger than the time saved). Same greedy text.
   - **KV cache and recurrent state on OS zero pages:** their CPU buffers come straight from the OS (`VirtualAlloc`, anonymous `mmap` elsewhere) with the same tensor layout, instead of a `malloc` that is zeroed with a `memset` at startup and again after the warmup; a cache clear gives the pages back to the OS instead of writing zeros. The pages read as zero and use RAM only once written, so a large context only costs RAM for the cells in use. On `Qwen4-35B-A3B` at a `262144` context the server's private RAM goes from `4.67 GB` to `0.64 GB` and decode with MTP from `11.72` to `12.68 t/s`, the same as at `65536` (`12.70 t/s`); the 3.4 GB of zeroed KV no longer pushes the mmap'd weights out of RAM. Same perplexity per chunk and same greedy text; the commit charge does not change. `MODCHIP_KV_LAZY` does not depend on the ISA: unset = on for Windows, off elsewhere (the `mmap` path is not tested yet); `0` = off; `1`/`2` = on.
   - **`Inkling-2-Mini` (`inkling2_loop`):** the GQA FlashAttention decode kernel takes the indexed relative bias (`src[6]`/`src[7]`; before, decode with the bias fell back to the scalar `one_chunk` path, ~12% of the decode graph; `MODCHIP_FA_GQA_BIAS=0` keeps the old path), the relative bias table `ggml_sub(ggml_mul_mat(ggml_pad(attn_rel_bias), Rcur), sinks)` as one AVX2 op that adds the rounded products in order as `ggml_vec_dot_f32` does for `K < 32` (`MODCHIP_INK2_REL_BIAS`), dynamic row chunks from a counter in `op_params` for the `n=1` MoE gate_up AVX-VNNI kernel and the AVX2 SITU / clip / mix / dual RMS concat / control mix / mul sigmoid / convolve ops (`MODCHIP_INK2_DYN`), and an AVX2 pack of mask + indexed bias with a gather in the tiled FA (`MODCHIP_FA_BIAS_PACK`). In prefill the FA computes the relative bias rows itself from the table weights, only the bins each row reads (`MODCHIP_INK2_BIAS_IN_FA`); the fused convolve reads its taps from the token rows instead of a transposed `CONCAT` of the whole ubatch (`MODCHIP_INK2_CONV_TAPS`); the AVX2 `tanh`/`sigmoid` drop the overflow and NaN handling their `exp` never needs, and `tanh` returns the series alone when all 8 lanes are small (`MODCHIP_INK2_TANH_SERIES`); in decode the router writes the sigmoid probabilities, so the single-thread top-k skips 128 `expf` calls (`MODCHIP_INK2_ROUTER_PROBS`). The tiled FA mask + bias pack reads runs of bias bins (a row of distances, the pad bin) with one load or broadcast instead of a gather (`MODCHIP_FA_BIAS_RUNS`), and in prefill the Q/K/V inputs of a layer read the mix output through strided views instead of copies (`MODCHIP_INK2_MIX_VIEWS`). Each prefill loop controller (96 per ubatch) runs as two ops with the arithmetic of the AVX2 tinyBLAS f32: dual RMS norm + `ctrl_down` (`MODCHIP_INK2_CTRL_DOWN_RMS`) and gain/forget + control mix (`MODCHIP_INK2_CTRL_FUSE`), without writing and reading back the gate and the two projections of every token; the relative bias rows and the bias table interleave 8 blocks of 8 bins (`MODCHIP_INK2_BIAS_ROWS8`), and the tiled FA finds the bin range of a lazy bias row 8 indices at a time with AVX2 integer min/max (`MODCHIP_INK2_BINS_RANGE`); the Q/K/R clip runs in place over its input (`MODCHIP_INK2_CLIP_INPLACE`). The controller `ctrl_down` (4608 -> 64 per token) runs K in chunks of 512 with the lane accumulators kept between chunks, so the w_down chunk stays in L1 across the token tiles (`MODCHIP_INK2_CTRL_KBLK`: 175 -> 153 ms per 455-token prompt), and gain/forget + control mix prefetches the cur/msg/dst lines two token tiles ahead (`MODCHIP_INK2_GFMIX_PF`: 265 -> 242 ms) and ends 8 outputs at once with one unpack/add/hadd hsum instead of 8 scalar ones (`MODCHIP_INK2_GFMIX_HSUM8`: 250.6 -> 240.5 ms). In decode each of the 4 short convolutions of a layer evaluation builds its taps from the recurrent state view and stores the shifted window into the state cell itself, with the channels split by thread in whole heads, instead of `CONCAT` + state `CPY` + conv (`MODCHIP_INK2_CONV_DEC`: ~2.2-2.8 -> 0.6-0.8 ms per token, 384 graph nodes fewer, same values and state).
10. **Validation:** every bit-identical optimization gives the same output with its switch on and off (greedy text, top-5 logprobs with and without MTP, perplexity `3.9900` on 8 chunks of 512); `test-llama-archs` 162/162; graph-level differential tests of the new GDN and conv fusions with the graph allocator (864 + 90 + 108 cases, 1/4/10 threads), also on an OpenMP build. Not bit-identical by design: the K-quant panels and the small-batch FlashAttention (perplexity `3.9900` vs `3.9526` for plain v3.3 on the same chunks). `Inkling-2-Mini`: the bias table, dynamic chunks, bias pack, FA bias rows, conv taps, `tanh`/`sigmoid` changes, router probabilities, mix views, FA valid rows, fused FA softmax, bias bin runs, decode V rows, decode task order, controller fusions, bias rows8, bins range, clip in place, the large q8 cache, the q8_0 quantizer, the controller K-blocking, the gfmix prefetch and hsum of 8, the tinyBLAS K chunks, the decode convolution, the FA `-inf` lanes, the exact FA `expf`, the MoE sum scratch, the AVX2 FWHT, the panel tail and the decode V loads give the same greedy text and top-5 probabilities on and off (pthread and OpenMP builds, 10, 7 and 3 threads, prompts up to 2050 tokens; `tanh`/`sigmoid` also on all 2^32 inputs; the five FA changes, the large q8 cache and the q8_0 quantizer and the tinyBLAS K chunks, the three round-11 switches, the AVX2 FWHT, the panel tail and the decode V loads also on `Qwen4-35B-A3B`, the fused softmax also against the scalar sequence on 20,000 random tiles); the GQA decode FA with the bias is not bit-identical (block online softmax): decode KLD `0.0047` vs the scalar path, same top-1 `97.3%` (the existing split-KV FA path gives `0.0029` / `97.5%` on the same test); `test-backend-ops -o FLASH_ATTN_EXT` 6054/6054, `-o MUL_MAT` 3242/3242, `-o MUL_MAT_ID` 1465/1465, `-o MUL_MAT_HADAMARD` 32/32, `-o CPY` 572/572, `-o SET_ROWS` 725/725, `-o GET_ROWS` 279/279. No AVX-512 instruction in the AVX2 builds (`0 %zmm`).
11. **Measured** (Intel Core i7-1255U, `Qwen4-35B-A3B` `UD-IQ4_XS`, `-t 10`, FA on, KV `q8_0`; persistent `llama-server`, 295-token prompt + 128 generated, builds interleaved; medians):

   | Build | Decode, MTP `n_max 2` | Decode, no MTP | Prefill (server) | `pp512` | `tg64` |
   |---|---|---|---|---|---|
   | `llama-modchip v3.3.0` on `llama.cpp @ 4066b9d4`, without these optimizations | `7.71 t/s` | `6.97 t/s` | `20.2 t/s` | `23.1 t/s` | `7.10 t/s` |
   | **This tree** | **`13.50 t/s`** (`+75%`) | **`9.11 t/s`** (`+31%`) | **`59.2 t/s`** (`x2.9`) | **`60.4 t/s`** (`x2.6`) | **`9.38 t/s`** |
12. **Measured on `Inkling-2-Mini`** (`Inkling-2-Mini-Monza-RS-v3-Ultimate.gguf`, same host and settings, interleaved A B B A; medians):

   | Build | Prefill (server, ~330-token prompt) | Decode (128 tokens) | Prefill, 2590-token prompt | Decode after 2.6K tokens of context |
   |---|---|---|---|---|
   | Before the `Inkling` work (first four switches off) | `33.9 t/s` | `5.96 t/s` | `34.0 t/s` | `4.86 t/s` |
   | First `Inkling` round (`2c7b1d5f`) | `38.4 t/s` | `6.83 t/s` | `38.2 t/s` | `6.49 t/s` |
   | Second `Inkling` round (`342bb485`) | `39.2 t/s` | `6.87 t/s` | `39.6 t/s` | `6.44 t/s` |
   | Third `Inkling` round (`bd193b3f`) | `40.0 t/s` | `6.83 t/s` | `40.4 t/s` | `6.55 t/s` |
   | **This tree** (14 rounds, `llama-modchip v3.4.0`, `b13041`) | **`41.3 t/s`** (`+22%`) | **`6.94 t/s`** (`+16%`) | **`42.1 t/s`** (`+24%`) | **`6.58 t/s`** (`+35%`) |

   The first two rows are the same binary with the switches off and on. The third row was measured against the `2c7b1d5f` binary in the same session (`38.2` / `6.77` / `38.3` / `6.49 t/s` there: `+2.6%` prefill, `+1.6%` decode, `+3.5%` long prefill, the last column within noise), the fourth against the `342bb485` binary (`39.2` / `6.74` / `40.0` / `6.37 t/s` there: `+2.1%` prefill, `+1.3%` decode, `+1.0%` long prefill, `+2.7%` decode after 2.6K tokens). The last row is the final A/B against the binary of the thirteenth round (`e0872662`) in the same session (8 server starts per side with 2 runs each for the chat prompt, 4 per side for the long prompt): `41.1` / `6.94` / `42.2` / `6.53 t/s` there, all within noise (the fourteenth round takes 0.5 ms per token off the decode FlashAttention, ~0.3%). Percentages are against the first row.

---

## v4.2.0 - 0-GPU CPU-RAM MoE Cache (`--moe-cache-cpu-mib`), 763B `DeepSeek-V4.1` in `< 64 GiB` RAM, Baked `SF1Bit` EOS/EOM Pinning, & Upstream `b13449` Rebase

> **Verified Pure-CPU Breakthrough (`Ryzen 9 9955HX`, 16C Zen 5, 74 GiB RAM host limit, PCIe Gen4 NVMe, 0 GPU, `Swap = 0 B`, `DeepSeek-V4.1-Flash-1214` 763.2B / `213.45 GiB` on disk, [`JSON`](benchmarks/results/dsv41_763b_cpu_moe_cache_v42.json)):**
> - **Zero-RAM `RouteCrack 2.0` + `SF1Bit` (`--moe-cache-cpu-mib 56000`, `classlru`, `0 MiB` extra drafter RAM):** **`5.87 tok/s`** warm `T3` decode (`6.88 tok/s` 3s peak, `3.53 tok/s` cold `T1`, `10.18 tok/s` 653-token prefill), **`94.30%` 3-turn / `95.51%` 5-turn expert cache hit rate**, **`61.57 GiB`** peak `VmHWM` (`60.32 GiB` 3-turn), and **`69.04 GiB`** 3-turn NVMe read (**`-27.1%`** NVMe I/O vs. neural `DSpark` drafting) in `2.52s` boot time with `0 B` swap.
> - **`DSpark` Neural Speculation + Target `SF1Bit` (`--moe-cache-cpu-mib 46000`, `classlru`, `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`):** **`6.44 tok/s`** warm `T3` decode (**`8.16 tok/s`** 3s peak, `6.17 tok/s` `T4`, `54.0%` accept), **`59.08 GiB`** 3-turn peak `VmHWM` (`58.98 GiB` on 653-token prefill, `0 B` swap), and **`3/3` bit-identical `SHA-256` parity** against exact `Q6_K` target decoding.
> - **Plain `N=1` Baseline (`--moe-cache-cpu-mib 56000`, `classlru`, no speculation):** `5.60 tok/s` warm `T3` (`5.76` peak, `2.45` cold `T1`, `92.90%` hit rate, `72.96 GiB` `VmHWM` before `v4.2.0` per-layer prefill release and selective repack tuning).

### What Is New in v4.2.0

1. **0-GPU CPU-RAM MoE Cache (`--moe-cache-cpu-mib` / `LLAMA_ARG_MOE_CACHE_CPU_MIB`, `src/llama-moe-cache.{h,cpp}`, `src/llama-model.cpp`):**
   - Allocates a bounded 2 MiB-aligned anonymous RAM slot bank (`MADV_HUGEPAGE` on Linux) for disk-backed MoE experts on 0-GPU or CPU-layer hosts, streaming misses directly from NVMe via **`O_DIRECT`** so the Linux page cache never double-buffers hundreds of gigabytes of cold expert shards.
   - Defaults to **`classlru`** eviction in CPU mode (override via `LLAMA_MOE_CACHE_POLICY=classlru|tinylfu|lru`), with automatic prefill bypass above 8 tokens (`LLAMA_MOE_CACHE_PREFILL_BYPASS`) and per-layer **`MADV_DONTNEED`** release (`build_prefill_release` / `flush_mmap_bypass`) so large prompt prefills do not blow past a 64 GiB memory ceiling.
   - Enables **selective dense `CPU_REPACK`** (`no_moe_repack = true` when `--moe-cache-cpu-mib > 0`), keeping always-active dense attention and shared-expert projections repacked for AVX-512/AVX2 while leaving routed MoE experts lazily mmap-backed for direct I/O.
2. **Natively Baked `SF1Bit` EOS/EOM Pinning, `96 MiB` Auto-OCB, & Exact `DFlash`/`DSpark` Draft Head (`ggml/src/ggml-cpu/sf1bit_lmhead.h`, `src/llama-graph.cpp`):**
   - Folds Stage-2 pinning of `vocab.token_eos()`, `vocab.token_eot()`, `vocab.token_eom()`, `vocab.is_eog()`, and `vocab.is_control()` tokens (`op_params[4..13]`, `sf1bit_pin_spec_t`) directly into [`patches/llama-modchip-v4.2.0.patch`](patches/llama-modchip-v4.2.0.patch), retiring the standalone additive `patches/archive/modchip-sf1bit-eos-pin.patch`.
   - Raises the automatic `SF1Bit-OCB` activation threshold from `64 MiB` to **`96 MiB`** (`D >= 3072 && full_bytes > 96 MiB`), so sub-96 MiB 1-bit sign tables such as `DeepSeek-V4.1` stay full-width without OCB channel truncation while giant 248K+ vocabularies still stay L3-resident.
   - Automatically bypasses `SF1Bit` screening on masked-diffusion `DFlash`/`DSpark` draft heads (`LLM_ARCH_DFLASH`, `k_top = 0`) so draft probabilities remain exact while the target `output.weight` projection runs at full `SF1Bit` speed (`3/3` bit-exact `SHA-256` parity on `DeepSeek-V4.1-Flash-1214`).
3. **Upstream `ggml-org/llama.cpp @ 0e66caddc` (`b13449`) Rebase & Full `v4.1.1` + Cluster Parity:**
   - Rebases all `llama-modchip` subsystems cleanly onto `ggml-org/llama.cpp @ 0e66caddc718cfabf35b7c04c4097a8cfa26eb4e` (`b13449`), preserving upstream `GGML_TYPE_PTQ1_0 = 143` (added to `scripts/gguf_tensor_type.py`) alongside zero-collision `GGML_TYPE_FRACTAL_64 = 44` and `GGML_TYPE_VQ3_64 = 45`.
   - Ships the rebased hardened multi-node RPC cluster patch ([`patches/modchip-rpc-cluster.patch`](patches/modchip-rpc-cluster.patch), `./modchip cluster`, [guide](docs/MULTI_NODE_CLUSTER.md)) and carries forward every `v4.1.1` gateway, launcher, installer, and `flake.lock` security guard.

### Verified `DeepSeek-V4.1-Flash-1214` (`763.2B`) Benchmarks (`Ryzen 9 9955HX`, 16C Zen 5, 0 GPU, `Swap = 0 B`)

| Configuration | Cache Cap | Boot | `VmHWM` (`3t` / `653p`) | Cold `T1` | Warm `T3` | `3s` Peak | `653p` Prefill | Hit Rate (`3t` / `5t`) | `3t` NVMe Read |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Plain `N=1` Baseline | `56,000 MiB` | `1.5s` | `72.96 GiB` | `2.45 t/s` | `5.60 t/s` | `5.76 t/s` | `10.08 t/s` (`626p`) | `92.90%` | - |
| **`v4.2.0` `RouteCrack 2.0` + `SF1Bit`** | **`56,000 MiB`** | **`2.52s`** | **`60.32` / `61.57 GiB`** | **`3.53 t/s`** | **`5.87 t/s`** | **`6.88 t/s`** | **`10.18 t/s`** | **`94.30%` / `95.51%`** | **`69.04 GiB`** (`-27.1%`) |
| **`v4.2.0` `DSpark` + Target `SF1Bit`** | **`46,000 MiB`** | `8.5s` | **`59.08` / `58.98 GiB`** | `2.81 t/s` | **`6.44 t/s`** | **`8.16 t/s`** | `10.00 t/s` | `92.51%` | `94.67 GiB` (`3/3` exact) |

### Quick Start (`v4.2.0` 0-GPU CPU-RAM MoE Cache)

```bash
# DeepSeek-V4.1-Flash-1214 (763.2B, 213.45 GiB on disk) in < 64 GiB RAM with zero-RAM RouteCrack 2.0 + SF1Bit:
RC_TABLES_DIR=/nonexistent ./llama-server-modchip-linux-x86_64-avx512 \
  -m DeepSeek-V4.1-Flash-1214-00001-of-00009.gguf \
  --moe-cache-cpu-mib 56000 --spec-type routecrack2 --sf1bit-lmhead both \
  -c 32768 -np 1 -fa on -ctk q8_0 -ctv q8_0 -t 15 -tb 15 --poll 0 --poll-batch 0 --jinja

# Optional DSpark neural drafter + target SF1Bit (6.44 tok/s warm, 8.16 peak, 59.08 GiB VmHWM, 3/3 bit-exact):
RC_TABLES_DIR=/nonexistent ./llama-server-modchip-linux-x86_64-avx512 \
  -m DeepSeek-V4.1-Flash-1214-00001-of-00009.gguf \
  -md dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \
  --moe-cache-cpu-mib 46000 --sf1bit-lmhead both \
  -c 32768 -np 1 -fa on -ctk q8_0 -ctv q8_0 -t 15 -tb 15 --poll 0 --poll-batch 0 --jinja
```

### 14 Rebuilt Static-libgomp Portable GLIBC 2.30 Linux x86_64 Artifacts, Tarball & Patch (v4.2.0 SHA256SUMS)
Built on ubuntu:20.04 (`g++-10.5.0` + CMake `3.31.6`, `GLIBC <= 2.30`, static `libgomp.a` + `libstdc++.a` + `libgcc.a`, `0 %zmm` in `-avx2`, `0 vdpbf16ps` in `-avx512`, `0` dynamic `libgomp`/`libstdc++`/`libssl` dependencies, `165/165` `test-llama-archs` PASS on both ISAs):
- `9e3863eea061840b843ca96dff3b7c5a2a2fae525e72c67d0c9d97c6a2217d01`  `llama-modchip-v4.2.0.patch`
- `7037c09f963a510d772704ccce9c23e3613609cac515d812478f572992c13b94`  `llama-server-modchip-linux-x86_64-avx512`
- `8aac427c55d86fd459eb3265480b330ad10ec9ecd57bca2b6cf7673ccf358900`  `llama-server-modchip-linux-x86_64-avx2` (and `llama-server-modchip-linux-x86_64`)
- `c42b5a7562310e43f38bc0da49ce717bcf9ba840980ce3aa79bb66c980633f71`  `llama-cli-modchip-linux-x86_64-avx512`
- `f89d120b992baddc18b1fcd383aae3f46cdc5a82fea24b7a2c8f7888a973d8d3`  `llama-cli-modchip-linux-x86_64-avx2` (and `llama-cli-modchip-linux-x86_64`)
- `01d770148d4e3d016b0539b597a84256cb31844df78d7f28b928ab79ffc74f16`  `llama-bench-modchip-linux-x86_64-avx512`
- `605f7a031d6cee32606530941aa18184ece69ad95440b03ba2ac1ed75af7b819`  `llama-bench-modchip-linux-x86_64-avx2`
- `32fcf829e7861cbbfeae9fb9ee6bf8a6e5389a00c71e8d7ad8bb7b558822ebbf`  `llama-perplexity-modchip-linux-x86_64-avx512`
- `2076fd27a27542039ee194cdc37f24d44852ba8a0dc06998831610c31e68898d`  `llama-perplexity-modchip-linux-x86_64-avx2`
- `cf8a04e07ae4ae1efcb34e2bced0bc230af06ed044022f90c2247d5338874d5a`  `llama-quantize-modchip-linux-x86_64-avx512`
- `c7a63c827a73c0b25856ede7e28cef4ef20674be54afb8dd1466d39327ef20e8`  `llama-quantize-modchip-linux-x86_64-avx2`
- `9466b8e8ba32dda908074ff8cadd52c14e046ced798d25df6f75c4105f1acb03`  `llama-modchip-v4.2.0-linux-x86_64.tar.gz`

---

## Pre-v4.2.0 `main` History (Included in `v4.2.0`)

Landed on `main` after `v4.1.1` (originally leaving [`patches/archive/llama-modchip-v4.1.0.patch`](patches/archive/llama-modchip-v4.1.0.patch) untouched; now rebased and folded into `v4.2.0`):

### 1. Hardened Multi-Node CPU/Hybrid Cluster (`./modchip cluster`, PR #84, `319ba9b`)

Pools RAM across 2 or more heterogeneous machines over standard 1 Gbps Ethernet or encrypted SSH tunnels:

- **Additive C++ Hardening & Fast Wire Patch (`patches/modchip-rpc-cluster.patch`, enabled via `GGML_RPC=ON bash scripts/build_zen5_llama.sh`):**
  - **Fail-Closed Non-Loopback Auth Gate:** Refuses non-loopback `--host` / `--rpc` endpoints unless a `>=32`-char `chmod 0600` regular-file PSK is loaded (`O_NOFOLLOW | O_NONBLOCK` + `fstat` guards, RAII `secure_zero` memory wipe).
  - **Domain-Separated Mutual HMAC-SHA256 Handshake (`MODCHIP_RPC_AUTH_V1`):** Fresh 256-bit OS CSPRNG nonces on both RPC (`modchip-rpc-v1:rpc:*`) and peer `comm_init` (`modchip-rpc-v1:comm:*`) channels under a monotonic 5-second Slowloris deadline, tri-state `poll()` I/O (`MSG_DONTWAIT`, zero stale-`EINTR` busy loops), and `SIGPIPE` immunity (`SIG_IGN`, `MSG_NOSIGNAL`, `SO_NOSIGPIPE`).
  - **Blocks Upstream `GGML_OP_CUSTOM` Remote Execution:** `supports_op()` safely returns `0` with zeroed `op_params` so local CPU custom ops stay on the coordinator, while `graph_compute()` hard-rejects custom ops.
  - **Negotiated Host-CPU Pairwise AllReduce (`-sm tensor`):** Strict contiguity & bounds checks in `comm_allreduce` / `comm_allreduce_pairwise`, negotiated `auto|f32|bf16|q8` wire codecs (overflow/NaN-safe IEEE-754 FP16 `Q8_64` codec verified across all 65,536 FP16 values + 8.4M native `_Float16` checks under ASan+UBSan), dual-stack IPv4/IPv6 `getaddrinfo`, and hard-fail on `--rpc` connection/auth errors.
- **Python Orchestrator & CLI (`scripts/modchip_cluster.py`, `./modchip cluster`, [`docs/MULTI_NODE_CLUSTER.md`](docs/MULTI_NODE_CLUSTER.md)):**
  - Subcommands `keygen`, `worker`, `plan`, `doctor`, `start`, `status`, `stop`, supporting Mode A (managed encrypted `--ssh-workers` tunnels, workers bound strictly `127.0.0.1`) and Mode B (trusted switched LAN with `--token-file` admission auth; post-handshake TCP frames plaintext). Also explicitly sets `LLAMA_BACKEND_URL` for the cluster gateway so stale inherited environment variables are overridden.
  - Default `-sm layer` pipeline split with anchored coordinator pinning (`output.weight`, `output_norm.weight`, generalized `NextN/MTP` layers `blk.<trunk>..blk.<total-1>`, exact `-ngl` math) keeps `SF1Bit-OCB` and `RouteCrack 2.0` local and cuts return wire traffic dramatically on 1 Gbps LAN while preserving native `FRACTAL_64`/`VQ3_64` worker speed.

### 2. Additive `SF1Bit` EOS/EOG Token Pinning (Archived in `patches/archive/modchip-sf1bit-eos-pin.patch`; Baked into `v4.2.0`)

- **Stage-2 EOG & Control Token Pinning:** Pins `vocab.token_eos()`, `vocab.token_eot()`, `vocab.token_eom()`, `vocab.is_eog()`, and `vocab.is_control()` tokens (`up to 64` per vocabulary) directly into the Stage-2 exact shortlist (originally in [`patches/archive/modchip-sf1bit-eos-pin.patch`](patches/archive/modchip-sf1bit-eos-pin.patch), now natively baked into [`patches/llama-modchip-v4.2.0.patch`](patches/llama-modchip-v4.2.0.patch)), preventing EOS/stop-token suppression when running `--sf1bit-lmhead both`.
- **Cache-Key & Bounds Hardening + Build Integration:** Includes `vocab.token_eom()` in the pin cache key and `id >= 0 && id < pin.lo_cnt` bounds protection; verified via 3-ISA ASan+UBSan tests ([`speculative/cpp/test_sf1bit_pin.cpp`](speculative/cpp/test_sf1bit_pin.cpp)) and enforced in [`scripts/preflight_release_check.py`](scripts/preflight_release_check.py).

### 3. Community Benchmarks, Model Support, Security & Documentation Hygiene (`9eb2166`, `0a67912`, + Hardening)

- **Xeon E5-2690 v4 `Qwen3.8-176.5B` Community Run (`9eb2166`, [#74](https://github.com/synchopate/llama-modchip/issues/74)):** Dual Broadwell-EP `28C/56T` AVX2 (`-t 27`, `46.66 GiB` RSS, `0 GPU`) reaches `43.68 tok/s` prefill, `9.57 tok/s` base decode, and `11.16 tok/s` `RouteCrack 2.0` (`79.7%` accept).
- **120B Multimodal Security Variant (`0a67912`):** Lists [`Synchopate/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-MaxQ-64GB-Abliterated-GGUF`](https://huggingface.co/Synchopate/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-MaxQ-64GB-Abliterated-GGUF) (`54.27 GiB` + `0.90 GiB` `mmproj` + `2.11 GiB` `MTP`, 100% standard `ggml` `<= 39`, `29.9–57.3 pp` / `9.8–14.7 tg` via `--sparse-relu2 down` + `MTP-6` + `--sf1bit-lmhead both` with EOS-pin).
- **Security & Preflight Hardening:** Enforces `os.lstat` regular/UID/`0600` checks on `/dev/shm` Slot-0 restores and `O_EXCL | O_NOFOLLOW` on warmup capture in [`gateway/sse_gateway.py`](gateway/sse_gateway.py); maps `0.0.0.0 -> 127.0.0.1` for client `LLAMA_BACKEND_URL`, fail-closes startup if the gateway exits early in [`modchip`](modchip), fail-closes missing-`git` downloads in [`install.sh`](install.sh) unless `MODCHIP_ALLOW_UNVERIFIED_TAR=1` (plus `--help` range fix), adds [`docs/BENCHMARK_METHODOLOGY.md`](docs/BENCHMARK_METHODOLOGY.md), updates `Qwen4-35B-A3B` live post-Dec-7 hashes in `README.md`, and scrubs internal paths and proprietary weight-surgery recipes across docs and benchmark JSONs.

---

## v4.1.1 — Security Hardening, Governance & Pinned Bootstrap (`c95c3a6d`, PRs #77–#83)

Security-hardening and release-governance patch release on top of the `v4.1.0` portable binaries (the technical paper in `paper/` has been updated to cover both `v4.1.1` hardening and `main` multi-node clustering; portable binary assets remain on release `v4.1.0`):

- **Fail-Closed SSE Gateway (#78):** Refuses to start when exposed on a non-loopback address without an explicit API key.
- **Shell-Injection Prevention (#77):** Strict sanitization of GGUF metadata and generated launcher script paths in `install.sh` and `scripts/llama_modchip.py`.
- **Immutable Pinned Bootstrap (#79):** Pins the curl bootstrap one-liner in `README.md` to immutable release commit `c95c3a6d` with clean-tree and atomic verification.
- **`trust_remote_code=False` Enforcement (#80):** Disables remote model code execution across speculative scripts with a CI AST gate.
- **Coherent Nix `flake.lock` Guard (#81) & Governance (#82):** Adds `scripts/check_flake_lock.py` to preflight alongside `SECURITY.md`, `CONTRIBUTING.md`, and issue/PR templates.
- **Headline Benchmark Decomposition (#83):** Explicitly decomposes combined vs. single-lever effects, scope boundaries, and lossiness in `README.md`.

---

## v4.1.0 - L3-Resident `SF1Bit-OCB` (`M=1024`), Page-Cache Release, Fused `KDA` Replay, Opt-In Zero-Disk FFN Slimming (`MODCHIP_SLIM_TRUNK=1|2`) & EvoESAP Per-Layer `expert_count`

> **Verified Pure-CPU Breakthroughs (`Ryzen 9 9955HX`, 16C Zen 5, `2x32 MiB` CCD L3, 74 GiB RAM, 0 GPU, `Swap = 0 B`, `GLM-5.3-Flash 194.2B` 70.38 GiB, [`JSON`](benchmarks/results/v410_l3_ocb_slim_trunk.json)):**
> - **Pure Default Engine (`MODCHIP_SLIM_TRUNK=0`, zero weight changes, 6-arm A-B-A, `42/42 PASS`):** `5p` mixed reasoning/coding jumps from `8.21` to **`9.01 tok/s`** (**`+9.8%`**), weighted decode (`wTG`) climbs from `9.41` to **`9.88 tok/s`** (`+5.0%`), wall-clock drops `226.47s -> 219.80s` (`-6.67s`), and major disk page faults drop **`76,470 -> 23,815` (`-68.9%`)**.
> - **Opt-In Speed Mode (`MODCHIP_SLIM_TRUNK=1`: on-load FFN `IQ4_NL` + `indexer.*` `Q8_0`, `-832 MB/tok`, `0 B` extra disk, `7/7 PASS`):** **`12.09 tok/s`** coding/JSON (`12.61` W2 JSON vs `11.61` `v4.0.1`, `+8.6%`), **`9.96 wTG`** (`+6.1%` vs `v4.0.1` `9.39`, `+1.2%` vs lossless `slim0` `9.84`), and **`208.06 s`** total wall-clock (`-9.1%` / `-20.80 s` vs `v4.0.1`'s `228.86 s`, reflecting `+6.1%` decode throughput plus `-3.0%` shorter lossy completion length: `1,727` vs `1,780` tokens).
> - **Opt-In Ultra-Safe `Q5_K` Mode (`MODCHIP_SLIM_TRUNK=2`: on-load FFN `Q5_K`, `-566 MB/tok`, `0 B` extra disk, `7/7 PASS`):** **`9.98 wTG`** (`+6.3%`, `1,892` tokens vs `1,780` `v4.0.1`), **`12.83 tok/s`** W2 JSON (**`+10.5%`** vs `11.61`), and **`77.6%`** `RouteCrack 2.0` MTP acceptance (beating `v4.0.1`'s `77.3%`).
> - **Pre-Release Systems Verification:** Fixed Windows MSVC C11 `<stdatomic.h>` & ARM64 prefetch portability, `SF1Bit-OCB` `int16_t` wide-`M` overflow guard, balanced thread-range tile partitioning, OOM cleanup & `NaN` score filtering, `MODCHIP_SLIM_TRUNK` RAII thread join & `CPU_REPACK`/GPU-offload isolation, and per-layer `n_expert_used(il)` semantics (`162/162` `test-llama-archs`, `5040/5040` `test-backend-ops` incl. `98/98` `GATED_DELTA_NET`, `ASan+UBSan` multi-ISA bit-exact parity).

### What's New in v4.1.0

1. **L3-Resident Outlier-Channel Bitplane `SF1Bit-OCB` (`M=1024`, `ggml/src/ggml-cpu/sf1bit_lmhead.h`):**
   - Automatically activates when full 1-bit vocab bitmasks exceed `64 MiB` (`D >= 3072`, e.g. `GLM-5.3` `75.6 MiB` or `DeepSeek-V4` `139 MiB`; override via `MODCHIP_SF1BIT_OCB_M`). Transposes sign bits to channel-major layout and dynamically screens only the top-`1024` channels of `|h|` per token, cutting active working set **`4x` to `18.9 MiB` (`9.5 MiB/CCD`)** so it stays `100%` L3-resident (`0.432 ms` vs `2.259 ms` = `5.2x` faster Stage 1, `100.0%` Top-1/Top-5, `99.28%` retained probability mass vs `99.21%` legacy full-4096 `K=256`).
   - Verified bit-exact across `AVX-512BW`, `AVX2`, and `Scalar` under `ASan+UBSan` (`HASH_B1=2d8fb1c54f4e4295 HASH_B5=062cce5398e79790`), with exact balanced range partitioning across threads, overflow-proof adaptive `int16_t` scaling, OOM slot cleanup, and `NaN` score filtering.
2. **Linux Repack/Copy Page-Cache Release (`MODCHIP_REPACK_RELEASE_MMAP=1` default, `src/llama-model-loader.cpp`) & `MAP_SHARED` `'s'` Guard (`src/modchip-sparse-down.h`):**
   - Calls `madvise(MADV_DONTNEED)` + `posix_fadvise(POSIX_FADV_DONTNEED)` on dead pre-copy file-backed mmap pages (`>= 64 KiB`, skipped under `--no-mmap`, `--check-tensors`, and `--mlock`) so tight-RAM hosts do not evict cold mmap MoE experts — slashing `MAJFLT` by **`-68.9%`** (`76,470 -> 23,815`) on 70.38 GiB `GLM-5.3` in 74 GiB RAM. Set `MODCHIP_REPACK_RELEASE_MMAP=0` to keep pages warm in OS page cache for multi-instance hosts.
3. **Fused AVX-512 `S_v=128` `src_pk` KDA Replay (`ggml/src/ggml-cpu/ops.cpp`):**
   - Fuses recurrent KDA state decay, key-dot, delta update, and outer-product replay into a single 8-`zmm` pass for `head_size=128` (`98/98` `test-backend-ops -b CPU -o GATED_DELTA_NET` PASS).
4. **Opt-In Zero-Disk On-Load FFN Trunk Slimming (`MODCHIP_SLIM_TRUNK=0|1|2`, default `0`, `src/llama-model-loader.cpp`):**
   - Opt-in lossy on-load re-quantization strictly limited to host/CPU-repacked `blk.0..n_layer-1` shared experts (`ffn_*_shexp`) and MoE leading dense `L0-2` FFN weights (`mode=1`: `IQ4_NL` + `indexer.*` `Q8_0`; `mode=2`: `Q5_K`), strictly protecting `hc_*`, `ssm_*`, `attn_k_b/v_b`, `blk >= n_layer()` MTP, `token_embd`, `output.weight`, reshaped tensors, and all GPU-offloaded (`-ngl` / `-ot`) buffers.
5. **Per-Layer `expert_count` Array Support for EvoESAP Non-Uniform MoE (`src/llama-hparams.{h,cpp}`, `src/llama-model.cpp`, `src/models/glm5-next.cpp`, `src/llama-model-saver.cpp`):**
   - Supports optional GGUF `UINT32` array metadata for `*.expert_count` alongside full scalar backward compatibility, enabling EvoESAP non-uniform per-layer expert allocation in `glm5-next` (note: `--moe-random-routing` debug flag only randomizes layers matching `n_expert_max`).

### 12 Rebuilt Static-libgomp Portable GLIBC 2.30 Linux x86_64 Binaries, Tarball & Patch (v4.1.0 SHA256SUMS)
Built on ubuntu:20.04 (`g++-10.5.0` + CMake `3.31.6`, `GLIBC <= 2.30`, static `libgomp.a` + `libstdc++.a` + `libgcc.a`, `0 %zmm` in `-avx2`, `0 vdpbf16ps` in `-avx512`, `0` dynamic `libgomp`/`libstdc++`/`libssl` dependencies, `162/162` `test-llama-archs` PASS, `5040/5040` `test-backend-ops` PASS):
- 8a2850eb35f2bf5204d6fcf45929f4d489d52bfac35fed33234c16add2ff8e18  llama-modchip-v4.1.0.patch
- 71e9a5fc868811feead5796a2385afed39d3f50485bbae258299f8e9dd8ca889  llama-server-modchip-linux-x86_64-avx512
- 1fc7be19459d23e164ac3aa2f7b130d3230e75f462a5454ef21ccf9ee95e06ce  llama-server-modchip-linux-x86_64-avx2 (and llama-server-modchip-linux-x86_64)
- 6f2be6cf97a70c59534d897f3a12f921f788af401ca67c3dde234b75fc2d1fd1  llama-cli-modchip-linux-x86_64-avx512
- 96e377f49c2ce496dd072c2df23a8bec9799e16d0f1562f728a7f15928c8e237  llama-cli-modchip-linux-x86_64-avx2 (and llama-cli-modchip-linux-x86_64)
- 4997f06245729851bbd2a3617dd943bd9616587adca853bf0e2a27cf972950af  llama-bench-modchip-linux-x86_64-avx512
- 31fbc81a72a1820aad6fecd0b5e7cc0ffceb788ba443f11e5f151eba9419e40e  llama-bench-modchip-linux-x86_64-avx2
- 0afafc35cb132eea0ca2a39770da97e9687ae135fc77d2afa101a486c8930970  llama-perplexity-modchip-linux-x86_64-avx512
- 610579807fa0d0f4f46830bcb620a32ced3cf0d015cfaf09e7344104e274e099  llama-perplexity-modchip-linux-x86_64-avx2
- c02e8cbdc9717abf9f7a8c0f7f12d582bb915bd26d80ce9c6121df0f22afe908  llama-quantize-modchip-linux-x86_64-avx512
- d036405744354e541efa344ba682605043e205393399b9ff638e8bea64705833  llama-quantize-modchip-linux-x86_64-avx2
- 514d7ae7e485c891b3298730aac9e3a9b2e43e094f75ea6293f325f7da78a216  llama-modchip-v4.1.0-linux-x86_64.tar.gz

---

## v4.0.1 - Adversarial Audit Safety & Portability Hotfix (`nth > 42` Alignment, `--no-mmap` Guard, Windows MSVC/MinGW & `GGML_BACKEND_DL`)

> **Recommended drop-in upgrade over `v4.0.0`:** Fixes four edge-case hazards uncovered by our post-release adversarial code audit of `v4.0.0` (zero performance change on 16-core Linux mmap workstations; eliminates silent corruption on >42-thread EPYC/Threadripper CPUs and `--no-mmap` fallback paths, plus fixes Windows MSVC/MinGW source builds and dynamic-backend `GGML_BACKEND_DL=ON` linkage).

### What's Fixed in v4.0.1

1. **High-Thread-Count Tile Alignment Fix (`src/modchip-sparse-down.h`):**
   - Previously, `sparse_down_op` and `sparse_dense_down_op` dropped the per-thread column tile from `64` to `16` whenever `nth > ceil(n_embd / 64)` (e.g. 64–128 core EPYC / Threadripper CPUs or small hidden sizes). Because `Q4_32` and `Q8_64` SIMD loops assume 64-element scale/nibble alignment (`c0 % 64 == 0`), a `16`-element slice start could misalign scale indices and nibble offsets.
   - `v4.0.1` enforces `tile = 64` unconditionally, verified `0.0` max abs error (`max_err = 0.0`) across `nth ∈ {1, 2, 15, 16, 43, 64, 128}` on both `AVX2` and `AVX-512` with `ASan+UBSan` across `q4_32`, `q8_64`, and `fp16` (`n_embd = 2688` and non-64-multiple `n_embd = 300`).
2. **Strict File-Backed Read-Only `mmap` Guard Before `madvise(MADV_DONTNEED)` (`src/modchip-sparse-down.h`):**
   - On Linux, `madvise(MADV_DONTNEED)` safely drops clean page-cache pages on file-backed `MAP_PRIVATE` mappings, but **zeroes** anonymous memory (e.g. `--no-mmap`). If a later fallback (such as a LoRA hot-swap) read original `down_w` under `--no-mmap`, zeroed pages could silently corrupt outputs.
   - `v4.0.1` verifies via `/proc/self/maps` that `[p0, p1)` lies strictly inside a read-only private file-backed mapping (`r--p`, `inode > 0`, path starting with `/`) before issuing `MADV_DONTNEED`; anonymous heap and `MAP_ANONYMOUS` buffers are never touched (`0 B` released, verified under `ASan+UBSan`).
3. **Windows MSVC / MinGW Portability & `GGML_TYPE_F32` `W_down` Support (`src/modchip-sparse-down.h`, `src/modchip-sparse-up.h`):**
   - Replaces raw `posix_memalign` / `std::free` in `modchip-sparse-down.h` with portable `_aligned_malloc` / `_aligned_free` on `_WIN32` (`posix_memalign` / `std::free` on POSIX), replaces GCC-only `__restrict__` with `GGML_RESTRICT` across both headers for MSVC compatibility, and adds direct `GGML_TYPE_F32` row copy support in `modchip-sparse-down.h`.
4. **`GGML_BACKEND_DL=ON` Dynamic Linkage & Block-Size Divisibility Guard (`src/modchip-sparse-up.h`):**
   - Uses `dlsym(RTLD_DEFAULT, "ggml_get_type_traits_cpu")` (`GetProcAddress` on Windows) when `GGML_BACKEND_DL` is defined so shared/dynamic-backend builds link cleanly, enforces explicit `(D % ggml_blck_size(type)) == 0 && (D % ggml_blck_size(vec_dot_type)) == 0` checks (safe for `Q8_K` / K-quants), and clarifies stderr telemetry (`kept | screened`) to reflect residual-calibrated statistical screening honestly.

### 12 Rebuilt Static-libgomp Portable GLIBC 2.30 Linux x86_64 Binaries, Tarball & Patch (v4.0.1 SHA256SUMS)
Built on ubuntu:20.04 (`g++-10.5.0` + CMake `3.31.6`, `GLIBC <= 2.30`, static `libgomp.a` + `libstdc++.a` + `libgcc.a`, `0 %zmm` in `-avx2`, `0 vdpbf16ps` in `-avx512`, `0` dynamic `libgomp`/`libstdc++`/`libssl` dependencies, `162/162` `test-llama-archs` PASS, `4942/4942` `test-backend-ops` PASS):
- 6379a3324382d40f6753ee3da216234c2cb5d4e5241392dbeff50f93d2829fa0  llama-modchip-v4.0.1.patch
- 32191f113b2f875d46e4088c43563194e40fe75822a3f26b7f4b5c7c217568b6  llama-server-modchip-linux-x86_64-avx512
- b75e6202ab1395d9acb99f71e51bf8840fa6c63409dea17c692ff399d7b86f8f  llama-server-modchip-linux-x86_64-avx2 (and llama-server-modchip-linux-x86_64)
- f4b2f5feba4ca80b9d3fd45949d90c0e51d5a53eb189ca8b029c44e36a1f3968  llama-cli-modchip-linux-x86_64-avx512
- ec9a5d34fe0e9308a1e6c2d748360a848e21bf0d00286058c5ded031d22e49bf  llama-cli-modchip-linux-x86_64-avx2 (and llama-cli-modchip-linux-x86_64)
- ad63287f5bb781c8a4f0db3a43d506db946532322b3e3bb4057989d5c297ba7b  llama-bench-modchip-linux-x86_64-avx512
- 8f372c7921650dd99a6c70b493f87b0995757a0bf9eaecdf490f26fea5e2eb3a  llama-bench-modchip-linux-x86_64-avx2
- 0ca78e483d1a696dfcc470a790a9f3f490e8bc7b52e536cce98852f73477d725  llama-perplexity-modchip-linux-x86_64-avx512
- bdc1735d823dda008d7a44866caeff39434137ff09f42e3017a682be22d07744  llama-perplexity-modchip-linux-x86_64-avx2
- ef35063daa01aa06dcf28fda848842622f82db7c4826e239e64d12a9be931795  llama-quantize-modchip-linux-x86_64-avx512
- c26b43621db1e151a5acfdac4a90b2be9065eeabe43b11999a38ba348ad3bbce  llama-quantize-modchip-linux-x86_64-avx2
- 6395e1b7c865e0d984eb7aa8fb5c49aa7cbba31e4640fb1f361948e34a9c705f  llama-modchip-v4.0.1-linux-x86_64.tar.gz

---

## v4.0.0 - Physical DDR5 Weight-Elimination Engine (`--sparse-relu2`, Smart-L3 `B==1` NTA Default & Hardened `--sf1bit-lmhead`)

> **Verified Pure-CPU Breakthroughs (`Ryzen 9 9955HX`, 16C Zen 5, 0 GPU, `Swap = 0 B`):**
> - **`Nemotron-24B REAP96` (Original untouched 14 GB GGUF, zero re-quantization):** `17.45` -> **`25.47 tok/s`** (**`+46.0%`**, real wall-clock **`-29.8%`**: `22.89s -> 16.08s`, live `B=1` 131K-vocab `PPL +0.715%`, `0` NaN).
> - **`Nemotron-24B REAP96` (`Slim-V4`, Mamba2+Attn `IQ4_NL`, `Up/Down ShExp Q8_0` & `NVFP4 Exps` untouched):** `17.45` -> **`33.73 tok/s`** (**`+93.3% / 1.93×`**, `pp=200.7 tok/s` `+49.3%`, real wall-clock **`-45.2%`**: `22.89s -> 12.55s`, `16.32 GB` RSS, `0 B` swap).
> - **`Qwen4-35B-A3B Q8-Smart` (`36 GB` + `10.8 GB` Engram, 8-arm A-B-A, `56/56 PASS`, `0.08%` drift):** **`25.95 tok/s`** weighted decode and **`33.77 tok/s`** agentic coding/JSON (`+17.1%` vs `N=3`, peaking at **`35.12 tok/s`** JSON) with `v4.0.0`'s Smart-L3 `B==1` NTA default protecting the `64.56 MB` `SF1Bit` sign table inside Zen 5's `64 MiB` L3.
> - **`GLM-5.3-Flash 194B` (`71 GB`, `9.75 GB/tok`, `35/35 PASS`, `0 B` swap):** **`9.41 tok/s`** weighted decode and **`11.43 tok/s`** coding/JSON (**`+10.0%`**, **`-10.0s`** real wall-clock `236.8s -> 226.8s`), beating both `v3.5.0`'s old aggressive NTA (`230.3s`) and NTA-off (`230.0s`).
> - **Raw Benchmark JSON:** [`benchmarks/results/v400_ddr5_weight_elimination.json`](benchmarks/results/v400_ddr5_weight_elimination.json)

### What's New in v4.0.0

1. **Live 2-Stage 1-Bit `W_up` Screening + Fused `ReLU`/`ReLU^2` Kernel (`--sparse-relu2 full`, `src/modchip-sparse-up.h`)**
   - Eliminates **67.8%** of MoE `ffn_up_exps` rows and **61.2%** of shared-expert `ffn_up_shexp` rows **before** fetching quantized `W_up` from DDR5 — with zero training, zero calibration, and zero re-quantization of `W_up`.
   - **Stage 1 (overflow-proof AVX-512BW / AVX2 1-bit sign scan):** Builds a compact 1-bit sign bitmask + exact residual ratio (`rho_1 / a_1`, `336 B/row` vs `1,512 B` `NVFP4` or `2,856 B` `Q8_0`) once lazily on first decode, then scans rows at 32 weights/instruction (`_mm512_mask_add_epi16` flushed every 64 words via `_mm512_madd_epi16` -> mathematically overflow-proof for any hidden dimension `D`, plus AVX2 `vpshufb` and portable scalar fallbacks).
   - **Stage 2 (exact native `vec_dot` + fused activation):** Runs stock `ggml_get_type_traits_cpu(type)->vec_dot` strictly on surviving rows with 2-row-ahead smart prefetch (`NTA` for `B==1`, `T0` for `B>=2`), applies exact `NVFP4`/`FP8` weight scales, and fuses `ReLU`/`ReLU^2` directly into `dst` (eliminating two intermediate graph nodes and DDR5 round-trips).
   - **Verified Live `B=1` 131K-Vocab Fidelity (`806` decode positions, `0` NaN):** At default `alpha=1.0`, `W_up` screening alone achieves **`PPL 3.6250 (-0.382%` better than stock `3.6389`!)**, `Med_KLD = 0.001483`, `95.29%` Top-1 match; at `alpha=1.5`, `PPL 3.6409 (+0.057%)`, `Med_KLD = 0.001105`, `95.78%` Top-1 match. Automatically restricts itself to decode batches (`1 <= B <= 4`, configurable via `MODCHIP_SPARSE_UP_MAX_B`), leaving prefill GEMMs untouched.
2. **Zero-RAM-Bloat Exact-Zero `W_down^T` Column-Major Sparse AXPY (`--sparse-relu2 down|full`, `src/modchip-sparse-down.h`)**
   - Exploits exact literal zeros (`a == 0.0f`) after `ReLU` / `ReLU^2` (**90.95%** of routed MoE neurons and **85.81%** of shared-expert neurons on `Nemotron-24B`), converting row-major `W_down` into column-major `Q4_32` (default, `0.5625 B/wt` matching `NVFP4`), `Q8_64`, or lossless `FP16` (`MODCHIP_SPARSE_DOWN_FMT`) and streaming ONLY the ~9% non-zero columns via AVX-512 / AVX2 AXPY.
   - **Zero RAM Bloat (`madvise(MADV_DONTNEED)`):** Immediately releases strictly interior 4 KB mmap pages of the original row-major `down_w` tensors after building the transposed index (**`6.00 GiB` freed on 24B**, leaving only `+0.58 GiB` net RSS overhead!). Includes explicit `CPU_REPACK` buffer guards (preventing interleaved-block corruption) and model-scoped `llama_model::~llama_model()` cleanup (zero leak, zero stale pointer reuse).
3. **Smart L3 Non-Temporal Streaming Default (`--nt-stream-max-b 1`, `ggml/src/ggml-cpu/ggml-cpu.c`)**
   - Tightens the default `LLAMA_NT_STREAM_MAX_B` threshold from `4`/`8` (`v3.5.0`) to **`1`** (`v4.0.0`).
   - Non-temporal streaming (`_MM_HINT_NTA`) now fires strictly on single-token (`B == 1`) decode and MTP drafts — keeping Zen 5's `64 MiB` L3 cache clean for `SF1Bit` sign tables (`64.56 MB` Qwen4 / `79.92 MB` GLM-5.3), KV cache, and recurrent SSM/GDN states — while unlocking L2/L3 shared-weight reuse across `B >= 2` speculative verification batches.
   - Proven on both `GLM-5.3-Flash 194B` (`226.8s` vs `230.3s` old NTA vs `230.0s` NTA-off) and `Qwen4-35B-A3B Q8-Smart` (`89.1s` vs `89.5s` NTA-off, `5p 21.67` vs `21.46`). Override anytime via `--nt-stream-max-b N` or `LLAMA_NT_STREAM_MAX_B=N`.
4. **Hardened `SF1Bit` LM-Head Concurrency & OOM Safety (`ggml/src/ggml-cpu/sf1bit_lmhead.h`)**
   - Replaces in-place `thr_cands` and `src1_q` reallocations with atomic allocate-first swap (preserving prior buffers & capacities intact on OOM instead of leaving null pointers under `ready == 1`), and adds an explicit `src1->nb[0] == sizeof(float)` contiguity guard.
5. **First-Class CLI Flags (`common/arg.cpp`)**
   - `--sparse-relu2 off|down|full` (env `MODCHIP_SPARSE_RELU2`): default `off` (`0 B` RAM, zero overhead on non-ReLU models like Qwen4/GLM-5.3); `down` enables zero-RAM-bloat `W_down^T` sparse AXPY; `full` enables both 1-bit `W_up` screening and `W_down^T` sparse AXPY.
   - `--nt-stream-max-b N` (env `LLAMA_NT_STREAM_MAX_B`, default `1`): controls the Smart-L3 non-temporal weight streaming batch ceiling.

### Verified Benchmarks (`Ryzen 9 9955HX`, 16C Zen 5, 0 GPU, `Swap = 0 B`)

#### A. `Nemotron-24B REAP96` (`ReLU^2` MoE) — Live Speed, Real Wall-Clock & Exact `B=1` 131K-Vocab KLD

| Configuration | Model | `tg tok/s` (`Δ`) | `pp tok/s` | Fixed Wall (`Δ`) | RSS | Live `B=1` PPL (`Δ`) | `Med_KLD` (`Top-1`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `O1_ORIG_STOCK` | Orig 14 GB | `17.45` (`+0.0%`) | `134.4` | `22.89s` (`+0.0%`) | `14.26 GB` | `3.6389` (`+0.000%`) | `0.000000` (`100.0%`) |
| `O2_ORIG_DOWN_Q4` (`--sparse-relu2 down`) | Orig 14 GB | `20.76` (`+19.0%`) | `180.4` | `18.80s` (`-17.9%`) | `14.84 GB` | `3.6667` (`+0.765%`) | `0.003431` (`93.30%`) |
| `O3_ORIG_UP_DOWN_10` (`--sparse-relu2 full`) | Orig 14 GB | `22.37` (`+28.2%`) | `180.6` | `17.70s` (`-22.7%`) | `16.22 GB` | `3.6649` (`+0.715%`) | `0.003756` (`93.18%`) |
| **`O4_ORIG_V400_A10`** (`full + --sf1bit-lmhead both`) | **Orig 14 GB (zero requant!)** | **`25.47` (`+46.0%`)** | **`174.2`** | **`16.08s` (`-29.8%`)** | **`16.28 GB`** | **`3.6649` (`+0.715%`)** | **`0.003756` (`93.18%`)** |
| `O5_ORIG_V400_A15` (`full alpha=1.5 + sf1bit`) | Orig 14 GB | `24.62` (`+41.1%`) | `177.6` | `16.45s` (`-28.1%`) | `16.24 GB` | `3.6409*` (`+0.057%` up) | `0.001105*` (`95.78%` up) |
| `S1_SLIM_STOCK` | Slim-V4 (`Mamba2+Attn IQ4_NL`) | `20.75` (`+18.9%`) | `136.8` | `19.91s` (`-13.0%`) | `14.32 GB` | - | - |
| `S2_SLIM_DOWN_SF1` (`down + sf1bit`) | Slim-V4 | `30.27` (`+73.5%`) | `202.3` | `13.60s` (`-40.6%`) | `14.88 GB` | - | - |
| **`S3_SLIM_V400_A10`** (`full + sf1bit`) | **Slim-V4 + Full v4.0** | **`33.73` (`+93.3% / 1.93×`)** | **`200.7`** | **`12.55s` (`-45.2%`)** | **`16.32 GB`** | **`3.6885` (`+1.363%`)** | **`0.004974` (`92.06%`)** |

#### B. `Qwen4-35B-A3B Q8-Smart` (`36 GB` + `10.8 GB` Engram, `56/56 PASS`, `0.08%` A-B-A Drift) & `GLM-5.3-Flash 194B` (`35/35 PASS`)

| Model & Arm | `N_max` | NTA Policy | `5p` General | `2w` Coding/JSON | Weighted `TG` | Real Total Wall | Pass / Swap |
|---|---:|---|---:|---:|---:|---:|---|
| `Qwen4 Q8-Smart` (`Q0/Q7` A-B-A anchor) | `3` | `v4.0` Smart-L3 (`B==1`) | `22.59 t/s` | `28.84 t/s` | `25.21 t/s` | `88.95s` | `14/14`, `0 B` |
| `Qwen4 Q8-Smart` (`Q2` balanced) | `5` | `v4.0` Smart-L3 (`B==1`) | `21.71 t/s` | `31.62 t/s` (`+9.6%`) | `25.54 t/s` | **`88.1s`** | `7/7`, `0 B` |
| **`Qwen4 Q8-Smart`** (`Q4` coding peak) | **`8`** | **`v4.0` Smart-L3 (`B==1`)** | `21.67 t/s` | **`33.77 t/s` (`+17.1%`)** | **`25.95 t/s`** | `89.1s` (`35.12` JSON) | **`7/7`, `0 B`** |
| `Qwen4 Q8-Smart` (`Q6` NTA disabled) | `8` | NTA off (`0`) | `21.46 t/s` | `33.84 t/s` | `25.84 t/s` | `89.5s` | `7/7`, `0 B` |
| `GLM-5.3 194B` (`A1/A2` `v3.5` baseline) | `5` | `v3.5` old (`MAX_B=4/8`) | `8.45 t/s` | `10.39 t/s` | `9.22 t/s` | `236.8s` | `14/14`, `0 B` |
| `GLM-5.3 194B` (`B1` old NTA) | `8` | `v3.5` old (`MAX_B=4/8`) | `8.02 t/s` | `11.33 t/s` | `9.33 t/s` | `230.3s` (`-6.5s`) | `7/7`, `0 B` |
| `GLM-5.3 194B` (`B3` NTA off) | `8` | NTA off (`0`) | `7.97 t/s` | `11.36 t/s` | `9.31 t/s` | `230.0s` (`-6.8s`) | `7/7`, `0 B` |
| **`GLM-5.3 194B`** (`B2` **`v4.0` default!**) | **`8`** | **`v4.0` Smart-L3 (`B==1`)** | **`8.26 t/s`** | **`11.43 t/s` (`+10.0%`)** | **`9.41 t/s`** | **`226.8s` (`-10.0s`!)** | **`7/7`, `0 B`** |

### Quick Start (`v4.0.0` Physical DDR5 Elimination + `SF1Bit` + `RouteCrack 2.0`)

```bash
# ReLU^2 MoE (e.g. Nemotron-24B/30B — +46% on untouched GGUF, +93% on Slim-V4):
MODCHIP_PIN_CORES=1 ./llama-server-modchip-linux-x86_64-avx512 \
  -m nemotron-24b-reap96.gguf -c 16384 -t 15 -tb 15 --poll 0 --poll-batch 0 \
  --sparse-relu2 full --sf1bit-lmhead both --jinja

# Qwen4-35B-A3B Monza RS v3 Q8-Smart (Smart-L3 B==1 NTA is ON by default in v4.0.0!):
MODCHIP_PIN_CORES=1 RC_TABLES_DIR=/nonexistent ./llama-server-modchip-linux-x86_64-avx512 \
  -m Synchopate-Qwen4-35B-A3B-Monza-RS-v3-Q8-Smart-NoEngram.gguf \
  --ple Qwen4-35B-A3B-engram-MXFP4.gguf \
  -c 65536 --cache-ram 0 -t 15 -tb 15 --poll 0 --poll-batch 0 \
  -fa on -ctk q8_0 -ctv q8_0 --sealkv k4v2 \
  --spec-type routecrack2 --spec-draft-n-max 5 --sf1bit-lmhead both --jinja

# GLM-5.3-Flash 194B (Smart-L3 B==1 NTA default -> 9.41 wTG / 11.43 coding t/s, -10.0s wall-clock):
MODCHIP_PIN_CORES=1 RC_TABLES_DIR=/nonexistent ./llama-server-modchip-linux-x86_64-avx512 \
  -m GLM-5.3-Flash.gguf -c 32768 --cache-ram 0 -t 15 -tb 15 --poll 0 --poll-batch 0 \
  -fa on -ctk q8_0 -ctv q8_0 --sealkv k4v2 \
  --spec-type routecrack2 --spec-draft-n-max 8 --sf1bit-lmhead both --jinja
```

### 12 Rebuilt Static-libgomp Portable GLIBC 2.30 Linux x86_64 Binaries, Tarball & Patch (v4.0.0 SHA256SUMS)
Built on ubuntu:20.04 (`g++-10.5.0` + CMake `3.31.6`, `GLIBC <= 2.30`, static `libgomp.a` + `libstdc++.a` + `libgcc.a`, `0 %zmm` in `-avx2`, `0 vdpbf16ps` in `-avx512`, `0` dynamic `libgomp`/`libstdc++`/`libssl` dependencies, `162/162` `test-llama-archs` PASS, `4942/4942` `test-backend-ops` PASS):
- 5528fa764895418da35c6fad924f6362f0ddf98e5d45bcbf8eea993eee11e3f5  llama-modchip-v4.0.patch
- 1e480b114c832d6f53d97e971731c6edea6514a1ea40284392b9a4e428d7226d  llama-server-modchip-linux-x86_64-avx512
- f256049d066ce29b3c53faa1f2e7e8d23a23e47f3b8569bf70d4e5017a8976a2  llama-server-modchip-linux-x86_64-avx2 (and llama-server-modchip-linux-x86_64)
- 2381cd62fe35be6ae8cae728543c982adafb15b96dd6583cdb5161d8411fea70  llama-cli-modchip-linux-x86_64-avx512
- 2e6079eeade289768d931451d0f4da8dd4ed2ce20ee33f37523382ac4e90276b  llama-cli-modchip-linux-x86_64-avx2 (and llama-cli-modchip-linux-x86_64)
- 98cd99375ee9af008c414c35090ec9ccabec0541e44c29840c7fedd1f572002c  llama-bench-modchip-linux-x86_64-avx512
- eefe54c4ddaace48b682ffcf77a1de562e2c2cc1a988f2722f62cceefdc1a231  llama-bench-modchip-linux-x86_64-avx2
- f204c9675f0915f7127d3079d0c677455eb4744ba9f16d3f0f9bedd87ab0c50b  llama-perplexity-modchip-linux-x86_64-avx512
- fd7e5a7dd12f801a2bba6c14885466649be5258de1a7f47440f9e5c3a74bf55e  llama-perplexity-modchip-linux-x86_64-avx2
- cfb06675e7acd2d48f819cbb849750132a46b5818cf4de8a8dcf2d3aaf079878  llama-quantize-modchip-linux-x86_64-avx512
- b0dc95562ee318252be3caf10251951487e30e333ecb35e00310ee08d708c724  llama-quantize-modchip-linux-x86_64-avx2
- dcc8c96709ea0d1d54a892c1e690973ded886b8348de52ab7fe81ab3286f7836  llama-modchip-v4.0.0-linux-x86_64.tar.gz

---

## v3.5.0 - Universal Stockfish 2-Stage 1-Bit Sign-Screen LM Head (`--sf1bit-lmhead`) & Adaptive `RouteCrack 2.0` + Stockfish-PVS Stem

> **Verified Pure-CPU Peak Throughput (`Ryzen 9 9955HX`, 0 GPU):** `Qwen4-35B-A3B-MaxQ-16GB` **`44.02 tok/s`** (`+49.0%` vs `v3.4.0` `29.54`, `52.40` Python) and **`46.74 tok/s`** (`52.61` LRU, `5/5 PASS`) with `--sealkv k4v2`; `AVX2` build **`38.01 tok/s`** (`+19.3%`, `0` `%zmm`); `Qwen4-35B-A3B-Q8-Smart` **`23.29 tok/s`** (`+22.3%` vs `19.04`, `5/5 PASS`); `GLM-5.3-Flash` (`194.2B` GGUF, `0 B` swap) **`8.07 tok/s`** (`+18.2%` vs `6.83`, `8.03` warm 5-probe A-B-A mean, `8.15` peak, `5/5 PASS`).
> **Raw Benchmark JSON:** [`benchmarks/results/qwen4_glm53_sf1bit_v35.json`](benchmarks/results/qwen4_glm53_sf1bit_v35.json)

### What's New in v3.5.0

1. **Universal Stockfish 2-Stage 1-Bit Sign-Screen LM Head (`--sf1bit-lmhead off|mtp|both`, `ggml/src/ggml-cpu/sf1bit_lmhead.h`)**
   - Accelerates giant-vocabulary (`V >= 65,536`, e.g. `248K` Qwen4/Qwen3.8 and `155K` GLM-5.3) CPU `output.weight` projections (`350–674 MB` per token) without changing GGUF weights or quant formats.
   - **Stage 1 (1-bit XNOR + POPCNT screen):** Builds an in-RAM 1-bit sign index + row-norm table once on first call (`64.56 MB` in `~26 ms` for `248K x 2048` Qwen4; `79.92 MB` in `~36 ms` for `155K x 4096` GLM-5.3) and scores all `V` vocabulary rows in `~1.0–1.5 ms` using native `AVX-512BW`, `AVX2`, or portable scalar kernels (`1600/1600` standalone SIMD parity trials bit-exact across `scalar`, `avx2`, and `avx512bw`).
   - **Stage 2 (exact full-precision re-score):** Re-evaluates the exact top-256 shortlisted rows directly against the original quantized `output.weight` rows (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `F16`, `BF16`, `F32`, plus repacked `Q8_0`/`Q4_K` buffers via `repack.cpp`).
   - **Modes & Honest Trade-Off Disclosure:**
     - `--sf1bit-lmhead off` *(default)*: 100% unchanged upstream LM-head execution.
     - `--sf1bit-lmhead mtp` *(strict lossless target)*: Applies 2-stage screening **only** to the MTP draft context (`LLAMA_CONTEXT_TYPE_MTP`); the target verifier computes all `V` exact logits (`Qwen4-16GB`: `29.54 -> 40.20 tok/s`, `9.95 -> 1.71 ms/draft`; `GLM-5.3 194B`: `6.83 -> 7.69 tok/s`, `14.74 -> 5.46 ms/draft`). Recommended whenever strict grammar constraints, full-vocabulary logprobs, or extreme tail sampling (`top_p > 0.99`, high temperature) are needed.
     - `--sf1bit-lmhead both` *(maximum throughput)*: Applies 2-stage screening to both MTP draft and `B <= 6` target decode batches (`Qwen4-16GB`: **`44.02 tok/s`** 3-probe / **`46.74 tok/s`** 5-probe `--sealkv k4v2`; `Q8-Smart`: **`23.29 tok/s`**; `GLM-5.3`: **`8.07 tok/s`**). Target logits outside the top-256 exact shortlist are filled with `-1e30f`, so `both` is an exact top-256 shortlist approximation (not full-vocab lossless). On greedy/standard top-k/top-p sampling, `mtp` vs `both` produced bit-identical outputs across `3/3` Qwen4-16GB AVX-512 probes, `3/3` Qwen4-16GB AVX2 probes, `5/5` Q8-Smart probes, and `3/3` GLM-5.3 probes.
2. **Adaptive `RouteCrack 2.0` + Stockfish-PVS Fast-Stem Horizon (`common/rc_arbiter_l1.h`, `common/rc_routecrack2.h`, `common/speculative.cpp`)**
   - Adds `kRC2SF1BitLightMoEArbiter` (`832 B` L1-resident profile) paired with quantization-invariant heavy-MoE detection (`n_params > 70B`, keeping `Qwen4-Q8-Smart` `56.4B` on the fast stem while keeping `194B` GLM-5.3 conservative), self-terminating multi-step MTP stem probing, and Stockfish-PVS killer-token promotion when a top-1 MTP draft is refuted by the transposition table.
3. **Hardening & Upstream-Adjacent Fixes (`ggml-cpu.c`, `llama-graph.cpp`, `sf1bit_lmhead.h`)**
   - Fixes a latent `ggml-cpu.c` edge case where cached MoE expert IDs (`g_tls_mmid_ids_valid`) with `i02 == -1` skipped zeroing `dst`.
   - Moves SF1BIT op metadata to collision-free `op_params[14..15]` (avoiding `ggml_prec_get_src(1)` at `op_params[3]`), adds cross-context serialization (`pthread_mutex_t` / `SRWLOCK`), OOM-safe index builds, NaN/Inf input clamping, and MSVC portability wrappers.

### Verified Benchmarks (`Ryzen 9 9955HX`, 16C Zen 5, 0 GPU, `Swap = 0 B`)

| Model & Suite | `v3.4.0` (`off`) | `v3.5.0` (`--sf1bit-lmhead mtp`) | `v3.5.0` (`--sf1bit-lmhead both`) | Gain vs `v3.4.0` | Parity (`mtp` vs `both`) |
|---|---:|---:|---:|---:|---|
| **`Qwen4-35B-A3B MaxQ-16GB`** (AVX-512, no-spec) | `19.89 t/s` | - | **`22.16 t/s`** | `+11.4%` | `3/3` bit-exact vs `off` |
| **`Qwen4-35B-A3B MaxQ-16GB`** (AVX-512, 3-probe `rc2 n5`) | `29.54 t/s` (`9.95 ms/d`) | `40.20 t/s` (`1.71 ms/d`) | **`44.02 t/s`** (`52.40` Py, `1.68 ms/d`) | **`+49.0%`** | `3/3` bit-identical |
| **`Qwen4-35B-A3B MaxQ-16GB`** (AVX-512, 5-probe `rc2 + SealKV k4v2`) | - | - | **`46.74 t/s`** (`52.61` LRU, `49.05` Math) | `5/5 PASS` | `5/5` functional PASS |
| **`Qwen4-35B-A3B MaxQ-16GB`** (AVX2 build, `0 %zmm`, 3-probe `rc2 n5`) | `31.85 t/s` (`7.27 ms/d`) | `36.39 t/s` (`2.39 ms/d`) | **`38.01 t/s`** (`2.37 ms/d`) | **`+19.3%`** | `3/3` bit-identical |
| **`Qwen4-35B-A3B Q8-Smart`** (5-probe `rc2 + SealKV k4v2`, `n3`) | `19.04 t/s` (`10.38 ms/d`) | `20.32 t/s` (`n5`, `2.29 ms/d`) | **`23.29 t/s`** (`24.22` Py, `2.72 ms/d`) | **`+22.3%`** | `5/5` bit-identical, `5/5 PASS` |
| **`GLM-5.3-Flash` (`194.2B` GGUF)** (3-probe `rc2`, `0 B` swap) | `6.83 t/s` (`14.74 ms/d`) | `7.69 t/s` (`5.46 ms/d`) | **`8.07 t/s`** (`5.42 ms/d`) | **`+18.2%`** | `3/3` bit-identical across all 3 |
| **`GLM-5.3-Flash` (`194.2B` GGUF)** (5-probe warm A-B-A `SealKV k4v2`) | `7.52 t/s` (`15.65 ms/d`) | - | **`8.03 t/s`** mean (`8.15` peak, `5.47 ms/d`) | **`+6.8%` warm** | `5/5 PASS`, `0 B` swap |

### Quick Start (`v3.5.0` `--sf1bit-lmhead` + `RouteCrack 2.0` + `SealKV`)

```bash
# Qwen4-35B-A3B MaxQ-16GB-AllInOne (up to 44-46.7 tok/s pure CPU):
MODCHIP_PIN_CORES=1 RC_TABLES_DIR=/nonexistent ./llama-server-modchip-linux-x86_64-avx512 \
  -m Synchopate-Qwen4-35B-A3B-MaxQ-16GB-AllInOne.gguf \
  -c 32768 -t 15 -tb 15 --poll 0 --poll-batch 0 -b 512 -ub 512 \
  -fa on -ctk q8_0 -ctv q8_0 --sealkv k4v2 --cache-ram 0 \
  --spec-type routecrack2 --spec-draft-n-max 5 --sf1bit-lmhead both --jinja

# Qwen4-35B-A3B Q8-Smart (23.3-24.1 tok/s pure CPU; use --sf1bit-lmhead mtp for strict grammars/logprobs):
MODCHIP_PIN_CORES=1 RC_TABLES_DIR=/nonexistent ./llama-server-modchip-linux-x86_64-avx512 \
  -m Synchopate-Qwen4-35B-A3B-Q8-Smart.gguf --ple Qwen4-35B-A3B-engram-MXFP4.gguf \
  -c 32768 -t 15 -tb 15 --poll 0 --poll-batch 0 -b 512 -ub 512 \
  -fa on -ctk q8_0 -ctv q8_0 --sealkv k4v2 --cache-ram 0 \
  --spec-type routecrack2 --spec-draft-n-max 3 --sf1bit-lmhead both --jinja
```

### 12 Rebuilt Static-libgomp Portable GLIBC 2.30 Linux x86_64 Binaries, Tarball & Patch (v3.5.0 SHA256SUMS)
Built on ubuntu:20.04 (`g++-10.5.0` + CMake `3.31.6`, `GLIBC <= 2.30`, static `libgomp.a` + `libstdc++.a` + `libgcc.a`, `0 %zmm` in `-avx2`, `0 vdpbf16ps` in `-avx512`, `0` dynamic `libgomp`/`libstdc++`/`libssl` dependencies, `162/162` `test-llama-archs` PASS, `4942/4942` `test-backend-ops` PASS):
- beb8052d9c1c1caa80923a5082da4ff106ecbb42d067d762239af0e1dee749a6  llama-modchip-v3.5.patch
- 8abcc044f38e33936d3dccae843b34a5089b5dca4299feb730809dc2cc652799  llama-server-modchip-linux-x86_64-avx512
- d0d7f8bf19cfa390453d7cb5cee32653253d5792821c31d449e26c8cf5b617bb  llama-server-modchip-linux-x86_64-avx2 (and llama-server-modchip-linux-x86_64)
- bca3991a1acdecc85a4049ac467bda89bb869c08bbd43d8423d25cbd6478eca7  llama-cli-modchip-linux-x86_64-avx512
- 7f4b6817a32a9075bf6795f3efdf128e36db633d6a1f79e313c773ac9ee3eae2  llama-cli-modchip-linux-x86_64-avx2 (and llama-cli-modchip-linux-x86_64)
- dc07f931b07a37515c30d845a48ba33cf5becc4f150c58d70c54170c868b4ec6  llama-bench-modchip-linux-x86_64-avx512
- 6518d45a5624ec9b38caa0db497e9e210f0521c8d0845253a788fc234ce3666e  llama-bench-modchip-linux-x86_64-avx2
- 43cdf6204fbc13ab420ef4643fd6671108645fc30863bd4876ef3e114b5695c0  llama-perplexity-modchip-linux-x86_64-avx512
- 755ffc20e5d91da2a61f9dc6344142ee28c65fb758b7dc56b3cc4b4e1402722b  llama-perplexity-modchip-linux-x86_64-avx2
- 193fc73dd5a92d0e21dfc1793179da1af068a8df78a38a749d676f4c82afbcee  llama-quantize-modchip-linux-x86_64-avx512
- e3994c43e5d41201900d626acd0fe93f4e5e1758882558cd32cbdc5f3b2a5271  llama-quantize-modchip-linux-x86_64-avx2
- 435743f8ff12db04c77e0ccae09f2eefece116a78455933e6722e10d36079cb2  llama-modchip-v3.5.0-linux-x86_64.tar.gz

---

## v3.4.0 - Native Pure-CPU Qwen4 Loop Adapter (T=2/T=3 + HanaLLM B2+ Pullback), Upstream PR #33873 QSA Bypass (+ ggml-alloc Fix), MTP Vocab Trim & Multi-Slot SealKV Fix

> **1-Click Qwen4-35B-A3B Single-File AllInOne & Modular GGUFs:** [**Synchopate/Qwen4-35B-A3B-MaxQ-GGUF**](https://huggingface.co/Synchopate/Qwen4-35B-A3B-MaxQ-GGUF) | **Uncensored Line:** [**Synchopate/Qwen4-35B-A3B-MaxQ-Abliterated-GGUF**](https://huggingface.co/Synchopate/Qwen4-35B-A3B-MaxQ-Abliterated-GGUF)
> **Compatible Loop Adapter Weights:** [**sliderforthewin/Looped-Qwen4-35B-A3B**](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (loads unmodified default_t3 safetensors bundles directly; pure CPU verified, GPU backends not yet tested)

### What's New in v3.4.0

1. **Native Pure-CPU Qwen4 Loop Adapter (--loop-adapter, --loop-passes, --loop-pullback, --loop-cd-omega, --loop-cd-ref)**
   - Runs looped-transformer Core passes (L12..L27, 16 layers looped -> effective 56L at T=2, effective 72L at T=3) directly inside llama-server, llama-cli, and llama-perplexity using unmodified @sliderforthewin Looped-Qwen4-35B-A3B safetensors bundles (44.81 MiB F32 weights buffer at T=3, 44.50 MiB at T=2 + B2+), with isolated per-pass Core KV/GDN/Indexer caches and full compatibility with --sealkv k4v2 and --spec-type routecrack2.
   - **HanaLLM B2+ Per-Stream Pullback (--loop-pullback b2plus or c0,c1,c2,c3):** Implements the 4-parameter per-stream depth pullback R_out[s] = h_T[s] + c_s * (h_T[s] - h_{T-1}[s]) with c = [-0.380894, -0.435584, -0.400372, -0.216942] (credit: [HanaLLM, MIT](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/discussions/5)), verified 0.000e+00 max abs error vs reference.
2. **Upstream ggml-org/llama.cpp PR #33873 Lossless QSA Prefix-Mask Bypass**
   - Integrates [ggml-org/llama.cpp#33873](https://github.com/ggml-org/llama.cpp/pull/33873) (credit: @abdelkareemkobo) to bypass redundant QSA Lightning Indexer scoring, top-k, and mask scatter while all live k-pools fit inside indexer_top_k (2048 tokens), while keeping raw and pooled keys updated for exact transitions past 2048.
   - Adds causal_attn and indexer_kpool_by_order guards, explicit can_reuse bypass-topology checks, and an A/B toggle (LLAMA_MODCHIP_QSA_NO_BYPASS=1).
3. **Upstream ggml-alloc.c Orphan-Leaf Reallocation Fix (3711324)**
   - Fixes a stale/undersized leaf allocation and assert crash exposed when PR #33873 runs alongside Qwen4 MTP speculative decoding: ggml_gallocr_needs_realloc() validated graph->nodes and node->src but skipped graph->leafs. When n_pool grew across a kpool_pad step inside graph_mtp, bypassed pool leaves were reused at their smaller prior allocation and corrupted the adjacent inp->tokens leaf (-67044352), tripping GGML_ASSERT in ggml_compute_forward_get_rows. Validating graph->leafs[i] against leaf_allocs[i].leaf restores the ggml_gallocr_init_tensor invariant (zero unexpected graph reallocs observed across our full suite).
4. **Multi-Slot SealKV QSA Crash Fix (1e7683a / d2413cd)**
   - Fixes a v3.3.0 crash under -np > 1 --no-kv-unified --sealkv k4v2 where build_attn_qsa reshaped the QSA mask using total allocated streams instead of active ubatch streams. Sequential -np 2 --no-kv-unified verified bit-identical to -np 1; concurrent -np 2 (--no-kv-unified and --kv-unified regression test) verified leak-free at T=3 --sealkv k4v2.
5. **MTP Vocab Trim (--mtp-vocab-trim N) for Qwen4 Speculative Drafting**
   - Optional LM-head row trim on the Qwen4 MTP draft head (--mtp-vocab-trim 65536 / 98304 speeds up Q8-Smart decode by +7% to +8% in single-run sweeps with minimal or zero acceptance drop).

### Verified Benchmarks (Single-Tenant Pure CPU, Ryzen 9 9955HX, -t 15 -tb 15 --poll 0 --poll-batch 0 -b 512 -ub 512 -fa on -ctk q8_0 -ctv q8_0 --sealkv k4v2 --cache-ram 0 --spec-draft-n-max 3)

#### 1. MaxQ-16GB-AllInOne (17.43 GB GGUF) - Filled-Context Memory & Throughput

| Context (prompt_n) | Mode | Speculation | Prefill (tok/s) | Decode (tok/s) | VmHWM (GiB) | RssAnon (GiB) |
|---|---|---|---:|---:|---:|---:|
| 4096 (37) | T=1 | none / routecrack2 | 100.21 / 88.75 | 20.58 / **26.03** (+26.5%) | 8.38 / 8.80 | 0.87 / 0.99 |
| 4096 (37) | T=2 | none / routecrack2 | 74.68 / 67.93 | 15.40 / **20.71** (+34.5%) | 8.57 / 9.06 | 1.02 / 1.18 |
| 4096 (37) | T=2 + B2+ | none / routecrack2 | 75.46 / 69.41 | 15.06 / **19.69** (+30.7%) | 8.23 / 9.13 | 1.02 / 1.18 |
| 4096 (37) | T=3 (72L) | none / routecrack2 | 58.89 / 52.67 | 12.03 / **16.72** (+39.0%) | 8.73 / 9.28 | 1.12 / 1.31 |
| **32768 (8,488)** | T=1 | routecrack2 | 183.64 | **24.18** | **11.29** | 1.62 |
| **32768 (8,488)** | T=2 | routecrack2 | 132.74 | 18.09 | 11.48 | 1.91 |
| **32768 (8,488)** | T=2 + B2+ | routecrack2 | 132.78 | 17.69 | 11.54 | 1.93 |
| **32768 (8,488)** | **T=3 (72L)** | routecrack2 | 104.23 | **15.28** | **11.74** (+0.45 GiB) | 2.14 |

At 32K context filled with 8,488 real prompt tokens, T=3 (effective 72L) uses 11.74 GiB peak process RSS (VmHWM) on the test host (+0.45 GiB over T=1) at 15.28 tok/s pure CPU. Speculative RouteCrack 2.0 yields a larger relative gain at T=3 (+39.0%) than T=1 (+26.5%), likely because the costlier 3-pass target makes multi-token verify batching more valuable per draft step.

#### 2. Perplexity (WikiText-2, --sealkv k4v2)

| Model | Window | T=1 | T=2 | T=2 + B2+ | T=3 |
|---|---|---:|---:|---:|---:|
| Q8-Smart + engram-MXFP4 | 30 x 512 | 6.0349 ± 0.1770 | 6.0572 ± 0.1783 | 6.0466 ± 0.1777 | 6.0424 ± 0.1776 |
| Q8-Smart + engram-MXFP4 | 4 x 4096 (>2048 QSA) | 5.6507 ± 0.1562 | - | - | 5.6280 ± 0.1554 |
| MaxQ-16GB-AllInOne | 30 x 512 | 7.1452 ± 0.2183 | 7.1686 ± 0.2196 | 7.1446 ± 0.2187 | 7.1614 ± 0.2193 |

*All PPL differences across T=1, T=2, T=2 + B2+, and T=3 sit within the reported standard errors (±0.16 to ±0.22).*

#### 3. --mtp-vocab-trim Sweep (Q8-Smart, RouteCrack 2.0, 547 prompt -> 256 gen, single run per setting)

| --mtp-vocab-trim | Decode (tok/s) | Delta vs 0 | Draft Accepted / Generated |
|---:|---:|---:|---:|
| 0 (full 248K) | 16.57 | baseline | 125 / 174 (71.8%) |
| 32768 | 17.43 | +5.2% | 117 / 187 (62.6%) |
| 65536 | 17.90 | +8.0% | 123 / 177 (69.5%) |
| 98304 | 17.73 | +7.0% | 125 / 174 (71.8%) |

#### 4. Verification Summary
- **Loop math unit parity:** 22 / 22 PASS across reference fixtures (mlx/sushi max_abs <= 1.907e-6, nodrms <= 4.768e-7, b2plus_pullback max_abs = 0.000e+00, plus negative CLI and manifest validation).
- **PR #33873 bypass parity:** 9 / 9 EXACT_MATCH=True across T=1 -fa on --sealkv k4v2, T=1 -fa off (F32 mask), and T=3 --sealkv k4v2 on short_bypass (35 tok), mid-decode decode_cross_2048 (1989 -> 2117 tok), and cross_2048 (3839 tok). On our AVX-512 test host, single-run throughput delta was -2.2% to +1.6% decode and -5.8% to +4.6% prefill (within the single-run noise band).
- **Multi-slot (-np 2 --sealkv k4v2 at T=3):** Sequential -np 2 --no-kv-unified bit-identical to -np 1; concurrent -np 2 (--no-kv-unified and --kv-unified regression test) pass with zero cross-slot contamination.
- **Small directional task slice (IT150 + HumanEval12):** Accuracy deltas across T=1 / T=2 / T=2+B2+ / T=3 sit within overlapping 95% Wilson CIs (Q8-Smart: IT150 107 -> 111 / 108 / 111, HE12 10/12 across all four; MaxQ-16GB: IT150 105 -> 109 / 107 / 105, HE12 9/12 across all four). In this single n=12 run on Q8-Smart, --loop-pullback b2plus removed T=2's one truncation (1 -> 0) and cut wall time by 41.9% (556.3s -> 323.4s).

### Quick Start (T=3 or T=2 + B2+ Pure CPU)

```bash
# Effective 72-layer Qwen4 at 32K context (11.74 GiB peak process RSS on test host):
./llama-server \
  -m Synchopate-Qwen4-35B-A3B-MaxQ-16GB-AllInOne.gguf \
  --loop-adapter /path/to/Looped-Qwen4-35B-A3B/default_t3 --loop-passes 3 \
  -c 32768 -t 15 -tb 15 --poll 0 --poll-batch 0 -b 512 -ub 512 \
  -fa on -ctk q8_0 -ctv q8_0 --sealkv k4v2 --cache-ram 0 \
  --spec-type routecrack2 --spec-draft-n-max 3 --jinja

# Faster 56-layer mode with HanaLLM B2+ per-stream pullback:
./llama-server \
  -m Synchopate-Qwen4-35B-A3B-MaxQ-16GB-AllInOne.gguf \
  --loop-adapter /path/to/Looped-Qwen4-35B-A3B/default_t3 --loop-passes 2 --loop-pullback b2plus \
  -c 32768 -t 15 -tb 15 --poll 0 --poll-batch 0 -b 512 -ub 512 \
  -fa on -ctk q8_0 -ctv q8_0 --sealkv k4v2 --cache-ram 0 \
  --spec-type routecrack2 --spec-draft-n-max 3 --jinja
```

### Credits
- **@sliderforthewin** - [Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) adapter architecture & weights
- **@HanaLLM** - B2+ per-stream pullback analysis & coefficients (MIT, [Looped-Qwen4-35B-A3B#5](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/discussions/5))
- **@abdelkareemkobo** - Lossless QSA prefix-mask bypass ([ggml-org/llama.cpp#33873](https://github.com/ggml-org/llama.cpp/pull/33873))

### 12 Rebuilt Static-libgomp Portable GLIBC 2.30 Linux x86_64 Binaries, Tarball & Patch (v3.4.0 SHA256SUMS)
Built on ubuntu:20.04 (g++-10.5.0 + CMake 3.28.6, GLIBC <= 2.30, static libgomp.a + libstdc++.a + libgcc.a, 0 %zmm in -avx2, 0 vdpbf16ps in -avx512, 0 dynamic libgomp/libstdc++/libssl dependencies, embedded Web UI):
- 7e40984b83d0d2b14fb5a463a220f8eb59931bebe49b757071a8c4ecbfdb375b  llama-modchip-v3.4.patch
- 7dde61ee3996deac8461efb44872c7dc480bc5f661694a728e7d86f8ad7b952e  llama-server-modchip-linux-x86_64-avx512
- f42d60bf90178dd8e0770bd095183df4fc727fd2a2449174fc3148eeb47c803c  llama-server-modchip-linux-x86_64-avx2 (and llama-server-modchip-linux-x86_64)
- 6e012a345d0d1093d2958c22ac5e603212d915714c1b12cb554815d4967115dc  llama-cli-modchip-linux-x86_64-avx512
- 4296cc71d26e28031f4963fc2a692d10090df9cea6007e79c674d6587cb012c1  llama-cli-modchip-linux-x86_64-avx2 (and llama-cli-modchip-linux-x86_64)
- 8b475c396c9cb99ef83a324ebd2175be96910e6e46cce64b35d2dd493354a3a3  llama-bench-modchip-linux-x86_64-avx512
- c92342397c6feb66f75fe87670785d3f0a439b1c40e31242604b5a82db2132cc  llama-bench-modchip-linux-x86_64-avx2
- 05e3028bf70e61b8f58cfb0fe8bc257baad00fbdbb74fcdf6f696ec491ec6f2e  llama-perplexity-modchip-linux-x86_64-avx512
- be7fc596ae2868c925e8a53d43a2b0f782ec7e6e39e65e87217c2d454d90e689  llama-perplexity-modchip-linux-x86_64-avx2
- 4a68f0af8514dc4d5c8cab47cd7369a65a99fff510648eea30fec4aeb6b0d014  llama-quantize-modchip-linux-x86_64-avx512
- c82eb767c1e916c0af18e5e5c14bfd4be7bd4a0b8f74aaec1f4cf011f3d92d52  llama-quantize-modchip-linux-x86_64-avx2
- 47f84796cb13f0167a63f3b1229d95861e0120a1bd0505dda354e676fe39525c  llama-modchip-v3.4.0-linux-x86_64.tar.gz

---

## `v3.3.0` — Day-Zero `Qwen4-35B-A3B` CPU Engine (`+28.0%` Prefill, `+55.2%` Decode w/ `SealKV` + `RouteCrack 2.0`), Native CPU `SealKV` on `QSA`, Drop-In `--ple` Engram Shards & `llama.cpp @ 017c3a785` (`b12981`) Rebase

**Release Date:** December 2026  
**Highlights:**
1. **Day-Zero `Qwen4-35B-A3B` (`qwen4exp`) CPU Acceleration (`patches/llama-modchip-v3.3.patch`, rebased onto `ggml-org/llama.cpp @ 017c3a785` / `b12981`, [`JSON`](benchmarks/results/qwen4_35b_modchip_v33.json)):**
   - **AVX-512 Hyper-Connection & Lightning Indexer Fast Paths:** Adds AVX-512 `dsv4_hc_pre`/`dsv4_hc_post` kernels plus early `-inf` skip in the `Qwen4` Lightning Indexer (active by default with zero config).
   - **Zero-Leak Automatic Host `hc_*` BF16/F16 → `Q8_0` Repack (`MODCHIP_HC_QUANT=q8_0` default, override `off`):** Automatically repacks `qwen4exp` Hyper-Connection projection tensors on host load using RAII `std::unique_ptr<uint8_t[]>` (`684.7 MB → 363.8 MB`, `-46.9%` HC bandwidth), verified **0 leaks / 0 UB** under ASan + UBSan (`38/38` `test-quantize-fns` PASS).
   - **Zero-Config Measured Speed & Quality (`Ryzen 9 9955HX`, 16C Zen 5, 0 GPU, `Qwen4-35B-A3B-Q4_K_M`):**
     - `llama-bench`: **`pp512 = 239.10 ± 2.10 tok/s`** (**`+28.0%`** vs. upstream stock `186.78 tok/s`), **`tg128 = 17.17 ± 0.08 tok/s`** (vs. `15.99 tok/s`).
     - Portable `GLIBC <= 2.30` binary live smoke: `-avx512` **`226.74 ± 1.04 pp512 / 16.77 ± 0.15 tg64`**; `-avx2` (`ZMM=0`) **`177.07 ± 3.89 pp512 / 17.14 ± 0.29 tg64`**.
     - `MMLU-300` (4-way logprob): **`254/300 (84.67%)`**, Blind-250 **`211/250`**, 4-way NLL **`0.4995`** (beats upstream stock `253/300 = 84.33%`, `209/250`, NLL `0.5167`).
2. **Native CPU `SealKV` (`--sealkv k4v4|k4v2|k2v2`) Wired Directly into `Qwen4` `QSA` Sparse Attention (`src/llama-sealkv.h`, `src/models/qwen4exp.cpp`, `src/llama-kv-cache.cpp`):**
   - Ports native CPU `SealKV` onto `017c3a785` and wires it into `qwen4exp::graph::build_attn_qsa` with a null-buffer guard on hybrid `v_idxs`/`k_idxs` (`llama_kv_cache::set_input_{k,v}_idxs`) and silenced spurious warnings on indexer/shared caches.
   - **Verified on 10-Chunk WikiText-2 + 10,477-Token Needle-in-a-Haystack + `RouteCrack 2.0` (`Qwen4-35B-A3B-Q4_K_M`, 0 GPU):**
     - `Q8_0` KV + `RC2`: `PPL10 = 8.2216`, `3×256 = 21.74 t/s`, `NIAH(10,477) = PASS`, `pp = 112.4`, `tg = 22.75 t/s`.
     - `SealKV k4v4` + `RC2`: `PPL10 = 8.3060`, `3×256 = 21.89 t/s`, `NIAH = PASS`, `pp = 125.9 (+12.0%)`, `tg = 23.24 t/s`.
     - **`SealKV k4v2` + `RC2` (3× smaller KV):** **`PPL10 = 8.2182`** (beats `Q8_0`!), `3×256 = 21.74 t/s`, `NIAH = PASS`, **`pp = 126.3 (+12.4%)`**, `tg = 23.00 t/s`.
     - **`SealKV k2v2` + `RC2` (4× smaller KV vs `Q8_0` / 8× vs `F16`):** `PPL10 = 8.3341`, `3×256 = 21.83 t/s`, `NIAH = PASS`, `pp = 123.3 (+9.7%)`, **`tg = 24.75 t/s`** (**`+8.8%`** vs `Q8_0` KV, **`+55.2%`** vs upstream stock `15.95 t/s`!).
3. **Drop-In `--ple` Engram Shards Breaking the `QK_K=256` Wall on `Qwen4-35B-A3B` (`per_layer_token_embd.weight`, `160,003,584 × 128`):**
   - Because `Qwen4`'s `d_ple = 128` is incompatible with `QK_K = 256` K-quants, stock quantizers stall at `11.52 GB` (`IQ4_NL`) or `14.08 GB` (`Q5_0`). Our forged drop-in `--ple` shards override `per_layer_token_embd.weight` on ANY `Qwen4-35B-A3B` GGUF:
     - **`Qwen4-35B-A3B-engram-SignedQ2_0.gguf`** (`5.760 GB`, `-50.0%` vs Unsloth `IQ4_NL`, **100% stock `llama.cpp` compatible**, `SHA256 = e51a7ae9861c811807b1996031257c8570d8cfb0f8e67f44c9e5f011c358b399`): `WT2 PPL30 = 6.1758`, `MMLU-300 = 252/300 (84.00%)`, `RC2+SealKV k4v2 = 22.77 t/s`.
     - **`Qwen4-35B-A3B-engram-VQ3_64.gguf`** (`7.680 GB`, `-33.3%` vs Unsloth, `-45.5%` vs `Q5_0`, `SHA256 = aebbd964d320f07fa580e8aaca1707d7820387448a54c57a5dc2b8413c8e2aeb`): `WT2 PPL30 = 6.1508`, **`MMLU-300 = 254/300 (84.67%)`** (ties `14.08 GB Q5_0`!), `RC2+SealKV k4v2 = 22.10 t/s`.
     - **`Qwen4-35B-A3B-engram-MXFP4.gguf`** (`10.880 GB`, `-5.6%` vs Unsloth, **100% stock `llama.cpp` compatible**, `SHA256 = c65d0bb9b001af02722ead451f773f3ecb3ac1a6c04270e73b6bfd6b52602485`): **`WT2 PPL30 = 6.1176`** (beats `14.08 GB Q5_0` `6.1248`/`6.1403`!), **`MMLU-300 = 257/300 (85.67%)`**, Blind-250 **`213/250 (85.20%)`**, NLL **`0.4930`**, `RC2+SealKV k4v2 = 20.83 t/s`.
   - **Head-to-Head Verified `Synchopate Qwen4-35B-A3B` 3-Tier Lineup (Baked `blk.40` MTP, FP64 Woodbury DualGram) vs. `Unsloth UD-Q4_K_XL + MTP` (`38.25 GB` disk, `27.82 GiB` peak `VmHWM`, `6.0507` PPL, `252/300` MMLU, `13.66` base / `17.31` `RC2+SealKV k4v2`; note: historical `v3.3.0` trunk digests below were superseded by Dec 7 MTP updates — see `README.md` for live SHA-256s):**
     - **`Synchopate-Q8-Smart` + `MXFP4`** (`49.11 GB` vs `62.00 GB` Unsloth `Q8_0+MTP`, `38.49 GiB` `VmHWM`, **100% stock `ggml`**, `SHA256 = 4c7d85ea2ba50311e50a3ecc4e0dcdd56eeb937607c53efeacbef82d6870017a`): **`WT2 PPL30 = 6.0275`**, **`MMLU-300 = 256/300 (85.33%)`** / Blind-250 **`213/250 (85.20%)`**, `17.06 t/s` (`3×256`), **`164.2 pp / 20.03 tg`** (`10,477`-tok NIAH `PASS`).
     - **`Synchopate-MaxQ-32GB` + `VQ3_64`** (`28.81 GB` disk `-9.44 GB`, **`22.53 GiB` `VmHWM`** `-5.27 GiB`, `SHA256 = 7ff98829516cb5704d0889ffc8c365e103bd89634fbd0ff78e223344f5cfb7c7`): `WT2 PPL30 = 6.1048`, `MMLU-300 = 250/300 (83.33%)`, **`23.83 t/s` (`+37.7%`)**, **`199.4 pp (+40.5%) / 26.78 tg (+45.8%)`** (`10,477`-tok NIAH `PASS`).
     - **`Synchopate-MaxQ-24GB` + `Signed-Q2_0`** (`22.06 GB` disk `-10.83 GB` vs `UD-Q3_K_XL+MTP`, **`18.52 GiB` `VmHWM`** `-9.28 GiB`, `SHA256 = 1f545c5b3a31f51cbc1850e80ce02b5722d9b9ad7d797754980ec3ac2e8da20d`): `WT2 PPL30 = 6.2977`, `MMLU-300 = 246/300 (82.00%)`, **`28.25 t/s` (`+63.2%`)**, **`169.6 pp / 31.52 tg (+71.6%)`** (`10,477`-tok NIAH `PASS`).
   - **Zero prior Fleet GGUF regressions** — all `v3.1.1`/`v3.2.5` Fleet GGUF SHA-256s (`Qwen3.8`, `DeepSeek-V4`, `Nemotron-3.5`, `Inkling-2-Mini`) and zero-collision ABI enums (`41..45`) remain 100% intact.
4. **12 Rebuilt Static-`libgomp` Portable `GLIBC_2.30` Linux `x86_64` Binaries, Tarball & Patch (`v3.3.0` `SHA256SUMS`)**:
   - Built on `ubuntu:20.04` (`g++-10.5.0` + `CMake 3.28.6`, `GLIBC <= 2.30`, static `libgomp.a` + `libstdc++.a` + `libgcc.a`, `0` `%zmm` in `-avx2`, `0` `vdpbf16ps` in `-avx512`, `0` dynamic `libgomp`/`libstdc++`/`libssl` dependencies, embedded Web UI):
     - `792c03df9916fcd039bebbac58877e5b9a5b08f26c5599090df547c1c0356259  llama-modchip-v3.3.patch`
     - `c9a0515ec33d3e85131b3758093490564d5ae61895cca5cf5d5c8c0e0184ef77  llama-server-modchip-linux-x86_64-avx512`
     - `2aab0c4a5dda366db4ab2d2acabc008807758f42d4235fafc05761a6b66e0d82  llama-server-modchip-linux-x86_64-avx2` *(and `llama-server-modchip-linux-x86_64`)*
     - `aa0fa39b76417585346de5f7cc903491f120cde09191b81be26d27f00571f299  llama-cli-modchip-linux-x86_64-avx512`
     - `533481abf8b81749475cf4eede4fb16a2db3c9d8a557be3ecd2698ec86957969  llama-cli-modchip-linux-x86_64-avx2` *(and `llama-cli-modchip-linux-x86_64`)*
     - `64c463a4c7627f7453221d818a6fb9e5d5c9118e4e75092b7868a3040e1ded21  llama-bench-modchip-linux-x86_64-avx512`
     - `a6bf33555cb44d8a224008b10ddae17a2f6ee6bf52fcea4919745c95037b4cb6  llama-bench-modchip-linux-x86_64-avx2`
     - `882b27a45f6faf6475b59d5ebe54d3cddd7e208ff40116c8486163cb6801da27  llama-perplexity-modchip-linux-x86_64-avx512`
     - `00034e7267b476e3f297919de9f19617399e4d21bc7ed8c76ebb865a60903f8c  llama-perplexity-modchip-linux-x86_64-avx2`
     - `992d80e917ed149ab10fbcdbde652a37e80df4da7a97b27efd9c521d094ce2a2  llama-quantize-modchip-linux-x86_64-avx512`
     - `57f26416e23c3c5feae2ce603152c281a319cc58dc0d6b8317b335f3d13650e3  llama-quantize-modchip-linux-x86_64-avx2`
     - `c34d59ae205b6fd85f376dfe9139f35385c34399bbddf24e09b4768d1294aa17  llama-modchip-v3.3.0-linux-x86_64.tar.gz`

---

## `v3.2.5` — AVX2 & AVX-VNNI Batched `1×2`/`1×3`/`1×4`/`1×8` Speculative & Prefill Dot Kernels (`Q1_0`, `Q2_0`, `Q8_0`, `MXFP4`, `IQ4_NL`, `FRACTAL_64`, `VQ3_64`), `Q1_0` UBSan Fix & Portable `GLIBC<=2.30` Binaries

**Release Date:** December 2026  
**Highlights:**
1. **True AVX2 / AVX-VNNI Batched `1×2`, `1×3`, `1×4`, `1×8` Quantized Dot Kernels (`arch/x86/quants.c`, `ggml-cpu/quants.c`):**
   - Previously, `ggml_get_vec_dot_multi` dispatched `1×2`/`1×3`/`1×4`/`1×8` batched matrix-vector kernels during `RouteCrack 2.0` / `draft-mtp` speculative verification and prompt prefill, but on non-AVX-512 AVX2 CPUs (Zen 1–3, Skylake, Alder/Raptor/Meteor Lake) all 7 quantized formats (`Q1_0`, `Q2_0`, `Q8_0`, `MXFP4`, `IQ4_NL`, `FRACTAL_64`, `VQ3_64`) silently fell back to a serial `for (int k = 0; k < K; ++k)` loop that re-read and re-unpacked weights `4×`–`8×` per step.
   - Adds zero-spill single-load AVX2 (and optional `-mavxvnni` `vpdpbusd`) `1×K` batched kernels for all 7 formats (splitting `1×8` into two register-clean `1×4` passes with zero aligned SIMD loads for strict Windows PE/COFF safety), leaving all AVX-512 paths 100% untouched.
   - **Verified AVX2 Speedups & Numerical Accuracy (`-mavx2 -mfma -mf16c -mno-avx512f`, `M=2048 × K=4096`, `5,712/5,712` stress checks + `3,059/3,059` `MUL_MAT` + `1,420/1,420` `MUL_MAT_ID` PASS):**
     - `VQ3_64`: **`4.23×`** (`N=4`) / **`3.83×`** (`N=8`)
     - `FRACTAL_64`: **`1.93×`** (`N=4`) / **`1.85×`** (`N=8`)
     - `Q8_0`: **`1.87×`** (`N=4`) / **`1.24×`** (`N=8`)
     - `IQ4_NL`: **`1.64×`** (`N=4`) / **`1.39×`** (`N=8`)
     - `MXFP4`: **`1.54×`** (`N=4`) / **`1.35×`** (`N=8`)
     - `Q2_0`: **`1.42×`** (`N=4`) / **`1.45×`** (`N=8`)
     - `Q1_0`: **`1.17×`** (`N=4`) / **`1.19×`** (`N=8`)
     - *(L3-resident microbenchmark; DRAM-streaming 32 GB / 64 GB MoE workloads benefit even further from `4×` fewer weight reads during speculative verify & prefill.)*
2. **`Q1_0` AVX2 Unaligned Pointer UBSan Fix (`arch/x86/quants.c`):**
   - Replaces misaligned `(const uint32_t *) x[ib].qs` casts in `ggml_vec_dot_q1_0_q8_0` (`block_q1_0` is 18 bytes -> 2-byte aligned) with `memcpy`, achieving **0** errors under `-fsanitize=address,undefined -fno-sanitize-recover=all`.
   - **Zero GGUF checkpoint changes** — all `v3.1.1`/`v3.2.4` Fleet GGUF SHA-256s remain 100% identical.
3. **12 Rebuilt Static-`libgomp` Portable `GLIBC_2.30` Linux `x86_64` Binaries, Tarball & Patch (`v3.2.5` `SHA256SUMS`)**:
   - Built on `ubuntu:20.04` (`gcc-11/g++-11` + GNU `gas 2.38`, `GLIBC <= 2.30`, static `libgomp.a` + `libstdc++.a` + `libgcc.a`, `0` `%zmm` in `-avx2`, `0` `vdpbf16ps` in `-avx512`, `0` dynamic `libgomp`/`libstdc++`/`libssl` dependencies; runtime `AVX-VNNI` Inkling-2 FMV active inside `-avx2`):
     - `9c1e8815f71dc673bece491fa836191bb02d6f3420b372dceed995b975145760  llama-modchip-v3.2.patch`
     - `0bdd029b230539c49810ef330e44d8d9e3d294f0e7dad8ddff7122d7ca0dba70  llama-server-modchip-linux-x86_64-avx512`
     - `b3e020b79c90b6e74a0cbbf5139328b0f3c6846f4df9dc87b2b02b0d254e04a0  llama-server-modchip-linux-x86_64-avx2` *(and `llama-server-modchip-linux-x86_64`)*
     - `9b8882d9a2d06eb63c677f3134f1d867dda40868cf2ac9632cff5491f2b4d5b9  llama-cli-modchip-linux-x86_64-avx512`
     - `6f2cefe4ebde0a17f48f4806f78864199234b16bce058f0d940a8de8936562ed  llama-cli-modchip-linux-x86_64-avx2` *(and `llama-cli-modchip-linux-x86_64`)*
     - `cc12a5c421524d3677f4d013efa1ca97dc77568889c951fd716e295554583b34  llama-bench-modchip-linux-x86_64-avx512`
     - `b3f49ea43ce3160045d16a39f5c911f904deeae1bd55e5c5fac86f17746865fe  llama-bench-modchip-linux-x86_64-avx2`
     - `426ae9e60088c046a3176fb5adf1d7d2255c34caa56d101511ff4a341091328c  llama-perplexity-modchip-linux-x86_64-avx512`
     - `23fe1848171a3f987aebb724181ac60e30b20edcb3326f3569f801238f48b5d0  llama-perplexity-modchip-linux-x86_64-avx2`
     - `e252d4b064ed55d9f0c216b36942955461bd7e183365fa8a4ab37c98a6d553da  llama-quantize-modchip-linux-x86_64-avx512`
     - `d24d290280a2bfcae02ae8823f90b3d4c941ce3d85c4e3362e5f7e08f7169704  llama-quantize-modchip-linux-x86_64-avx2`
     - `75d7517bab912b4af4554507fe647878c581cf0805101c154c637654c8c6eba7  llama-modchip-v3.2.5-linux-x86_64.tar.gz`

---

## `v3.2.4` — Non-AVX-512 & Opt-In AVX-512 FlashAttention / MoE Repack Acceleration (`PR #69`, `#70`, `#65`, `#71`) & Portable `GLIBC<=2.30` Binaries

**Release Date:** December 2026  
**Highlights:**
1. **GQA-Batched FlashAttention Prefill & Decode (`ops.cpp`, `arch/x86/fa-avx2.h`, `common.h`, `ggml-cpu.c`, PR `#71` — Marco Bonaldo / `@aldonation-gif`)**:
   - Adds GQA head-group batching (`GGML_FA_GQA_MAX = 4`) for both decode (`ggml_compute_forward_flash_attn_ext_f16_gqa_chunk`) and tiled prefill (`ggml_compute_forward_flash_attn_ext_tiled`), sharing K/V loads, dequantization, and causal mask rows in L1 across up to 4 query heads per KV head (`+13.3%` long-context decode at `d=4096` on non-AVX-512 AVX2).
   - **Full AVX-512 Default Isolation + Opt-In Verification:** Active by default strictly on non-AVX-512 AVX2+FMA+F16C (`LLAMA_MODCHIP_GQA_FA=1`); AVX-512 / ARM / RISC-V / MSVC stay 100% untouched by default, with `LLAMA_MODCHIP_GQA_FA=2` verified on Zen 5 AVX-512 (`+4.6%` `pp2048`, **`+14.4%`** `tg32 @ d=4096`, `23,100/23,100` `FLASH_ATTN_EXT` cases passing across AVX2 & AVX-512).
2. **AVX2+FMA+F16C Quantized & Asymmetric KV FlashAttention (`ops.cpp`, `arch/x86/fa-avx2.h`, PR `#65` — Marco Bonaldo / `@aldonation-gif`)**:
   - Enables fused in-register AVX2 quantized V-MAD and tiled quantized/asymmetric KV prefill (`Q8_0`/`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`IQ4_NL`) on non-AVX-512 AVX2 CPUs (`+26.8%` `pp512`, `+74.5%` `pp2048` on quantized KV).
3. **4-Row MoE `MUL_MAT_ID` Repack GEMM Batching & Dynamic Chunking (`ggml-cpu/repack.cpp`, PR `#70` — Marco Bonaldo / `@aldonation-gif`)**:
   - Batches 4-row MoE `MUL_MAT_ID` tiles via repacked GEMM with dynamic heterogeneous chunking (active on non-AVX-512 by default; opt-in `LLAMA_MODCHIP_REPACK_MMID_GEMM=2` verified **`+10.0%` `pp512` / `+22.4%` `pp1024`** on Zen 5 AVX-512 MoE prefill).
4. **AVX-VNNI `8×4` Panel GEMM UBSan & Strict-Aliasing Fix (`arch/x86/quants.c`, PR `#69` — Marco Bonaldo / `@aldonation-gif`)**:
   - Eliminates C11 signed negative left-shift UB (`neg16_sum << 3` → `neg16_sum * 8`) and `int32_t*` strict-aliasing pointer casts via `memcpy` helper (`mc_load_i32_u`) in `mc_run_packed_strip_32` for strict UBSan & PE/COFF safety.
   - **Zero GGUF checkpoint changes** — all `v3.1.1`/`v3.2.3` Fleet GGUF SHA-256s remain 100% identical.
5. **12 Rebuilt Static-`libgomp` Portable `GLIBC_2.30` Linux `x86_64` Binaries, Tarball & Patch (`v3.2.4` `SHA256SUMS`)**:
   - Built on `ubuntu:20.04` (`gcc-11/g++-11` + GNU `gas 2.38`, `GLIBC <= 2.30`, static `libgomp.a` + `libstdc++.a` + `libgcc.a`, `0` `%zmm` in `-avx2`, `0` `vdpbf16ps` in `-avx512`, `0` dynamic `libgomp`/`libstdc++`/`libssl` dependencies; runtime `AVX-VNNI` Inkling-2 FMV active inside `-avx2`):
     - `2d4fcda8ca78e7dbdeebe89b24a028e66f47f06e12e034b7c9cf79b5d802a949  llama-modchip-v3.2.patch`
     - `0bdd029b230539c49810ef330e44d8d9e3d294f0e7dad8ddff7122d7ca0dba70  llama-server-modchip-linux-x86_64-avx512`
     - `3dfadf3856b6ac8d127e9da234251b729e6b136fbaf699daf92ba0b57de907f6  llama-server-modchip-linux-x86_64-avx2` *(and `llama-server-modchip-linux-x86_64`)*
     - `9b8882d9a2d06eb63c677f3134f1d867dda40868cf2ac9632cff5491f2b4d5b9  llama-cli-modchip-linux-x86_64-avx512`
     - `d895739ad87927c02673dc9f467172c903c1bae2ec3b56b60e34aacdeea2fe3b  llama-cli-modchip-linux-x86_64-avx2` *(and `llama-cli-modchip-linux-x86_64`)*
     - `cc12a5c421524d3677f4d013efa1ca97dc77568889c951fd716e295554583b34  llama-bench-modchip-linux-x86_64-avx512`
     - `cda6e2f198723ba7b9f8163fae576b64fea90704c51be29215e4a43cc4b5c78c  llama-bench-modchip-linux-x86_64-avx2`
     - `426ae9e60088c046a3176fb5adf1d7d2255c34caa56d101511ff4a341091328c  llama-perplexity-modchip-linux-x86_64-avx512`
     - `50c788a617de28cd2233be89d54af6a8b4882ad9107d8669973171d5a6562920  llama-perplexity-modchip-linux-x86_64-avx2`
     - `e252d4b064ed55d9f0c216b36942955461bd7e183365fa8a4ab37c98a6d553da  llama-quantize-modchip-linux-x86_64-avx512`
     - `1d11054ce7c8d381cc90d9847b75830aebe048abe63488754b4e19d5363d814b  llama-quantize-modchip-linux-x86_64-avx2`
     - `0493cb900dce14a7c3d362e4d3424309ec356e1e7c8a182edcde5cb03f627d0e  llama-modchip-v3.2.4-linux-x86_64.tar.gz`

---

## `v3.2.3` — Non-AVX-512 x86 Acceleration (`Inkling-2` AVX2/AVX-VNNI Runtime Fusion, AVX-VNNI `8×4` Panel GEMM, Generic AVX-512/AVX2 SIMD Helpers), Nix Flake & CLI Fixes

**Release Date:** December 2026  
**Highlights:**
1. **Runtime-Dispatched `AVX2+FMA+F16C` & `AVX-VNNI` Fusion for `Inkling-2-Mini` (`src/llama-inkling2-fused.h`, `src/models/inkling2.cpp`, PR `#68` — Marco Bonaldo / `@aldonation-gif`)**:
   - Adds runtime function-multiversioned `AVX2` (`avx2,fma,f16c`) and `AVX-VNNI` (`avx2,avxvnni,f16c,fma`, GCC 11+ / Clang 12+) fallback kernels across all 15 fused `Inkling-2` operators (`fused_situ`, `fused_clip`, `fused_mix`, `fused_convolve`, `fused_dual_rms_concat`, `fused_control_mix`, `fused_mul_sigmoid`, `fused_rel_bias_gather`, `fused_softcap_unpad`, `fused_rms_norm_mul`, `fused_loop_ctrl_{down,apply}`, `fused_q8_multi_mm`, and fused `N=1` MoE router/FFN).
   - **100% AVX-512 Priority Preserved:** Every dispatcher checks `has_avx512f()` / `has_avx512_vnni()` first, leaving AVX-512 ZMM kernels completely untouched, while `nt_stream_enabled()` stays enabled on AVX-512 and defaults off on smaller-L3 non-AVX-512 CPUs unless `LLAMA_NT_STREAM_MM` is explicitly set.
   - **Enabled Out-of-the-Box in Portable `v3.2.3` `-avx2` Binaries:** Compiled on `ubuntu:20.04` with `gcc-11/g++-11` + GNU binutils `gas 2.38` (`GLIBC <= 2.30`, static `libstdc++`/`libgcc`/`libgomp`, `0` `%zmm` instructions), so Alder Lake / Raptor Lake / Meteor Lake users get runtime `AVX-VNNI` Inkling-2 acceleration automatically while Haswell / Skylake / Zen 1–3 safely run `AVX2+FMA+F16C`.
2. **Non-AVX-512 `AVX2 + AVX-VNNI` `8×4` Panel GEMM & `vec_dot` Fast Paths (`arch/x86/quants.c`, `quants.h`, `ggml-cpu.c`, PR `#66` — Marco Bonaldo / `@aldonation-gif`)**:
   - Adds `8×4` YMM panel GEMM kernels (`IQ4_NL`, `MXFP4`, `Q8_0`) and AVX-VNNI `vec_dot` fast paths (`Q4_0`, `Q4_1`, `MXFP4`, `IQ4_NL`) with cache-tuned chunking for native builds on non-AVX-512 AVX-VNNI CPUs, strictly guarded behind AVX-512 VNNI and `!defined(__AVX512F__)` so Zen 5 / Sapphire Rapids continue using the `16×8` AVX-512 kernels untouched.
3. **Generic CPU SIMD Helpers (`ops.cpp`, `vec.h`, `arch/x86/quants.c`, PR `#67` — Marco Bonaldo / `@aldonation-gif`)**:
   - Adds 16-wide AVX-512 + 8-wide AVX2 `ggml_vec_mul_f32` vector paths (also accelerating AVX-512 / Zen 5 builds), FP64-accumulated AVX2 `rms_norm` strictly behind `#if defined(__AVX512F__)`, and removes redundant `_mm256_round_ps(..., _MM_ROUND_NEAREST)` immediately preceding `_mm256_cvtps_epi32` in Q8 quantization (bit-exact under default IEEE round-to-nearest-even).
4. **Community Tooling & CLI Fixes (`PR #52`, `PR #63`)**:
   - Added minimal `flake.nix` for reproducible `x86_64` and `aarch64` Linux builds (`PR #52`).
   - Fixed `scripts/llama_modchip.py --print-cmd` to apply the `Inkling-2` launch profile consistently (`PR #63`).
   - **Zero GGUF checkpoint changes** — all `v3.1.1`/`v3.2.2` Fleet GGUF SHA-256s remain 100% identical.
5. **12 Rebuilt Static-`libgomp` Portable `GLIBC_2.30` Linux `x86_64` Binaries, Tarball & Patch (`v3.2.3` `SHA256SUMS`)**:
   - Built on `ubuntu:20.04` (`gcc-11/g++-11`, `GLIBC <= 2.30`, static `libgomp.a` + `libstdc++.a` + `libgcc.a`, `0` `%zmm` in `-avx2`, `0` `vdpbf16ps` in `-avx512`, `0` dynamic `libgomp`/`libstdc++`/`libssl` dependencies; runtime `AVX-VNNI` Inkling-2 FMV active inside `-avx2`):
     - `2d36dab9d5a4325cfdbabb8e068191ff5a94016ee2c7c2d2e9aef8f62b8d446e  llama-modchip-v3.2.patch`
     - `aeeb56c5a1f8ed89eeff8c3a69c52fd14829c6fcb2ea5eb2afac5a6914d93d17  llama-server-modchip-linux-x86_64-avx512`
     - `bb74fadcd9a0f53d0ed646c35a01783e40ad83a5dcb3f05494a9e366222cf84f  llama-server-modchip-linux-x86_64-avx2` *(and `llama-server-modchip-linux-x86_64`)*
     - `6372b24d8f37c68d6d22c09c8451ee7cba340f1ad708898a393852cbb6096c0d  llama-cli-modchip-linux-x86_64-avx512`
     - `2bd12b31c0586cbee925d626f3a589fa75a35101b6166d82509adb6b570fa6c2  llama-cli-modchip-linux-x86_64-avx2` *(and `llama-cli-modchip-linux-x86_64`)*
     - `a539c98dc605feafe285bb52a74d15adabfc2161aeebe3f4aa41cee8c5da463a  llama-bench-modchip-linux-x86_64-avx512`
     - `fee354ef5d36db082204045573e80c776eaf82d471b6796dcd794c11c3a46049  llama-bench-modchip-linux-x86_64-avx2`
     - `23d8b131ef3c2c96c0364438bb2127e3400a44b5b980456f9b1ff62c5081bd52  llama-perplexity-modchip-linux-x86_64-avx512`
     - `dc73deb92f14f071b39d2e3f4f0d9ceacef2ae480034e8353eb6d52339ba6671  llama-perplexity-modchip-linux-x86_64-avx2`
     - `712d5be18ff0bdcdfe794c5b5c55ee0b163c4c6b1be2fd43fb2db60f7df41f57  llama-quantize-modchip-linux-x86_64-avx512`
     - `3b26fee1cfc61437e3dc3ccc4bec8e80eb8a570234f861c99b79fe84d35f79e7  llama-quantize-modchip-linux-x86_64-avx2`
     - `3312f21e157d88b7e2b4571166ce37a3aedc3d0eb6aad9f34fef365fd638df72  llama-modchip-v3.2.3-linux-x86_64.tar.gz`

---

## `v3.2.2` — Opt-In Apple `LoopCD` (`arXiv:2610.02185`) & Variable Loop Depth for `Inkling-2-Mini` (`+3.37 pp` Blind MC, `+8.70 pp` vs. Negative Placebo, `93.33%` Zero-Regression Generation Gate)

**Release Date:** November 2026  
**Highlights:**
1. **Opt-In C++ Implementation of Apple `LoopCD` (`arXiv:2610.02185`) & Variable Loop Depth for `Inkling-2-Mini` (`src/models/inkling2-loop.cpp`, `src/models/models.h`, `patches/archive/llama-modchip-v3.2.patch`)**:
   - **100% Opt-In / Zero Overhead When Unset (`MODCHIP_LOOPCD_MODE=off` default):** When unset, `llama-modchip v3.2.2` executes bit-identically to `v3.2.1` with zero extra loop cache slots and zero added compute.
   - **Three Contrastive Loop Decoding Modes (Single-Env-Var Ergonomic Defaults + Per-Parameter Overrides):**
     - `MODCHIP_LOOPCD_MODE=adaptive` *(Recommended opt-in, defaults `MODCHIP_LOOPCD_OMEGA=0.50`, `MODCHIP_LOOPCD_REF=0` [Pass 1])*: Implements `LoopCD-Logits` Adaptive Margin-Gated contrastive decoding (`Eq. 4`), applying `(1 + w_t) * z_R - w_t * z_r` where `w_t = omega * (1 - clamp(margin_R / (margin_R + margin_r + eps), 0, 1))`, boosting uncertain tokens while sparing confident predictions.
     - `MODCHIP_LOOPCD_MODE=logits` *(defaults `omega=0.50`, `ref=0`)*: Implements `LoopCD-Logits` Fixed contrastive decoding (`Eq. 3`), `(1 + omega) * z_R - omega * z_r` before final logit softcapping.
     - `MODCHIP_LOOPCD_MODE=hidden` *(defaults `omega=0.40`, `ref=1` [Pass 2])*: Implements `LoopCD-Hidden` (`Eq. 2`), extrapolating final pre-`lm_head` hidden states `h_final = (1 + omega) * h_R - omega * h_r` at **`0.0%` decode speed overhead** (`11.61` vs `11.24 tok/s`).
     - `MODCHIP_INK2_LOOPS=1..6` *(default: checkpoint native `n_loop` = `3`)*: Runtime loop-depth selector for research and variable-depth evaluation (`R=2` yields `+33.8%` raw speed at `15.04 tok/s` but incurs high PPL on unmodified `R=3`-trained weights).
   - **Cross-Backend Safety & Numerical Hardening:** Uses `llama-modchip`'s fused AVX-512 `lm_head` path on plain CPU tensors and automatically falls back to pure `ggml` graph ops (`ggml_mul_mat` + `ggml_add`/`ggml_scale`) whenever `model.output` resides on a non-CPU backend (Apple Metal, CUDA, Vulkan) or is repacked, with finite/`NaN` guards on `omega` and margin gating.
2. **Verified Causal & Generation Safety Benchmarks on `Inkling-2-Mini Monza-RS v3` (`14.34 GiB`, 0 GPU Zen 5, [`JSON`](benchmarks/results/inkling2_monza_v3_loopcd_v322.json))**:
   - **563 Blind Multiple-Choice Tasks (`WinoGrande 199 + ARC-Challenge 150 + MMLU 114 + HellaSwag 100`):**
     - `base_R3` (`off`): **`68.21%`** (`384/563`, macro `67.96%` — `Wino 71.86`, `ARC 67.33`, `MMLU 52.63`, `Hella 80.00`).
     - `MODCHIP_LOOPCD_MODE=hidden` (`omega=0.40, ref=1`, `0.0%` speed cost): **`69.27%`** (`390/563`, `+1.07 pp`, `+10/-4`, `p = 0.18`, zero suite regressions).
     - `MODCHIP_LOOPCD_MODE=logits` (`omega=0.50, ref=0`, `-5.1%` raw decode cost): **`71.23%`** (`401/563`, `+3.02 pp`, `+32/-15`, two-sided McNemar `p = 0.0186`, lifts all 4 suites).
     - `MODCHIP_LOOPCD_MODE=adaptive` (`omega=1.00, ref=0`, `-5.1%` raw decode cost: `10.67` vs `11.24 tok/s` at `-t 12`): **`71.58%`** (`403/563`, **`+3.37 pp`**, `+43/-24`, McNemar **`p = 0.0271`** — `Wino 75.38`, `ARC 72.67`, `MMLU 55.26`, `Hella 81.00`).
     - **Negative-Omega Falsification Placebo (`mode=logits omega=-0.50 ref=0`):** Crashes all 4 suites to **`62.88%`** (`354/563`, `-5.33 pp` vs. base, `+13/-43`, `p = 7.33e-5`), demonstrating **`+8.70 pp`** pure directional causal separation (`adaptive` vs. negative placebo, `+86/-37`, `p = 1.17e-5`).
   - **60 Deterministic Autoregressive Generation Safety Tasks (`IFEval-Strict 20 + HumanEval+ 20 + Italian Enterprise 20`, `T=0, max_tokens=2048`):**
     - `base_R3` (`off`): **`91.67%`** (`55/60` — `IFEval 80%`, `HumanEval+ 95%`, `Italian Enterprise 100%`, `1,372` mean thinking chars).
     - **`MODCHIP_LOOPCD_MODE=adaptive`** *(production default `omega=0.50, ref=0`)*: **`93.33%`** (`56/60`, **`+1/-0` zero regressions** — `IFEval 85% [+5 pp]`, `HumanEval+ 95%`, `Italian Enterprise 100%` with `0` truncations and `-5.2%` thinking chars [`1,300`]). Kept **opt-in (OFF by default)** because standard `R=3` remains slightly faster (`+5.3%`) and more natural on open-ended creative prose.
   - **Zero GGUF checkpoint changes** — `Inkling-2-Mini-Monza-RS-v3-Ultimate.gguf` (`5f1df369...`) and all `v3.0`/`v3.1.1`/`v3.2.1` GGUF SHA-256s remain 100% identical.
3. **12 Rebuilt Static-`libgomp` Portable `GLIBC_2.30` Linux `x86_64` Binaries, Tarball & Patch (`v3.2.2` `SHA256SUMS`)**:
   - Built on `ubuntu:20.04` (`gcc-10/g++-10`, `GLIBC <= 2.30`, static `libgomp.a` + `libstdc++.a` + `libgcc.a`, `0` `%zmm` in `-avx2`, `0` `vdpbf16ps` in `-avx512`, `0` dynamic `libgomp`/`libstdc++`/`libssl` dependencies; cleanly applies to `ggml-org/llama.cpp @ 46eb1742d` / `b12604`):
     - `fa74822e6d4ac9bd5460eda34d5908753128585ae2236bb29f7a14fef79d002c  llama-modchip-v3.2.patch`
     - `c673cad9e7aa45e2351e92247ebf9791a934b835cf6a1f3e9c7e46f27b25bdc6  llama-server-modchip-linux-x86_64-avx512`
     - `9465fa9c21eabf8b843997e95537b5b545313e8181b25cbfd3a6449549b827d8  llama-server-modchip-linux-x86_64-avx2` *(and `llama-server-modchip-linux-x86_64`)*
     - `cd949bf1785b747952a802007195db6b927f46fbff2f126743787d064250db79  llama-cli-modchip-linux-x86_64-avx512`
     - `ff13d9fa32a3ba6502aedacad2ccf2598d18312ccbe6de8cb9cde3a5d5bb7301  llama-cli-modchip-linux-x86_64-avx2` *(and `llama-cli-modchip-linux-x86_64`)*
     - `fd6a9624417921b20c363e6958807fe16e222fd37fd8d3d53eda5c49a29c67c2  llama-bench-modchip-linux-x86_64-avx512`
     - `7a5b5146638954e7a5206fb7398fa298cd7ca890ac5f04a14d9dabb022241c19  llama-bench-modchip-linux-x86_64-avx2`
     - `19f35504b91a392ad5682426737d1567e9fa13c33b19ce3662aa1f556932f08b  llama-perplexity-modchip-linux-x86_64-avx512`
     - `2262daade88e4269bec9ed2dc8be1e735490833c903bf7612c8b7f880069667d  llama-perplexity-modchip-linux-x86_64-avx2`
     - `f34d3f046513d535d392dfaa6a44a2045a69abbfc945a71c4a5ee524bd2c3a43  llama-quantize-modchip-linux-x86_64-avx512`
     - `b33bd3da311ec61daea7e8f626e2108642e9d077d40bdc36b685efa0942eb1ac  llama-quantize-modchip-linux-x86_64-avx2`
     - `7ce80d0109e8d580833bfe3c7988f0c8402774ad91b2212a6f67de76b547f228  llama-modchip-v3.2.2-linux-x86_64.tar.gz`

---

## `v3.2.1` — 16×8 VNNI Panel GEMM & Bounded-Error `Inkling-2-Mini` AVX-512 Fusion (`+144.6%` Prefill / `+27.8%`–`+33.4%` Decode), Non-Temporal `mul_mat` Streaming, & `11.3×` Batched HARP-Cache Acceleration

**Release Date:** November 2026  
**Highlights:**
1. **16×8 A-Packed Broadcast-B VNNI Panel GEMM (`MODCHIP_GEMM_TILE=1`) & Bounded-Error (`<1 ULP`) `Inkling-2-Mini` AVX-512 Graph Fusion (`src/llama-inkling2-fused.h`, `src/models/inkling2.cpp`, `ggml/src/ggml-cpu/arch/x86/quants.c`, `MODCHIP_INK2_FUSE=1`, default ON)**:
   - **16-Row On-the-Fly A-Packed + `{1to16}` Broadcast-B ILP-8 VNNI Panel GEMM (`ggml_gemm_panel_{iq4_nl,mxfp4,q8_0}_q8_0`, `MODCHIP_GEMM_TILE=1` default ON):** L1d-resident blocking (`KB=12, JB=64`, `38 KB` stack, zero register spills, zero AVX-512DQ instructions, unlimited `K % 32 == 0`), verified to `<= 5.4e-7` max relative error against exact FP64 across 4.1M independent stress checks, plus AVX-512 VNNI `1x{8,4,3,2}` `IQ4_NL` dot kernels.
   - **12-Bit `Inkling-2` / `Inkling-2-Mini` Graph Fusion (`MODCHIP_INK2_FUSE_MASK=0xEFF` default ON; standalone `norm_rms` bit 8 opt-in via `0xFFF`):** Collapses `~4,300+` per-token cross-CCD threadpool barriers and intermediate DRAM passes across fused SiTU (`0x001`), L2 row clip + scale + log-tau (`0x002`), depth-attention `mix()` (`0x004`), shortconv + 4-lag dynamic taps (`0x008`), loop control (`0x010` / AVX-512F `0x200`), relative-bias gather (`0x020`), gated attention (`0x040`), final logit softcap + unpad (`0x080`), fused N=1 multi-output `Q8_0` attention + `lm_head` GEMV (`0x400`), and fused N=1 `IQ4_NL`/`MXFP4` MoE pipeline (`0x800`, `GGML_TYPE_I32` `route_pack`).
   - **Cross-Platform & Repack Safety:** Runtime AVX-512F/BW/DQ/VNNI/F16C/FMA dispatch (`__builtin_cpu_supports` + `<cpuid.h>` F16C check for GCC 10+ compatibility) with clean scalar fallback and compile-time `-DMODCHIP_INK2_DISABLE_AVX512` isolation (`0` `%zmm` in `-avx2`). Strict `modchip_ink2::tensor_is_plain_cpu()` (`extra == nullptr && ggml_backend_buft_is_host()`) gates all raw-block fused ops so `CPU_REPACK` (`LLAMA_REPACK_MOE=1`), AMX, Metal, CUDA, and Vulkan offloaded tensors fall back cleanly with zero sync stalls. Optional L3/CCD-interleaved physical-core pinning (`MODCHIP_PIN_CORES=1`, `pthread_once`, glibc Linux `__gnu_linux__` only; silent no-op on musl/Android/macOS/Windows; on musl Alpine builds set `OMP_STACKSIZE >= 256K`).
   - **Verified Zen 5 CPU Speedup & WikiText-2 Parity (published portable `v3.2.1` binary `llama-bench-modchip-linux-x86_64-avx512`, `Inkling-2-Mini-Monza-RS-v3-Ultimate.gguf` `14.34 GiB`, `Ryzen 9 9955HX`, `-p 512 -n 128 -r 3 -t 16 -ngl 0 -fa 1`, [`JSON`](benchmarks/results/inkling2_monza_v3_fuse_zen5_v321.json)):** **`227.43 tok/s` prefill (`+144.6%`, `2.45×`)** and **`13.29 tok/s` decode (`+27.8%`)** with default `MODCHIP_INK2_FUSE=1 LLAMA_NT_STREAM_MM=1 MODCHIP_GEMM_TILE=1` vs. same-binary unfused `FUSE=0 NTA=0 TILE=0` (`92.98 / 10.40 tok/s`; `+146.7%` / `+24.8%` vs. `FUSE=0 NTA=1 TILE=0` `92.19 / 10.65 tok/s`), reaching **`13.87 tok/s` (`+33.4%`, `94.4%` of DDR5 bandwidth ceiling)** at `-t 8 -lm none` with `MODCHIP_PIN_CORES=1` (`13.80 tok/s` mmap; `10.57 tok/s` at `d=8192` `-t 16`). Measured WikiText-2 parity: `PP512` (5,120 tok) `Mean KLD = 0.00183` (`99.96%` log-PPL corr, `98.08%` top-1); 50-chunk `N=1` decode (3,200 tok) `ΔPPL = +0.003%` (`Mean KLD = 0.00266`, `97.10%` top-1, zero directional bias; bit 10 `0x400` and bit 7 `0x080` measure `0.00000` KLD / `100.00%` top-1).
2. **Non-Temporal Decode Streaming for Large `mul_mat` Matrices (`ggml/src/ggml-cpu/ggml-cpu.c`, `ggml/src/ggml-cpu/arch/x86/quants.c`, `LLAMA_NT_STREAM_MM=1`)**:
   - Enables non-temporal (`_MM_HINT_NTA`) weight streaming on decode (`nr1 <= 4`) for large weight matrices (`>= 4 MiB`, e.g., `lm_head` and large `Q8_0` attention projections) gated uniformly across all quantized dot kernels (`ggml_cpu_nt_stream_active`) so `LLAMA_NT_STREAM_MM=0` cleanly disables NTA across all quants and multi-token prefill (`nr1 > 4`) never suffers cache eviction, and widens `nr0 >= 32768` decode chunking to `chunk_size = 512`.
   - Updated unified `patches/archive/llama-modchip-v3.2.patch` cleanly onto `ggml-org/llama.cpp @ 46eb1742d` (`b12604`, `SHA256 = 23b45516877cb0e7acb87e6b9c1586e5d5b7e0b1e4b103ffa558c3fd36fa02c8`) — verified 156/156 `test-llama-archs` PASS (including `inkling2` & `inkling2_loop`) and 1,488/1,488 `test-backend-ops` (`MUL_MAT`, `MUL_MAT_ID`, `GET_ROWS`, `CPY`) PASS on both `-avx2` and `-avx512`.
3. **Community Runtime, KV-Cache & Gateway Hardening (PRs `#51`, `#53`–`#61`)**:
   - **`11.3×` Faster Python HARP-Cache Hashing & O(1) Radix Eviction (`kv_cache/fnv_accel.py`, `kv_cache/harp_cache.py`, PRs `#56`, `#59`, `#61`):** Native + batched FNV-1a hashing, O(1) radix tree parent tracking, direct LRU scanning, struct packing, full radix-depth collision eviction, and anonymous fallback `close()` guard (`#51`).
   - **Vectorized EAKV Quantizer (`kv_cache/eakv_quantizer.py`, PR `#55`):** Vectorized RoPE rotation, batched `Q4_0` quantization, and LUT unpacking.
   - **Gateway, Readiness, Speculative & Apple Silicon Polish (PRs `#53`, `#54`, `#57`, `#58`, `#60`):** Distinct content-block indices for native thinking in SSE gateway (`#58`), accurate macOS `vm_stat` available memory (`#54`), C++17 strict-fail RouteCrack build (`#60`), and graceful offline error handling in `scripts/chat.py` & `apple-silicon/` tools (`#53`, `#57`).
   - **Zero GGUF checkpoint changes** — all `v3.0` / `v3.1.1` / `v3.2.0` GGUF SHA-256s remain 100% identical.
4. **12 Rebuilt Static-`libgomp` Portable `GLIBC_2.30` Linux `x86_64` Binaries, Tarball & Patch (`v3.2.1` `SHA256SUMS`)**:
   - Built on `ubuntu:20.04` (`gcc-10/g++-10`, `GLIBC <= 2.30`, static `libgomp.a` + `libstdc++.a` + `libgcc.a`, `0` `%zmm` in `-avx2`, `0` `vdpbf16ps` in `-avx512`, `0` dynamic `libgomp`/`libstdc++`/`libssl` dependencies):
     - `23b45516877cb0e7acb87e6b9c1586e5d5b7e0b1e4b103ffa558c3fd36fa02c8  llama-modchip-v3.2.patch`
     - `6cc390594f9906b18866eb0d3af534fcb2d3fa486d8b7193aa93597c703886c7  llama-server-modchip-linux-x86_64-avx512`
     - `d4416540f0e7fa50c42048e2ff072b37d85593c3e4bb54cf534a8024f330905b  llama-server-modchip-linux-x86_64-avx2` *(and `llama-server-modchip-linux-x86_64`)*
     - `011ff32668f891fd14334cfdd47bf574592c062a4f6ec6ce05ac49d9af255cea  llama-cli-modchip-linux-x86_64-avx512`
     - `85838adb22a95c4f8e645a37b8567889e4cb9c4744c2ebbb2cfd686c66e6f249  llama-cli-modchip-linux-x86_64-avx2` *(and `llama-cli-modchip-linux-x86_64`)*
     - `4b923d9a4d7ad804154a890d101255985096abd1c360b7fe430239c068a09588  llama-bench-modchip-linux-x86_64-avx512`
     - `e0cc573b2cd9cf333d1105edf21b926994cd18d3a60f7985cde0a45df8c5df7f  llama-bench-modchip-linux-x86_64-avx2`
     - `e9b676c7d8012b3831dfef43cf883e94a2788d5ffdd8606f87c09b12fb677f41  llama-perplexity-modchip-linux-x86_64-avx512`
     - `397f95e83ced02d864804e4993c666a45ccc640b35c5b99c44ed4dd758ee85aa  llama-perplexity-modchip-linux-x86_64-avx2`
     - `69fc09f1948c0057c9cc86ff3fd74e80cf9876fe8b19d6f97113e7957ce65573  llama-quantize-modchip-linux-x86_64-avx512`
     - `46836e4fd1cb54ab581f6429be77735695dc63dfe15a16d65f4f276a19f767ec  llama-quantize-modchip-linux-x86_64-avx2`
     - `9403629e54b9134cb3f9784ba77a47b8bb5da81565e8e236e8836e2892477022  llama-modchip-v3.2.1-linux-x86_64.tar.gz`

---

## `v3.2.0` — Upstream `llama.cpp @ 46eb174` (`b12604`) Rebase, Quantized & Heterogeneous Split-KV Decode (`+15.1%`–`+61.4%` at `32K`), & Native C++ Chained-Prefix HARP-Cache v2 (`16.40 ms` `/dev/shm` Post-Restart Restore)

**Release Date:** November 2026  
**Highlights:**
1. **Upstream `llama.cpp @ 46eb1742d` (`b12604`) Rebase & Native `Inkling-2` Support (`patches/archive/llama-modchip-v3.2.patch`)**:
   - Rebased the unified engine patch cleanly onto `ggml-org/llama.cpp @ 46eb1742db6d2caec1bfa848c5702b1bdcc815e5` (`b12604`, `SHA256 = 43a090791e3d062be28106e65101418f644bb21c13feab681f4a471ce84419ab`; previous `v3.1` patch archived under `patches/archive/llama-modchip-v3.1.patch`).
   - Picks up native upstream `src/models/inkling2.cpp` (`Inkling-2`) and all `b12416..b12604` runtime improvements while preserving the **zero-collision `ggml` ABI (`41 = Q1_0`, `42 = Q2_0`, `43 = F8_E4M3` untouched; `44 = FRACTAL_64`, `45 = VQ3_64`)** — verified across all 38 tensor types in `test-quantize-fns`.
   - Pinned `46eb1742d` / `LLAMA_BUILD_NUMBER=12604` / `HF_UI_VERSION=b12604` across all four platform build scripts (`scripts/build_zen5_llama.sh`, `fedora/nemotron.sh`, `apple-silicon/build-dsv4-engine.sh`, `windows/build_patched_engine.ps1`).
2. **Quantized & Heterogeneous Split-KV Decode (`ggml/src/ggml-cpu/ops.cpp`, `ggml/src/ggml-cpu/ggml-cpu.c`)**:
   - Unlocks CPU multi-thread Split-KV decode (`use_split_kv_path`) for quantized and heterogeneous KV caches (`Q8_0/Q4_0`, `Q4_0/Q4_0`, etc.) whenever `neq2 < nth || (nek1 >= 2048 && neq2 % nth != 0)` (runtime env override `LLAMA_MODCHIP_SPLIT_KV_QUANT=0|1|2`, default `1`).
   - Fixes two latent bugs in the CPU FlashAttention decode path: adds `+ CACHE_LINE_SIZE_F32` scratch padding in `ggml-cpu.c` decode workspace sizing, and corrects `cur_pos` / `n_kv_cols` SWA & NTA boundary tracking inside `ggml_compute_forward_flash_attn_ext_f16_one_chunk` (`ops.cpp`).
   - **Verified Persistent-Threadpool `32K` Decode Attention Speedup (16C Zen 5, `1.77e-8..2.54e-8` max abs error vs `nth=1` ref, `0%` regression on even-head `32/16`)**:
     - `Q=12 / KV=4 / D=256` (`q8_0/q4_0`): `4.356 ms ->` **`2.699 ms` (`+61.4%`)**
     - `Q=24 / KV=8 / D=128` (`q8_0/q4_0`): `4.152 ms ->` **`2.972 ms` (`+39.7%`)**
     - `Q=24 / KV=8 / D=128` (`q4_0/q4_0`): **`+21.6%`**
     - `Q=32 / KV=4 / 12T` (`q8_0/q4_0`): **`+15.1%`**
3. **Native C++ Chained-Prefix HARP-Cache v2 & Python Causal Fix (`tools/server/rc_harp_radix.h`, `speculative/cpp/rc_harp_radix.h`, `speculative/cpp/test_harp_radix.cpp`, `kv_cache/harp_cache.py`)**:
   - Replaces unchained block hashing in `kv_cache/harp_cache.py` with chained causal prefix hashing `H_k = FNV64(H_{k-1} || B_k)` + `model_fingerprint` (eliminating false-positive prefix matches across diverged prompts; verified by divergence regression tests in `kv_cache/test_harp_cache.py`).
   - Adds standalone zero-dependency C++17 `rc_harp_radix.h` (verified under ASan/UBSan via `speculative/cpp/test_harp_radix.cpp` and synced byte-for-byte in Preflight Gate 3 & Gate 9), wired directly into `llama-server` (`server-slot-sched.{h,cpp}` & `server-context.cpp`):
     - **O(L/256) Chained Radix Slot Lookup + True LRU Eviction + Non-Destructive Shared-Prefix Preservation** (fixes the upstream `f_keep < 0.25` cliff for long shared prefixes `lcp >= 512`).
     - **Opt-In `/dev/shm` Persistent Slot Mirror (`LLAMA_MODCHIP_HARP_SHM=1` + `--slot-save-path`)**: `0600` permissions, anti-symlink `O_NOFOLLOW`, atomic `.tmp` -> rename writes, and 24-byte `harp_<fp>.idx` ancestor index.
   - **Verified Live `llama-server` Multi-Turn + Cold-Restart Benchmark (`8B Q4_K_M`, `-ctk q8_0 -ctv q4_0`, `LLAMA_MODCHIP_HARP_SHM=1`)**:
     - Cold Turn 1: `14,468 ms` -> Multi-Branch Turn 2 (`cache_n = 1303`): **`1,285 ms` (`11.3×`)** -> Causal Divergence Turn 4: `cache_n = 0` (exact safety) -> **Cold Server Restart Turn 5 restored `1,302 / 1,319` tokens (`105.20 MiB`) from `/dev/shm` in `16.40 ms` raw KV snapshot restore (`6.26 GiB/s`, `1,351 ms` total TTFT vs. `14.47 s` cold prefill, `10.7×` speedup)**.
   - **Zero GGUF checkpoint changes** — all `v3.0` / `v3.1.1` GGUF SHA-256s remain 100% identical.
4. **12 Rebuilt Static-`libgomp` Portable `GLIBC_2.30` Linux `x86_64` Binaries, Tarball & Patch (`v3.2.0` `SHA256SUMS`)**:
   - Built on `ubuntu:20.04` (`gcc-10/g++-10`, `GLIBC <= 2.30`, static `libgomp.a` + `libstdc++.a` + `libgcc.a`, `0` `%zmm` in `-avx2`, `0` `vdpbf16ps` in `-avx512`, `0` dynamic `libgomp`/`libstdc++`/`libssl` dependencies):
     - `43a090791e3d062be28106e65101418f644bb21c13feab681f4a471ce84419ab  llama-modchip-v3.2.patch`
     - `0cf2d3bcd31349d98bcef1d23af3545912b70930049437e8aa7f6cf5e2ff2082  llama-server-modchip-linux-x86_64-avx512`
     - `d96745036cb44f76bce70237fc1e474058958e4d2eff739b85415eac4c78131d  llama-server-modchip-linux-x86_64-avx2` *(and `llama-server-modchip-linux-x86_64`)*
     - `dc4c9da5016a8bf4407e14691407b0471625bb775cf76ad2a71e7bc25e0a98af  llama-cli-modchip-linux-x86_64-avx512`
     - `08c6236eec64d645b0528d1752f8423bfa028753c8f974c46b6556b1a9022709  llama-cli-modchip-linux-x86_64-avx2` *(and `llama-cli-modchip-linux-x86_64`)*
     - `9e40525f859214dc36aab36cb99bc81b68762816e1dbe07b31dc8d92b2a037e6  llama-bench-modchip-linux-x86_64-avx512`
     - `5d6f9c7a8fd63d3ba6243f3c96b64fe7ae1fd762d814e8b509b9589465a7cff6  llama-bench-modchip-linux-x86_64-avx2`
     - `b52c9b537ec9dc6f635b2d45e20b6d6b48123eacb7218584be5e1056a51e5913  llama-perplexity-modchip-linux-x86_64-avx512`
     - `edae007a49e88e14d2d9a79f0d07fb2b32ee003c6016f55610806bf2ddbdfcc0  llama-perplexity-modchip-linux-x86_64-avx2`
     - `f24985fa7f595aded7bc9cb523bbf4153362126e80f7bf161b339d5c07352cbe  llama-quantize-modchip-linux-x86_64-avx512`
     - `d8a00d6853b9c345a48c66ffa8948ac52d08b48db65c949831bfd2e890d49424  llama-quantize-modchip-linux-x86_64-avx2`
     - `5f3cd4d73e7407817d6da2680150f27202d85291275d56221502709782d5ed1c  llama-modchip-v3.2.0-linux-x86_64.tar.gz`

---

## `v3.1.1` — Verified Aligned `Qwen3.8-MaxQ-64GB` Benchmarks (`15.34 avg / 21.38 peak tok/s`), Cross-ISA Bit-Identical SIMD `NaN`/`±Inf` Hardening, `v3.1.1` Technical Paper & 12-Gate Release Preflight

**Release Date:** November 2026  
**Highlights:**
1. **Cross-ISA Bit-Identical SIMD Feature Sanitization (`speculative/cpp/rc_arbiter_l1.h`, `patches/archive/llama-modchip-v3.1.patch`, `speculative/cpp/test_routecrack2.cpp`)**:
   - Added `sanitize_feature()` (`std::isfinite(v) ? v : 0.0f`) over a stack-local sanitized copy of the 16 input feature lanes prior to SIMD dot products in `rc2_l1::predict_accept_prob()` while preserving `sizeof(RC2L1ArbiterWeights) == 832 B` (`13` cache lines).
   - Eliminates `NaN` / `+Inf` / `-Inf` lane divergence between `AVX-512F`, `AVX2+FMA`, `ARM64 NEON`, and scalar fallbacks — empirically verified bit-identical across all three x86-64 ISAs under `-fsanitize=address,undefined` in `speculative/cpp/test_routecrack2.cpp`.
   - Rebuilt all **12 portable static-`libgomp` `GLIBC <= 2.30` Linux `x86_64` binaries** (`llama-server`, `llama-cli`, `llama-bench`, `llama-perplexity`, `llama-quantize` × `-avx512`/`-avx2` + generic `-avx2` aliases) from `llama.cpp @ de32b268c` (`b12416`) + `patches/llama-modchip-v3.1.patch` (`SHA256 = abc54c7960ca1cff00bcd9e0fd9b78f7400cc1f86629492127f8d481245d81b2`), verified `max_glibc <= 2.30`, `0` dynamic `libgomp`/`libstdc++`, `0` `%zmm` in `-avx2`, and `0` `vdpbf16ps` in `-avx512`.
2. **Verified Aligned `Qwen3.8-Flash-Next-MaxQ-64GB` `RouteCrack 2.0` Benchmarks ([`benchmarks/results/qwen38_routecrack2_v31.json`](benchmarks/results/qwen38_routecrack2_v31.json))**:
   - Re-benchmarked the flagship **Aligned** `Qwen3.8-Flash-Next-MaxQ-64GB` checkpoint (`176.5B` / `5B` Active, `blk.48` MTP, `72.77 GiB` available RAM, 16 Zen 5 cores, `0 GPU`, `T = 0`, `256` tok/wl):
     - `Pure N=1` (`none`): **`8.67 tok/s`** (`W1 = 8.50, W2 = 8.68, W3 = 8.68, W4 = 8.68`)
     - `MTP-1` (`draft-mtp --draft-max 1`): **`12.00 tok/s`** (`89.57%` acc `481/537`, `mean_len = 1.90`; `W1 = 12.25, W2 = 12.57, W3 = 11.89, W4 = 11.20`)
     - `v3.0 Release` (`draft-mtp`, `n_max = 3`): **`13.94 tok/s`** (`+60.8%` vs `N=1`, `73.79%` acc `701/950`, `mean_len = 3.33`; `W1 = 16.61, W2 = 16.84, W3 = 13.24, W4 = 10.76`)
     - **`RouteCrack 2.0` (`routecrack2`)**: **`15.34 tok/s`** (**`+77.02%` / `1.77×` vs `N=1`, `+27.86%` vs `MTP-1`, `+10.06%` vs `v3.0`**: **`W1 = 21.38`** [`2.52×` vs `N=1`], **`W2 = 17.38`**, **`W3 = 12.63`**, **`W4 = 12.78 tok/s`** [`+18.8%` vs `v3.0`]; **`79.95%` accept** `702/878`, **`mean_len = 3.66`**; `100%` greedy bit-exact on structured `W1+W2` [`254/254`], with standard batched FP32 GEMM/GEMV reduction tie-breaks on `W3+W4` matching `MTP-1` and `v3.0 draft-mtp`).
   - Reconciled all active documentation, `release_manifest.json`, `scripts/check_cpu_readiness.py`, and the modernized `v3.1.1` technical paper (`paper/llama-modchip-paper.pdf` + 3 crisp vector PDF figures + `paper/arxiv-submission.tar.gz`) directly to this Aligned JSON; preserved `DeepSeek-V4 MaxQ-v4` (`7.79 avg / 12.31 peak tok/s`, `85.92%` accept) and `Nemotron-3.5 30B` (`28.20 avg / 42.18 peak tok/s`, `78.59%` accept) parity.
3. **Engineering Hardening, ABI Inspector Fix, Dual-Track Hygiene & 12-Gate Automated Release Preflight**:
   - Fixed `scripts/gguf_tensor_type.py` enum `43` (`"f8_e4m3"`, matching `GGML_TYPE_F8_E4M3 = 43`), hardened per-UID `/dev/shm` Slot-0 snapshot paths (`0600` + `O_NOFOLLOW`) in `gateway/sse_gateway.py` and `kv_cache/harp_cache.py`, pinned all Hugging Face `MODEL_REV` commits to 40-hex SHAs in `install.sh`, and isolated opt-in research `*-ablit` preset docs cleanly inside a collapsible block in `README.md` (all presets remain 100% functional).
   - Added canonical [`release_manifest.json`](release_manifest.json), [`docs/RELEASE_PROCEDURE.md`](docs/RELEASE_PROCEDURE.md), and the **12-Gate Automated Release Preflight (`scripts/preflight_release_check.py`)** verifying version/build parity, ABI enums, `rc_*.h` byte-identity inside the patch, SHA-256 parity across `install.sh`/`modchip`/docs, benchmark JSON reconciliation (`W1..W4`, accept %, mean len), compiled PDF/arXiv tarball parity, multi-ISA C++ ASan/UBSan tests, OPSEC hygiene, and live dual-mirror GitHub Release + Hugging Face `SHA256SUMS` & LFS digest checks.
   - Added community `RouteCrack 2.0` leaderboard milestones: **`@jbeckman1974`** ([Issue #8](https://github.com/synchopate/llama-modchip/issues/8), Apple M4 Max 64 GB Metal: `249.76 tok/s` Stage 1 [`97.6%` accept] / `236.30 tok/s` Stage 2 [`90.3%` accept, `23 ms` TTFT] on `Nemotron-3.5-30B-Q4_0`) and **`@Joesepf`** ([Issue #50](https://github.com/synchopate/llama-modchip/issues/50), AMD Ryzen 7 5700U 15 GB RAM `0 GPU`: `14.79 tok/s` Stage 2 [`90.5%` accept, `14.25 tok/s` Stage 1, `13.03 GiB` peak RSS] on `Qwen3.6-35B-A3B-UD-Q2_K_XL`).
   - **Zero GGUF checkpoint changes** — all `v3.0` GGUF SHA-256s remain 100% identical.
4. **12 Rebuilt Static-`libgomp` Portable `GLIBC_2.30` Linux `x86_64` Binaries, Tarball & Patch (`v3.1.1` `SHA256SUMS`)**:
   - `abc54c7960ca1cff00bcd9e0fd9b78f7400cc1f86629492127f8d481245d81b2  llama-modchip-v3.1.patch`
   - `b216b71a2f6939ff9396465a7ba2e8d220473d7a27050da0b87abd4a7bc430a4  llama-server-modchip-linux-x86_64-avx512`
   - `e1b90dc9d289aa91a2802db2b2694695663ea862205ab999fb22424d49a3cc47  llama-server-modchip-linux-x86_64-avx2` *(and `llama-server-modchip-linux-x86_64`)*
   - `492b8084cf6cc11eea8317a07cb2f99b7323292036c108b02069a0bae81589ba  llama-cli-modchip-linux-x86_64-avx512`
   - `dee9ef216ef9ce106738b4ac78dcee45b1330982bf98eefd02f9258b017f3bfa  llama-cli-modchip-linux-x86_64-avx2` *(and `llama-cli-modchip-linux-x86_64`)*
   - `1de967eea3fec56f970dcffd9fa9d4153b7039ace3f882b024f425b747371c09  llama-bench-modchip-linux-x86_64-avx512`
   - `068203c9fae5b7e4341b1f5f848d9fb633e8553c14315ebda987e8dbcfd76dd8  llama-bench-modchip-linux-x86_64-avx2`
   - `3efc000b4d07af4a09bd5b5f05f7fc76e7b8737e67a6ea513fe5cacedfd7ffc0  llama-perplexity-modchip-linux-x86_64-avx512`
   - `e76a9227572d494586fa62eaedac2ea02da467118877bcaf8b553dad8f9d5dde  llama-perplexity-modchip-linux-x86_64-avx2`
   - `023f9d2074585f2833d12e842ca8fa985025792b3751d69692d8b69ad399bfad  llama-quantize-modchip-linux-x86_64-avx512`
   - `8d3fde844ed36df5710266170542d403e0029cc14c1d9830cb1500785ad6e4ea  llama-quantize-modchip-linux-x86_64-avx2`
   - `956a8b734892cdc001e8fe677d4c180b58d94f2af4951798ec5e66b58eadaebd  llama-modchip-v3.1.1-linux-x86_64.tar.gz`

---

## `v3.1.0` — `RouteCrack 2.0` (`--spec-type routecrack2`) Unified 3-Method Speculative Engine, `832 B` `RouteCrack 2.0 L1 Micro-Arbiter` (`AVX-512` / `AVX2` / `NEON`), MoE-Bandwidth-Aware `284B` Scaling, & Verified Wins Across All 3 Flagship Families

**Release Date:** November 2026  
**Highlights:**
1. **`RouteCrack 2.0` (`--spec-type routecrack2`) — Unification of All 3 Speculative Mechanisms ([`speculative/cpp/rc_routecrack2.h`](speculative/cpp/rc_routecrack2.h), [`speculative/cpp/rc_arbiter_l1.h`](speculative/cpp/rc_arbiter_l1.h), `patches/archive/llama-modchip-v3.1.patch`)**:
   - **Root Architectural Bottleneck Solved**: On 1-layer NextN MTP models (`Qwen3.8-Flash-Next` `blk.48`, `chain_heads == false`), standard `--spec-type draft-mtp` (`n_max = 3`) executes `3 × ~15 ms` sequential `248K` `lm_head` passes feeding its own `pending_h` without target intermediate hidden states or symbolic suffix extension, and immediately halts fallback drafting (`dp.drafting = false`) — never invoking context n-gram or Zobrist TT drafters to extend `[prompt..., id_last, mtp_t0]` into `[mtp_t0, d_1..d_4]`. Conversely, on non-MTP models (`DeepSeek-V4 284B` & `Nemotron-3.5 30B`), uncalibrated multi-token tails can over-draft weak prose tokens or suffer single-occurrence prompt self-corroboration and JSON/prose mode-bleed.
   - **Unified 3-Method Pipeline**:
     1. **Phase A — Sub-250ns Fast-Path Suffix Bypass**: Queries an incremental **O(1) Two-Zone 3-Gram Index** (`16,384`-token Hot Zone + `24,576`-token Prefix Zone with O(1) rollback undo) cross-checked against Stockfish TT refutations. When in-context consensus satisfies the L1 Micro-Arbiter's `fastpath_q0_min` gate, `RouteCrack 2.0` drafts up to `5` tokens in `< 250 ns`, skipping the `~15 ms` MTP `248K` `lm_head` pass altogether.
     2. **Phase B + C — Neural MTP / `RCPredictor` Anchor + Anchored Suffix & Stockfish-PVS Extension**: When MTP is present (`n_layer_nextn > 0`), runs a single `d = 0` NextN decode, arbitrates `mtp_t0` against Stockfish `tt6..tt3` + **collision-free 28-bit Tagged Mode Refutation** (`JSON` / `Code` / `Prose` session heat), and queries Two-Zone Suffix + Stockfish TT anchored on `[prompt..., id_last, mtp_t0]` to extend `[d_1..d_4]`, keeping `ctx_dft` 100% KV-position-aligned across partial acceptances (`180`-step multi-turn ASan/UBSan invariant test `PASS`). When `n_layer_nextn == 0` (`Nemotron-30B` & `DeepSeek-V4 284B`), fuses `RCPredictor` (`8`-level FNV-64 Hash Cascade + `300` hot rules + `11,382` macro chains + online `248K`-safe `RCTrie` / `PPM` / `Skipgram`, requiring `trie_obs >= 2` on prompt-warmed suffix candidates to prevent single-hit self-corroboration) with Two-Zone Suffix and Stockfish-PVS.
   - **`832 B` `RouteCrack 2.0 L1 Micro-Arbiter` (`common/rc_arbiter_l1.h`)**:
     - Compact `[10 -> 16 -> 1]` ClippedReLU network (`sizeof(RC2L1ArbiterWeights) == 832 B` = `13` cache lines, 100% L1d-resident) with unaligned **`AVX-512F`** (`_mm512_loadu_ps`), **`AVX2 + FMA`** (`_mm256_loadu_ps`), **`ARM64 NEON`** (`vld1q_f32`), and scalar execution (Windows PE/COFF `.rdata` safe), plus a NaN/Inf-guarded degree-5 Remez minimax `fast_sigmoid` (`< 3e-6` error).
     - Ships three hardware-calibrated cost profiles selected automatically at model load:
       - `kRC2DefaultArbiter` (`n_layer_nextn > 0`, e.g., `Qwen3.8` `32GB`/`64GB`): accounts for `0.13 × T_1` MTP pass cost + `~0.285 × T_1` (`+0.275..0.295 × T_1`) MoE batch slope.
       - `kRC2DraftlessArbiter` (`n_layer_nextn == 0` & `<= 35 GiB`, e.g., `Nemotron-3.5 30B`): zero MTP pass overhead + Mamba-2/MoE batch verification curve.
       - `kRC2HeavyMoEDraftlessArbiter` (`n_layer_nextn == 0` & `n_expert > 0` & `model_bytes > 35 GiB`, e.g., `DeepSeek-V4 284B`): reflects the steep `+0.395 × T_1` DDR5 `256`-expert pull cost per extra token so `284B` models accelerate code/JSON bursts without over-drafting prose tails (plus automatic `n_max = 3` cap on dense `n_expert == 0` CPU models to stay inside a single `mr = 4` GEMM weight pass).
2. **Verified Live Head-to-Head Benchmarks Across All 3 Flagship Model Families ([`benchmarks/results/qwen38_routecrack2_v31.json`](benchmarks/results/qwen38_routecrack2_v31.json), [`benchmarks/results/dsv4_routecrack2_v31.json`](benchmarks/results/dsv4_routecrack2_v31.json), [`benchmarks/results/nemotron_routecrack2_v31.json`](benchmarks/results/nemotron_routecrack2_v31.json))**:
   - Evaluated across 4 realistic coding & agentic workloads (`W1`: 152-LOC Claude Code refactor, `W2`: multi-tool JSON synthesis, `W3`: greenfield C++20/C99, `W4`: bilingual IT/EN technical prose; `temperature = 0`, 16 Zen 5 cores, `0 GPU`):
     - **`Qwen3.8-Flash-Next-MaxQ-64GB-Abliterated` (`176.5B`, `5B` Active, `256` tok/wl)**:
       - `Pure N=1` (`none`): `8.78 tok/s` (`W1 = 8.58, W2 = 8.76, W3 = 8.84, W4 = 8.82`) | `MTP-1` (`draft-mtp --draft-max 1`): `12.24 tok/s` (`90.62%` acc; `W1 = 12.45, W2 = 12.70, W3 = 12.02, W4 = 11.66`) | `v3.0 Release` (`draft-mtp` `n_max = 3`): `13.87 tok/s` (`71.62%` acc; `W1 = 16.77, W2 = 17.13, W3 = 12.72, W4 = 10.77`)
       - **`RouteCrack 2.0` (`routecrack2`)**: **`15.88 tok/s`** (**`+80.83%` vs `N=1`, `+29.73%` vs `MTP-1`, `+14.49%` vs `v3.0`**, **`4 / 4` workload wins**: `W1 = 21.98`, `W2 = 17.85`, `W3 = 12.98`, `W4 = 13.47 tok/s`; `82.40%` accept, `mean_len = 3.71`; `100%` greedy bit-exact on structured code & multi-tool JSON `W1`+`W2` [`254/254`], with lossless target-argmax verification on `W3`+`W4` where `batch > 1` GEMM vs `batch = 1` GEMV FP32 FMA rounding diverges at near-tied logits — identical to `MTP-1` and `v3.0` `draft-mtp`).
     - **`DeepSeek-V4-Flash-0731-MaxQ-v4` (`284.3B`, `13.2B` Active, `192` tok/wl, `--load-mode none --repack`, unpruned `Top-6`)**:
       - `Pure N=1` (`none`): `6.80 tok/s` (`W1 = 6.48, W2 = 6.70, W3 = 6.90, W4 = 7.01`, `VmHWM = 58.71 GiB`) | `v3.0 Release` (`ngram-map-k`): `7.73 tok/s` (`W1 = 11.90, W2 = 7.39, W3 = 6.74, W4 = 6.55`, `85.49%` acc, `mean_len = 2.42`, `VmHWM = 59.11 GiB`; `W2` diverged at token 120)
       - **`RouteCrack 2.0` (`routecrack2` + `kRC2HeavyMoEDraftlessArbiter`)**: **`7.79 tok/s`** (**`+14.51%` vs `N=1`, `+0.84%` vs `v3.0`**: `W1 = 12.31` [`+90.0%` vs `N=1`, `+3.4%` vs `v3.0`, `100%` exact], `W2 = 7.55` [`+12.7%` vs `N=1`, `+2.2%` vs `v3.0`, **`100%` exact**], `W3 = 6.74` [`-2.4%` vs `N=1`, tied vs `v3.0`, `59.3%` vs `55.6%` acc], `W4 = 6.49 tok/s` [`-7.4%` vs `N=1` on high-entropy prose where `284B` DDR5 `256`-expert pull cost dominates n-gram misses, `36.4%` acc]; `45.0–50.5 tok/s` prefill, `85.92%` accept, `mean_len = 2.97`, `VmHWM = 59.11 GiB`).
     - **`NVIDIA-Nemotron-3.5-30B-A3B` (`30B`, `3B` Active, `256` tok/wl, benchmarked on `Fractal-MXFP4`)**:
       - `Pure N=1` (`none`): `22.60 tok/s` (`W1 = 22.20, W2 = 22.57, W3 = 22.69, W4 = 22.61`) | `v3.0 Release` (`ngram-map-k`): `27.13 tok/s` (`W1 = 42.54, W2 = 26.08, W3 = 22.65, W4 = 23.80`, `71.86%` acc, `mean_len = 3.18`; `W2` diverged at token 57)
       - **`RouteCrack 2.0` (`routecrack2` + `kRC2DraftlessArbiter`)**: **`28.20 tok/s`** (**`+24.78%` vs `N=1`, `+3.96%` vs `v3.0`**: `W1 = 42.18` [`+90.0%` vs `N=1`, `-0.85%` vs `v3.0`, `100%` exact], `W2 = 28.83` [`+27.7%` vs `N=1`, `+10.5%` vs `v3.0`, **`100%` exact**], `W3 = 22.97` [`+1.4%` vs `v3.0`], `W4 = 24.72 tok/s` [`+3.9%` vs `v3.0`]; `78.59%` accept, `mean_len = 3.35`).
3. **Engine Polish, Shallow-Clone `b12416` UI Pinning, & Cross-Platform Fleet Defaults ([`modchip`](modchip), [`install.sh`](install.sh), [`scripts/build_zen5_llama.sh`](scripts/build_zen5_llama.sh), [`apple-silicon/`](apple-silicon/README.md), [`windows/`](windows/README.md), [`fedora/`](fedora/README.md))**:
   - Eliminated spurious `common_fit_params` extra-model context warnings (`common/fit.cpp`) when `--spec-type routecrack2` runs in draftless mode on non-MTP models (`n_layer_nextn == 0`).
   - Pinned `HF_UI_VERSION=b12416` and `-DLLAMA_BUILD_NUMBER=12416` in `scripts/build_zen5_llama.sh`, `apple-silicon/build-dsv4-engine.sh`, and `windows/build_patched_engine.ps1` so `--depth 1` shallow clones of `llama.cpp @ de32b268c` never hit `b1` web-UI asset hash mismatches.
   - Defaulted all presets across `./modchip`, `install.sh`, `scripts/llama_modchip.py`, `scripts/check_cpu_readiness.py`, `apple-silicon/`, `windows/`, `fedora/`, and `systemd/` to `--spec-type routecrack2` while retaining `MODCHIP_SPEC_TYPE` overrides (`draft-mtp`, `ngram-map-k`, `ngram-simple`, `none`). **Zero GGUF checkpoint changes** — all `v3.0` GGUF SHA-256s remain 100% identical.
4. **12 Static-`libgomp` Portable `GLIBC_2.30` Linux `x86_64` Binaries, Tarball & Patch (`SHA256SUMS`)**:
   - Built on `ubuntu:20.04` (`GLIBC <= 2.30`, static `libgomp.a` + `libstdc++.a` + `libgcc.a`, `0` `%zmm` in `-avx2`, `0` `vdpbf16ps` in `-avx512`, `0` dynamic `libgomp.so` dependencies):
     - `abc54c7960ca1cff00bcd9e0fd9b78f7400cc1f86629492127f8d481245d81b2  llama-modchip-v3.1.patch`
     - `6d9af61a8e4aaf79a3d3f023369154eedca192a8e1b47b251ef14934685d75d6  llama-server-modchip-linux-x86_64-avx512`
     - `32f819919aa494938c909531ad5484c8fa432968d0cfa0c0e2b27a11aa2dc3ee  llama-server-modchip-linux-x86_64-avx2` *(and `llama-server-modchip-linux-x86_64`)*
     - `882ab9e9726a4096b6b66c3ac4a88294ea1f5cdeb63f5b24af80abd70daf6f8a  llama-cli-modchip-linux-x86_64-avx512`
     - `1bc612972acad80774530d7d423c8676cfdeecbe5f1cfda2691aa2df4d6e28b2  llama-cli-modchip-linux-x86_64-avx2` *(and `llama-cli-modchip-linux-x86_64`)*
     - `607de30d0396057267d2db9ebd5c0717367e42f97d35d1bef137f8db01facd9f  llama-bench-modchip-linux-x86_64-avx512`
     - `a1f42baa9116cd2e36dc72382a24cac753a0129901b698c7f351de6b664e0617  llama-bench-modchip-linux-x86_64-avx2`
     - `a880a7a98db53de0a579dd1c15a7efb1a614ecec0787d5319b91e58f51e28a53  llama-perplexity-modchip-linux-x86_64-avx512`
     - `071845a173efa1dbe1253eced68913a05199445f677fe72dd4e862917cb40724  llama-perplexity-modchip-linux-x86_64-avx2`
     - `97930d119cc54913c2f5b4494566bc563bd18f285722ed41cb16df3de4a36cd2  llama-quantize-modchip-linux-x86_64-avx512`
     - `1e7b5d489e5b064b10479eed5ecf3d8c48ed9e42a996eada191cada94a97c576  llama-quantize-modchip-linux-x86_64-avx2`
     - `258c85d4d9a4b4953fb82fbfa18cb0e3dd867b00ccff74e04d9867376c4ea60b  llama-modchip-v3.1.0-linux-x86_64.tar.gz`

---

## `v3.0` — Unified 3-Tier RAM Lineup (`16 GB` `Nemotron-3.5` · `32 GB` & `64 GB` `Qwen3.8-Flash-Next` + `DeepSeek-V4 284B`), Zero-Collision ABI (`types 44/45`), 512-Bit `Q1_0`/`Q2_0`/`GDN` Engine, Zero-Copy 3D MoE `--repack`, & Static-`libgomp` `GLIBC_2.30` Binaries

**Release Date:** November 2026  
**Highlights:**
1. **Donor-Free `Qwen3.8-Flash-Next` (`MaxQ-64GB` & `MaxQ-32GB` Aligned) + Opt-In `Abliterated` Twins & Complete 3-Tier RAM Matrix**:
   - **`MaxQ-64GB` (`57,969,748,352 B` = `53.9885 GiB`, `1,086` standard `ggml` tensors, `max_type = 42`, `0` custom types)**:
     - Shard 1 (`46,449,692,736 B` = `43.2596 GiB`, `SHA256 = f2b8bc79acb4b4d79033acd91c9c360ba96da92cd5841512befc450e15f4786f`) + Shared Shard 2 (`11,520,055,616 B` = `10.7289 GiB`, `SHA256 = 86b79714867743ddf5911ee7dff2717ae275f870551d86469cbdbf026c6b552e`, `per_layer_token_embd.weight [256, 320001536]` in `Q1_0 = 41`) + optional `mmproj-Qwen3.8-Flash-Next-BF16.gguf` (`907,542,880 B`, `SHA256 = ef2af1d6aa8a22740c7252bc7ce40c5c2f1249aa8d9c8499a4d4572c3cfdf9df`).
     - Compresses the `320M`-row Per-Layer Embedding (`PLE`) table from `26.82 GiB` (`IQ4_NL`) to **`10.73 GiB` (`subspace-compressed Q1_0`)**, reinvesting **`+16.09 GiB`** into **all `512/512` unpruned routed experts** (`K = 640`), calibration-optimized signed-scale `Q2_0`, and the built-in `blk.48` NextN Multi-Token Prediction (`MTP`) module (`0.81 GiB`).
     - **Blind `wiki-alt.txt` (`40 × 512` chunks, `0.000000%` 8/13-gram overlap with calibration) vs. Donor-Free `BF16` Reference (`Mean PPL(base) = 2.776624 ± 0.054868`)**: Achieves **`Mean PPL = 3.432500 ± 0.070829`** (`3.43825 ± 0.07119` under `v3.0` default `--repack`), **`Mean KLD = 0.497117 ± 0.009892`**, **`Median KLD = 0.105952`**, and **`Same top p = 78.314 ± 0.408%`**, outperforming `ISTA-DASLab GSQ-RCO-Coder-IQ1_M` (`54.397 GiB` / `58,408,584,928 B`, `256/512` pruned experts, no MTP: `Mean PPL = 5.091640 ± 0.121418`, `Mean KLD = 0.930241`, `Median KLD = 0.296442`, `Same top p = 69.382%`) by **`-1.6591` PPL** (`3.53×` smaller PPL degradation over `BF16`), **`-46.6%` Mean KLD**, and **`-64.3%` Median KLD** while `0.41 GiB` smaller.
   - **`MaxQ-32GB` (`38,341,683,424 B` = `35.7085 GiB`, `1,128` standard `ggml` tensors, `max_type = 42`, `0` custom types)**:
     - Shard 1 (`26,821,627,808 B` = `24.9796 GiB`, `SHA256 = 06cb65f9cf6e510cd16500ca1719701a0ffa13dcaa4c4d0cc135e4f2071a8b4d`, `42` ConeCollapsed `K = 512` layers with `42 × F32` `ffn_down_exps.bias` + `7` `K = 640` boundary layers + `blk.48` MTP) + Shared `10.7289 GiB` Shard 2 (`86b79714...`) demand-paged via NVMe `mmap`.
     - **32 GB Consumer Exclusivity (`18`-Checkpoint Hugging Face Audit)**: Across all `18` published `Unsloth` and `ISTA-DASLab` `Qwen3.8-Flash-Next` GGUFs (`54.40–329.72 GiB`), **`0 / 18` fit inside a 32 GB host (`<= 28.5 GiB`)**. `MaxQ-32GB` passes strict Linux Cgroup v2 enforcement (`memory.max = 28.5 GiB`, `MemorySwapMax = 0`, `oom_kill = 0`) at **`VmHWM = 26.91–27.44 GiB <= 28.5 GiB`** with blind `wiki-alt.txt` **`Mean PPL = 5.812001 ± 0.140197`** (`5.80406` repack) and **`Mean KLD = 1.006916 ± 0.014944`**.
   - **Opt-In Abliterated Twins (`qwen38-64gb-ablit` & `qwen38-32gb-ablit`, `v3.0-r2`)**:
     - Applies refusal-geometry projection onto late residual/FFN layers alongside synchronized `blk.48` `NextN` MTP alignment so speculative drafting stays synchronized on uncensored completions (`0 / 100` refusals vs. `99 / 100` upstream at `0.0818` KLD, while keeping early layers & `token_embd` untouched):
       - **`MaxQ-64GB-Abliterated`**: Shard 1 = **`46,449,692,736 B`** (`1,085` tensors: `1,058` bit-identical to `MaxQ-64GB`; `SHA256 = 1dac27e81a3a73dcec21edea78f224eb48393a726e3f9ee7676c603d3174e82f`) + Shared Shard 2 (`11,520,055,616 B`, `SHA256 = 86b79714867743ddf5911ee7dff2717ae275f870551d86469cbdbf026c6b552e`) + optional `mmproj` (`907,542,880 B`, `SHA256 = ef2af1d6aa8a22740c7252bc7ce40c5c2f1249aa8d9c8499a4d4572c3cfdf9df`).
       - **`MaxQ-32GB-Abliterated`**: Shard 1 = **`26,821,627,808 B`** (`1,127` tensors: `1,095` bit-identical to `MaxQ-32GB` with aligned ConeCollapse bias; `SHA256 = 09b54c335505f9f609415dbc774868ad5ae188f17e873dead3ec743ec84e1009`) + Shared Shard 2 (`86b79714...`) + optional `mmproj` (`ef2af1d6...`).
     - **`blk.48` MTP Synchronization & Edition Positioning**: Speculative `draft-mtp` retains `81–85%` acceptance on live multi-turn tool-calling at `13.2–14.8 t/s` (`VmHWM = 46.34 GiB` on `64GB` and `28.40 GiB <= 28.5 GiB` on `32GB`), positioning Aligned `MaxQ-64GB` / `MaxQ-32GB` as the default pure software-engineering flagships and `*-ablit` strictly for opt-in security research, reverse engineering, red-team auditing, and uncensored legal/policy analysis (configure `--temp 0.6 --top-p 0.95 --top-k 20 --presence-penalty 0.2 --repeat-penalty 1.05` on `32GB` presets to prevent low-bit greedy tail loops).
   - **16 GB `NVIDIA-Nemotron-3.5-30B-A3B` Donor-Free `MaxQ-16GB` + Zero-Recompute `42/43 -> 44/45` Fleet Unification**:
     - **`NVIDIA-Nemotron-3.5-30B-A3B-MaxQ-16GB` (`14,382,336,640 B` = `13.3946 GiB < 13.50 GiB`, `SHA256 = 26b884d70a52046a7198c4e01cac397af8bf44584b04cdcf59f896145587db67`)**: Built 100% donor-free from `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`401` standard `ggml` tensors: `{F32: 237, Q4_0: 70, Q8_0: 48, MXFP4(39): 28, Q2_0(42): 18}`, `max_type = 42`, **`0` custom types**; `0.000000%` 8/13-gram calibration overlap vs `wiki-alt.txt`) for native unmodified `llama.cpp`, Apple Silicon Metal, CUDA, Vulkan, and `LM Studio`. Verified under hardware-enforced Linux Cgroup v2 (`MemoryMax = 15.0G`, `MemorySwapMax = 0`, `-c 32768 -ub 512 -fa on -ctk q8_0 -ctv q4_0`, `oom = 0`) at `/proc/<pid>/status` **`VmHWM = 14.3040 GiB <= 15.0 GiB`** (`RssAnon = 0.9097 GiB` + `RssFile = 13.3942 GiB`; process `VmHWM` quoted over cgroup `memory.peak = 0.949 GiB` page-cache delta), delivering **`188.29 t/s` mean (`194.05` peak) `pp512`** and **`15.10 t/s` mean (`15.75` peak) `tg128` pure `N=1`** (`3/3` bit-exact) plus **`27.80 t/s` (`94.44%` accept) on `MiniLRU` code refactoring** (`merge_intervals` + OpenAI multi-turn tool-calling `PASS`).
     - **Zero-Recompute `42/43 -> 44/45` Migration & Transparent `40 × 512` `wiki-alt.txt` Ladder (vs. `16.07 GiB` `MXFP4` ref `6.5962 ± 0.1729`)**: Patches strictly `47` header bytes (`46` `ttype` + `1` `general.file_type`, **`0` payload bytes altered**) across `VQ3-64` (`14,282,559,040 B`, `SHA256 = 04a460cdd831002d80b2f47ec5d70e7a92227abcf0a57f31ad73fe0bd50e711f`, **`PPL = 6.7614`**, `Mean KLD = 0.0871` — highest-accuracy `16 GB` CPU-Turbo flagship), `Fractal-64` (`15,420,034,624 B`, `SHA256 = 3a3a09eac29b5906397ca6a93d2ff0f566fca0bdd365294d067aeb5d0ebf4a1b`, **`PPL = 6.6533`**, `Mean KLD = 0.0688`), and `Abliterated-VQ3-64` (`14,282,559,488 B`, `SHA256 = 75da8372f3896bfacd103f3cb85bf22b729d39cb1efce82fb3c838ab2af53e57`), alongside universal std-`ggml` `MaxQ-16GB` (**`PPL = 7.3129 ± 0.1923`**, `Mean KLD = 0.1722`, `Median KLD = 0.0698`, `Same top p = 83.431%`) and 64 GB `DeepSeek-V4-Flash-0731-MaxQ-v4` (`57.99 GiB`, `6112e887...` / `5d85c740...` / `a8654d4d...`). *(Note: Nemotron's default Jinja template enables `<think>...</think>` reasoning; set `max_tokens >= 4096` for thinking or pass `enable_thinking: false` / `--reasoning-budget 0` for concise direct/JSON replies.)*
2. **Unified `llama-modchip v3.0` Engine Patch (`patches/archive/llama-modchip-v3.0.patch`) & Zero-Collision Custom Types (`44` & `45`)**:
   - **Zero Upstream Type Collision**: Preserves upstream `GGML_TYPE_Q2_0 = 42` (`18 B / 64 W` = `2.25 bpw`, `QK2_0 = 64`) and `GGML_TYPE_F8_E4M3 = 43` untouched; relocates `Fractal-64` (`30 B / 64 W`) to `GGML_TYPE_FRACTAL_64 = 44` and `LUT-VQ3-64` (`24 B / 64 W`) to `GGML_TYPE_VQ3_64 = 45`. A single binary built from `ggml-org/llama.cpp @ de32b268c4ad55d45f3b7b16c029f4e077f4ba74` + `llama-modchip-v3.0.patch` (`SHA256 = b14475aa5350d632551b5f4261017e5ccb648750f8c6c9975255a171c367fbf0`) runs the entire `16 GB / 32 GB / 64 GB` fleet across Linux, macOS Metal, Windows, CUDA, and Vulkan.
   - **Zero-Copy 3D MoE `--repack` Cure & `q8_cache` / `params->wdata` Aliasing Fixes**: Fixes upstream `ggml_compute_forward_mul_mat_tiled` / `mul_mat_id_tiled` `q8_cache` workspace aliasing (`ggml_cpu_get_q8_wdata`), clears `last_mmid_ids_data` on every non-`MUL_MAT_ID` node, fixes `repack.cpp` stride/unaligned-load bugs, skips heap repacking on 3D MoE tensors (`ne[2] >= 64`) so zero-copy `mmap` is preserved (`MaxQ-64GB` `RssAnon` reduced `5.4×` from `9.81 GiB` to **`1.81 GiB`**, `draft-mtp` acceptance restored from `0%` to **`93.00%`**, `batch=1` `--repack` vs `--no-repack` `KLD = 0.00000 ± 0.00000`), and aligns `MADV_HUGEPAGE` inward to `2 MiB` boundaries (`src/llama-mmap.cpp`) so lazy PLE ranges are never pre-faulted.
   - **512-Bit `Q1_0`/`Q2_0`/`MXFP4` Kernels & Multi-Threaded `GATED_DELTA_NET`**: Adds AVX-512 VNNI/BW single-col & multi-col (`1x8/4/3/2`) kernels for `Q1_0 (41)`, signed-scale `Q2_0 (42)`, overflow-free `Q8_0`, and `MXFP4`, eliminates inner barriers in multi-threaded 8-`zmm` FMA `GATED_DELTA_NET`, restores `4*nth` dynamic causal-triangle load balancing on `FLASH_ATTN_EXT` prefill (`neq1 > 1`), and widens `Stockfish-PVS v2` / `RouteCrack` token IDs to 32-bit `llama_token` (`248,320` vocab safe).
3. **Empirical Speedups, Transparent Attribution, & Runtime Defaults ([`modchip`](modchip), [`install.sh`](install.sh), [`scripts/llama_modchip.py`](scripts/llama_modchip.py))**:
   - **Combined `v3.0` Engine + Non-Convoy `-t $((N_CORES - 1)) --poll 0` Throughput (`16` Zen 5 vCPUs, default `--repack` ON)**:
     - **`MaxQ-64GB` (`draft-mtp`)**: `pp512` `39.24 ->` **`71.97 t/s` (`+83.4%`)**, `tg128` `7.329 ->` **`12.662 t/s` (`+72.8%` vs Stage 4C `--no-repack`, `4.95×` vs broken pre-`v3.0` repack, peak `12.82 t/s`, `1.988×` over `v3.0 none` `6.368 t/s`, `93.00%` MTP accept, `VmHWM = 45.08 GiB`)**.
     - **`MaxQ-32GB` (`draft-mtp`)**: `pp512` `61.39 ->` **`74.55 t/s` (`+21.5%`)**, `tg128` `9.455 ->` **`11.454 t/s` (`+21.1%` on `p512`, `14.29 t/s` avg / `14.77 t/s` peak on `inplace_edit`, `1.718×` over `v3.0 none` `6.668 t/s`, `VmHWM = 26.91 GiB <= 28.5 GiB`)**.
     - *(Transparent Attribution Note: Stage 4C ran oversubscribed `-t 16 --poll 50 --no-repack` on 16 vCPUs, whereas Stage 4D-1 ran `-t 15 -tb 15 --poll 0 --poll-batch 0` with `v3.0` default `--repack` ON; isolated non-convoy threading accounted for `+25.9% pp / +31.3% tg` on `32GB none`, and `./modchip` + `install.sh` now default `llama-server` to `-t $((N_CORES - 1)) -tb $((N_CORES - 1)) --poll 0 --poll-batch 0`.)*
   - **`248K` Speculative Shootout & `RC_TABLES_DIR=/nonexistent` Isolation**: Built-in `draft-mtp` won cold single-turn `rep 0` `tg128` on **`6 / 6` (`100%`)** of `(edition, prompt)` pairs; zero-weight `Stockfish-PVS v2` (`--spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 3 --spec-ngram-simple-min-hits 1`) achieved **`10.58–12.82 t/s` (`1.67×–1.87×`)** on cold `rep 0` source-in-context refactoring with `+5.6%` to `+11.0%` faster prefill and `-0.53` to `-0.85 GiB` lower `VmHWM`. `./modchip` and `start_server.sh` automatically export `RC_TABLES_DIR=/nonexistent` whenever serving non-Nemotron models so `./workspace/routecrack` Nemotron tables are never loaded by mistake.
   - **`/dev/shm` Hybrid State Save/Restore (`MaxQ-32GB`, `512` tok)**: Restores the `233.14 MiB` (`244,461,872 B`) `36 GDN + 12 GQA` state in **`38.49 ms` avg (`38.16 ms` min, `5.92 GiB/s`, `161.96×` faster than `6.18s` prefill; `~19 ms` / `120.6 MiB` with `--ctx-checkpoints 0`)** with 100% bit-exact continuation (`SHA256 = 8e5a6444...`).
   - **Sampling & `<think>` Guidance**: `MaxQ-32GB` (`1.63 bpw`: `2/8` blind pass at greedy `temp=0`, `3/8` greedy repetition loops without penalties vs. `MaxQ-64GB` `5/8` pass [`5/5` within `4,096` cap, `0/8` loops]) defaults to `--temp 0.6 --top-p 0.95 --top-k 20 --presence-penalty 0.2 --repeat-penalty 1.05` in `./modchip`; when enabling `<think>` mode, set `max_tokens >= 16384` (or `enable_thinking=False` for `<= 4096` caps). Unpatched upstream `llama.cpp` users should pass `--no-repack` (`-nr`); not needed on `v3.0`.
4. **12 Static-`libgomp` Portable `GLIBC_2.30` Linux `x86_64` Binaries (`SHA256SUMS`)**:
   - Links `libgomp.a`, `libstdc++.a`, and `libgcc.a` statically (`NEEDED = [libdl.so.2, libpthread.so.0, libm.so.6, libc.so.6, ld-linux-x86-64.so.2]`, `max_glibc <= 2.30`, `0` external OpenMP runtime needed) and removes internal weight-building scripts from the public runtime tree:
     - `54af3232375ede820f91143c106a594c83b815a3dca66fe98ab08bcb8b63d4f0  llama-server-modchip-linux-x86_64-avx512`
     - `0f0c07f97a98d8aeb9a012264fdeff5a787d2104a2afb122052bfe0a21c2d1a9  llama-server-modchip-linux-x86_64-avx2` *(and `llama-server-modchip-linux-x86_64`)*
     - `531d870988dcc580322341d2bbd7f0cf6b6cc3b3376a2e86d092a021f7cddba2  llama-cli-modchip-linux-x86_64-avx512`
     - `49a918206afe371d16ab14fd66d9cc87e35c7f8c0471c2cc13c759f2e0350d03  llama-cli-modchip-linux-x86_64-avx2` *(and `llama-cli-modchip-linux-x86_64`)*
     - `7ad8253fb9c3a779be58122adc51ea9786bb391acb49d3cbfa6280cedb01e9d8  llama-bench-modchip-linux-x86_64-avx512`
     - `fa8a055799bb2f65df8c6077f1377b81bfeda4efe3851639d05c1b44c3fa45e8  llama-bench-modchip-linux-x86_64-avx2`
     - `003f452008972fb8696f7ea2800cfede360ba2a2c32f0a605fba2463b66bcadb  llama-perplexity-modchip-linux-x86_64-avx512`
     - `f77c3581d37fa6920daec6938abc5767675b430130eed03ec05e68c6e6d4b624  llama-perplexity-modchip-linux-x86_64-avx2`
     - `befa4842fa09a061d4fe3376d226ed4ad2dafa8c149db10c06b37f85e59e3f94  llama-quantize-modchip-linux-x86_64-avx512`
     - `521d9bf53f888c71e158732cd2c0b14e80a5e3d2005aed5f7a3e204ebfba9bbb  llama-quantize-modchip-linux-x86_64-avx2`

---

## `v2.5.5` — 100% Donor-Free `DeepSeek-V4-Flash-0731-MaxQ-v4` (`57.99 GiB` ConeCollapse + DualGram, Universal Metal/CUDA/Vulkan/CPU Compatibility), Hardened Cross-Platform Loader, & Full 51-Chunk / 49-Chunk Blind `ref5632.kld` Evaluation

**Release Date:** November 2026  
**Highlights:**
1. **100% Donor-Free `DeepSeek-V4-Flash-0731-MaxQ-v4` (`57.99 GiB` / `62,270,037,248` B `< 58.000 GiB`, `1,362` Tensors, Zero Custom Tensor Types)**:
   - Built hermetically from upstream [`deepseek-ai/DeepSeek-V4-Flash-0731`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) (`@ 7872f01b1d1fe23eabc4c98b48bffcef5a386062`) with **zero donor GGUF weights**:
     - **Universal Upstream Backend Compatibility (`0` custom tensor types)**: Replaces all `317` custom `Fractal-64` tensors of `MaxQ-Fractal` with `0731`-imatrix-weighted standard `ggml` formats (`Q8_0`/`Q6_K`/`Q5_K`/`Q4_K` for MLA, Indexer compressors, and shared experts), making `MaxQ-v4` the **first `< 58 GiB` `MaxQ` checkpoint 100% natively compatible with Apple Metal GPU, NVIDIA CUDA (with automatic `MUL_MAT_ID + ADD_ID` kernel fusion), Vulkan, ARM64 NEON, and x86 AVX2/AVX-512**.
     - **Pareto-Dominant ConeCollapse + FP64 Woodbury DualGram (`NC = 384`)**: Retains `9` full-width `K = 2048` anchor layers (`alpha = 1.0000`) and gently collapses `34` interior layers to `K = 1792` (`-12.5%` tail) with shrunk residual centroid bias (`blk.*.ffn_down_exps.bias`) and mixed-precision routed experts (`MXFP4`, `IQ2_XXS`, `IQ1_M`, and `IQ1_S`).
   - **Lineage & Calibration Provenance**:
     - **Imatrix Provenance**: Blends `@antirez`'s public `1.5M`-token `DeepSeek-V4-Flash-chat-v2-routed-moe-ds4-1p5m.dat` (`antirez/deepseek-v4-gguf @ f71f23d5`, collected on pre-`0731` `chat-v2` activations; zero donor weights) with pure `0731` activation statistics across freshly quantized projections (`Shard-1` records `deepseek4.expert_feed_forward_lengths` and combined imatrix metadata).
     - **DualGram & Calibration Corpus**: Solves the $\kappa_2 \le 86.33$ FP64 Cholesky dual system $(H_c H_c^\top + \lambda I_{384}) Z = H_c$ against a held-out zero-overlap natural UTF-8 & code calibration mix (`0.0000%` $\ge 8$-gram overlap with `wiki-alt.txt`, `wiki.test.raw`, and `eval_quality_and_tools.py`).
2. **Full 51-Chunk `ref5632.kld` & Gate-Free 49-Chunk Blind Split (`3..51`) Verification ([`benchmarks/results/atomicchat_wikialt_ctx5632_51c_dsv4_maxq_v4.log`](benchmarks/results/atomicchat_wikialt_ctx5632_51c_dsv4_maxq_v4.log), [`benchmarks/QUALITY_GATE_VQ3_64.md`](benchmarks/QUALITY_GATE_VQ3_64.md))**:
   - **Full 51-Chunk `AtomicChat ref5632.kld` (`1..51`, `143,565` scored tokens vs. `Mean PPL(base) = 4.331017 ± 0.027402`)**:
     - **`MaxQ-v4` (`57.99 GiB`, 100% Donor-Free)**: **`Mean PPL(Q) = 6.8592 ± 0.0482`** (`-6.01%` vs `MaxQ-Fractal` `7.2977 ± 0.0504`), **`Mean KLD = 0.648514 ± 0.003535 nats`** (`-12.36%` vs `MaxQ-Fractal` `0.739998`), **`Median KLD = 0.183817 nats`** (`-32.02%` vs `MaxQ-Fractal` `0.270386`), **`90% KLD = 1.706097`**, **`Max KLD = 20.542444`** (`-3.74%` vs `MaxQ-Fractal` `21.341202`), **`RMS Δp = 27.562 ± 0.095%`**, **`Median Δp = -0.733%`**, and **`Same top p = 73.283 ± 0.117%`** (`+2.886` pp vs `MaxQ-Fractal` `70.397%`).
   - **Strictly Unseen 49-Chunk Partition (`3..51`, `137,935` scored tokens — excluding diagnostic gate chunks `1..2`)**:
     - Because chunks `1..2` (`5,630` tokens) were inspected 4 times during `K=2048` uncentered DualGram & `output_norm` `tau=1.0` validation, separating `3..51` eliminates gate selection bias: on unseen chunks `3..51`, `MaxQ-v4` achieves **`PPL(Q) = 6.8471`** (`-6.12%` vs `MaxQ-Fractal` `7.2938`), **`Mean KLD = 0.625743 nats`** (`-12.84%` vs `MaxQ-Fractal` `0.717907`), **`RMS Δp = 26.726%`** (vs `29.054%`), and **`Same top p = 73.595%`** (`+2.894` pp vs `70.701%`). Relative to an internal `AtomicChat AD-BF16 + AD-IQ1_M` donor hybrid ablation (`MaxQ-v3`, `57.88 GiB`), donor-free `MaxQ-v4` significantly wins on unseen `3..51` **`Mean KLD`** (`0.62574` vs `0.64872`, `-3.54%`, `39/49` chunks, paired $p = 6.58 \times 10^{-5}$), **`RMS Δp`** (`26.726%` vs `27.519%`, `43/49` chunks, $p = 8.84 \times 10^{-10}$), and **`Same top p`** (`73.595%` vs `72.443%`, `+1.152` pp, `46/49` chunks, $p = 1.26 \times 10^{-13}$), while matching unseen **`PPL(Q)`** (`6.8471` vs `6.8556`, `-0.12%`, statistical parity $p = 0.840$).
3. **Cross-Platform ConeCollapse Loader, Header Bounds Validation, & `deepseek4.cpp` IPC Cleanup (`patches/deepseek-v4-flash-fractal-256k.patch`, `patches/dsv4-64gb-cpu.patch`, [`scripts/build_zen5_llama.sh`](scripts/build_zen5_llama.sh), [`scripts/llama_modchip.py`](scripts/llama_modchip.py))**:
   - Unified per-layer `n_ff_exp_i` (`1792` / `2048`), `o_lora_rank_i`, and optional `blk.*.ffn_down_exps.bias` (`GGML_OP_ADD_ID`) loading across both `deepseek-v4-flash-fractal-256k.patch` (Linux/Windows) and `dsv4-64gb-cpu.patch` (macOS Apple Silicon Metal), and removed all legacy `/tmp/dsv4_moe_cfg.bin` and hardcoded local model-store paths from `src/models/deepseek4.cpp`.
   - Added strict GGUF dimension & superblock alignment checks in `llama_model_deepseek4::load_arch_tensors` (`n_ff_exp_i in [256, 8*n_ff_exp]`, `% 256 == 0`, `% ggml_blck_size(down_meta->type) == 0`; `o_lora_rank_i in [64, 4*o_lora_rank]`, `% 64 == 0`), raising a clean `std::runtime_error` on malformed GGUFs instead of triggering `GGML_ASSERT` `abort()`.
   - Updated [`install.sh`](install.sh), [`modchip`](modchip), [`windows/modchip_dsv4.ps1`](windows/modchip_dsv4.ps1), [`apple-silicon/run-dsv4.sh`](apple-silicon/run-dsv4.sh), and [`scripts/llama_modchip.py`](scripts/llama_modchip.py) to auto-detect `MaxQ-v4` and variable-width `deepseek4.expert_feed_forward_lengths`.

---

## `v2.5.4` — `./modchip bench` & Chat UX Fixes, Non-BMI2 `VQ3_0` Scale Unpack & Kernel Test Fixes, Cross-Platform Windows/macOS/Docker Onboarding, & Benchmark Table Precision

**Release Date:** November 2026  
**Highlights:**
1. **`./modchip bench` Crash Fix & Dynamic Neutral System Prompt in `./modchip chat` ([`scripts/chat.py`](scripts/chat.py))**:
   - Fixed a `NameError: name 'prompt_label' is not defined` (and remote-endpoint `UnboundLocalError` on `cpu`/`ram`) at the end of `run_benchmark_suite()` when generating the pre-filled GitHub Leaderboard submission URL in `./modchip bench` and `/bench`.
   - Replaced the hardcoded Italian `DeepSeek-V4` / `Ryzen 9 9955HX` system prompt in `./modchip chat` with `build_chat_system_prompt()`, which reflects the active served model (`Nemotron`, `DeepSeek-V4`, `Qwen`, etc.) and detected host hardware, responds in the user's language, and updates dynamically on `/model`.
2. **Non-BMI2 `VQ3_0` Scale Unpack Fix, `test-quantize-fns` Coverage, & Transcode Layout Parity (`vq3/vq3_codebook.h`, `patches/lut-vq3-64-avx512-vbmi.patch`, `vq3/test_vq3_ggml_kernels.c`, `vq3/vq3_enc_lib.c`, `patches/dsv4-ipc-hardening.patch`)**:
   - Fixed a bit-carry bug (`|=` $\to$ `+=`) in the `#else` non-`__BMI2__` fallback of `ggml_vq3_unpack_scales` (`m_all = 0x0202020202020202ULL`), eliminating scale error when compiled without `-mbmi2` (such as MSVC or non-BMI2 scalar builds; distributed Linux `-avx512`/`-avx2` binaries use `__BMI2__` `_pdep_u64` and were unaffected, and **zero GGUF weights changed**).
   - Replaced AVX512DQ `_mm512_extractf32x8_ps` in `ops.cpp` with pure AVX512F `_mm512_extractf64x4_pd`, added `GGML_TYPE_VQ3_0` thresholds to `tests/test-quantize-fns.cpp` (verified `PASS` on both `-avx2` and `-avx512` `GLIBC_2.30` builds), aligned `dequantize_row_q2_0_local` in `vq3/vq3_enc_lib.c` (`--aggressive` optional transcoder) to `quants.c`'s transposed `qh` layout, and tightened `vq3/test_vq3_ggml_kernels.c` to validate both near-zero cancellation and positive-signal relative error (`exit 0` under both `-mbmi2` and `-mno-bmi2`).
3. **Windows 11 Speculative Flag Detection (`Issue #33`), `-Target nemotron`, & `-Cuda` ISA Auto-Detection ([`windows/modchip_win.ps1`](windows/modchip_win.ps1), [`windows/build_patched_engine.ps1`](windows/build_patched_engine.ps1), `patches/zen5-nemotron-256k-optimizations.patch`, [`windows/modchip_dsv4.ps1`](windows/modchip_dsv4.ps1))**:
   - Fixed `modchip_win.ps1` matching `--spec-ngram-size-n` inside `llama-server.exe --help` removal warnings before checking `--spec-ngram-simple-size-n` (thanks to `@kevinblo` in [Issue #33](https://github.com/synchopate/llama-modchip/issues/33)), and removed legacy `--draft-max`.
   - Guarded POSIX `<sys/mman.h>` / `<fcntl.h>` / `<unistd.h>` includes directly with `#if defined(__linux__)` in `zen5-nemotron-256k-optimizations.patch`, made `build_patched_engine.ps1 -Target nemotron` idempotent, and replaced unconditional `-DGGML_AVX512=ON` under `-Cuda` with host AVX-512 VBMI auto-detection so AVX2 + RTX PCs never hit `STATUS_ILLEGAL_INSTRUCTION`.
4. **macOS (`Darwin`), `.modchip_workspace`, Docker `/dev/shm` Guard, & Standalone `llama_modchip.py` Parity ([`install.sh`](install.sh), [`modchip`](modchip), [`scripts/build_zen5_llama.sh`](scripts/build_zen5_llama.sh), [`apple-silicon/run-server.sh`](apple-silicon/run-server.sh), [`scripts/llama_modchip.py`](scripts/llama_modchip.py))**:
   - Replaced GNU-only `realpath -m` and bare `sha256sum` with portable POSIX/Python + `shasum -a 256` helpers, persisted custom `--workspace` paths via `.modchip_workspace` across `./modchip` and `./scripts/chat.py`, automatically bypassed `/dev/shm` slot-snapshot allocation in `64 MiB` Docker containers (`< 1 GiB` tmpfs), routed `Darwin` `dsv4` source builds to `patches/apple-silicon` and `Darwin` `./modchip start` to `${WORKSPACE_DIR}` with unified-memory `--load-mode mmap`, and added RAM-safe `-c 32768 -ub 512`, `--load-mode`, and `DSV4_MOE_CFG_PATH` defaults to standalone `llama_modchip.py --print-cmd` (marking boot-time `#2`/`#9` controls as `BOOT` in `--tui`).
5. **Benchmark Table Separation, Documentation Precision, & Historical Release Sanitization ([`README.md`](README.md), [`benchmarks/QUALITY_GATE_VQ3_64.md`](benchmarks/QUALITY_GATE_VQ3_64.md), [`docs/NEMOTRON_OPTIMIZATIONS.md`](docs/NEMOTRON_OPTIMIZATIONS.md), [`ARCHITECTURE.md`](ARCHITECTURE.md), [`FAQ.md`](FAQ.md))**:
   - Explicitly separated `Raw Pure Decode (N=1)` from `Served Gate Decode (Stockfish-PVS E2E)` and `In-Context Refactor Burst (M=7)`, footnoted the `13.08 GiB` `--all-up-exps` `eval_nemotron_vq3_64.json` telemetry and `Abliterated-VQ3-64` (`401` total tensors = `76` re-quantized + `325` copied), added `@kevinblo`'s `Ryzen 9 9950X3D` (`9.47 tok/s` `Top-4` / `8.11` `Top-6` 284B & `24.92 tok/s` Nemotron `Q4_0`) leaderboard entries, synchronized all 8 `v2.5.4` `GLIBC_2.30` binaries + `SHA256SUMS` + model cards across all 7 Hugging Face repos (**0 GGUF weight changes**), and added IPC security supersession banners across historical GitHub Releases.

---

## `v2.5.3` — Donor-Free Single-Pass `MaxQ-Fractal` (`1,328 / 1,328` Tensors), Clean GGUF Provenance Headers, IPC-Hardened `GLIBC_2.30` Binaries, Full 51-Chunk `AtomicChat wiki-alt.txt` & True-`BF16` Benchmarks

**Release Date:** November 2026  
**Highlights:**
1. **Donor-Free Single-Pass `DeepSeek-V4-Flash-0731-MaxQ-Fractal` Across All `1,328` Tensors**:
   - Rebuilt `Synchopate/DeepSeek-V4-Flash-0731-MaxQ-Fractal-64GB-CPU-GGUF` (withdrawn Nov 2026 in favor of `MaxQ-v4`; `56.93 GiB` / `61,129,364,160` B, `1.72 bpw` across 3 shards) in a **pure single pass** across all `1,199` non-MoE tensors (`173 × Q6_K + 1 × Q8_0` dense bottlenecks + `317 × Fractal-64` MLA/Indexer tensors) **and** all `129` 3D routed-MoE tensors directly from [`deepseek-ai/DeepSeek-V4-Flash-0731`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) (`@ 7872f01b1d1fe23eabc4c98b48bffcef5a386062`) weighted by Salvatore Sanfilippo's (`@antirez`) `1.5M`-token `DeepSeek-V4-Flash-chat-v2-routed-moe-ds4-1p5m.dat` (`antirez/deepseek-v4-gguf @ f71f23d552d664e523b422157b2befbf74040380`, calibrated `2026-05-12` on April `DeepSeek-V4-Flash` `chat-v2` activations), eliminating `v2.5.2`'s donor routed-MoE copying and `ffn_down_exps` double-quantization. Note: `Abliterated-Fractal` Shards 2 & 3 (`6e3f499c...`, `0063f3a9...`) remain the `v2.5.1` single-pass build (with Shard-1 metadata cleaned in `v2.5.3`), verified **byte-identical** to `HEAD`'s `--mode aligned` output on unedited control experts and differing only on the abliterated subset of routed `down_proj` experts.
   - **Measured Impact on 16C Zen 5 (`AMD Ryzen 9 9955HX`, `0 GPUs`, Unpruned `Top-6`)**:
     - **Functional Quality Gate ([`benchmarks/eval_quality_and_tools.py`](benchmarks/eval_quality_and_tools.py))**: Jumps from `64.0 / 80.0` (`24/30` Tools) to **`70.0 / 80.0`** (`30.0/30` Agentic Tool-Calling, `20.0/30` Code Gen, `20.0/20` Long-Context Needle & Math), matching `Abliterated-Fractal` (`70.0 / 80.0`) point-for-point (under `--target-tps 9.0`, `MaxQ-Fractal` scores `89.56 / 100.0` [`8.80 tok/s`, `78.69%` `Stockfish-PVS` acceptance, `58.13 GiB` `VmRSS`], `Abliterated-Fractal` `89.44 / 100.0` [`8.75 tok/s`], and `Fractal-64` / `VQ3` `84.0 / 100.0`). Isolated pure `N=1` unpruned `Top-6` decode (`tg64`, zero speculation) is **`8.66 tok/s`** at **`57.54 GiB` idle / `57.58 GiB` active `VmRSS`** (`36.11 tok/s` cold `pp67` prefill; [`telemetry_n1_dsv4_maxq_v253.json`](benchmarks/results/telemetry_n1_dsv4_maxq_v253.json)).
     - **Same-Recipe ARA Abliteration Delta (`Abliterated-Fractal` vs. `MaxQ-Fractal v2.5.3`)**: 32-probe unconditional step-0 Logit KLD drops **`10.6×`** from `1.0219` down to **`0.0959 nats/tok` (`75.0%` Top-1, `96.9%` Top-5)**, with prefix-matched rollout KLD (`172` positions) at `0.0512 nats/tok` (`90.7%` Top-1, `99.4%` Top-5; [`kld_dsv4_ablit_vs_maxq.json`](benchmarks/results/kld_dsv4_ablit_vs_maxq.json)).
     - **Standard `WikiText-2` (`wiki.test.raw`, `8,192` tok) Perplexity**: `MaxQ-Fractal v2.5.3` improves from `11.7434` to **`11.6139 ± 0.58453`** (statistically tied within `< 0.15σ` with `56.57 GiB` `Fractal-64` `11.5288 ± 0.55630`, while gaining `+6.0` pts on Tool-Calling; `Abliterated`: `11.3944 ± 0.56500`, `VQ3`: `12.2345 ± 0.59759`).
2. **Full 51-Chunk `AtomicChat/dsv4-eval-artifacts` (`wiki-alt.txt`, `-c 5632 -b 5632`) & Direct `Nemotron-30B` True-`BF16` Benchmarks ([`benchmarks/QUALITY_GATE_VQ3_64.md`](benchmarks/QUALITY_GATE_VQ3_64.md), [`benchmarks/results/`](benchmarks/results/))**:
   - **Full 51-Chunk `wiki-alt.txt` (`143,565` scored positions) on `MaxQ-Fractal v2.5.3`**: Achieves standalone `llama-perplexity` **`Final estimate: PPL = 7.2977 ± 0.0504`** across all `51` chunks on Zen 5 CPU (`+60.8%` vs `150.75 GiB` `bullerwins MXFP4_MOE-BF16` `4.5381 ± 0.0292`, `+22.2%` vs `76.87 GiB` `Unsloth UD-IQ1_S` `5.9734`, and `+14.4%` vs `65.42 GiB` `AtomicChat AD-IQ1_M` `6.3813` `Mean PPL(Q)` on `8× RTX 5090`, where `UD-IQ1_S` and `AD-IQ1_M` exceed `64 GB` host RAM and `AtomicChat` notes a `4–5%` `RTX 5090` vs `H100` hardware gap) and **`7.3180 ± 0.1039`** at cumulative chunk `12` (`33,780` scored positions, down from `7.5133` in `v2.5.2`).
   - **Direct `Nemotron-3.5-30B-A3B` True-`BF16` (`58.84 GiB`, `SHA256 = fd513c91...`) Perplexity & 32-Probe / Multi-Step KLD Ladder**: Measured `WikiText-2` (`12,288` tok) directly on the uncompressed `58.84 GiB` `BF16` master (**`6.9582 ± 0.24151`**) and computed direct `BF16` Logit KLD across all variants (`Fractal-64`: `0.1254` step-0 / `0.0929 nats` matched [`81.2% / 89.8%` Top-1]; `VQ3-64`: `0.1495` / `0.0944 nats`; `Abliterated-VQ3-64` vs `VQ3-64` across the `76` `Darkstar`-edited tensors: **`0.0308` / `0.0312 nats` [`92.4%` Top-1, `100.0%` Top-5]**). Committed all four reference Top-64 logit snapshots (`nemotron_bf16`, `nemotron_fractal`, `nemotron_vq3`, `dsv4_maxq`) for offline reproducibility.
3. **Clean GGUF Shard-1 Provenance Metadata Across All 4 `DeepSeek-V4` Repos & `OpenMDW-1.1` Alignment ([`gguf_shard1_metadata_audit.txt`](benchmarks/results/gguf_shard1_metadata_audit.txt))**:
   - Replaced inherited `unsloth` tags and provenance headers in Shard-1 across all four 284B repositories: `MaxQ-Fractal` and `Abliterated-Fractal` carry `general.quantized_by = "Synchopate (llama-modchip)"`, exact `general.base_model.0.revision` (`7872f01b...` / `457210de...`), and `quantize.imatrix.*` (`antirez/deepseek-v4-gguf@f71f23d5/...`), while `VQ3` and `Fractal` explicitly record `general.quantized_by = "Synchopate (llama-modchip); routed-MoE gate/up donor: Unsloth (UD-IQ1_S @ fbbb5b93)"` (`@ fbbb5b93fb787c21338159b0af3318bb3f4d9768`) alongside dedicated donor attribution sections, and aligned all three Nemotron 30B model cards to upstream `openmdw-1.1` (`https://openmdw.ai/license/1-1/`).
4. **C++ IPC Security Hardening Across All Portable `GLIBC_2.30` Binaries & Source Builds (`patches/dsv4-ipc-hardening.patch`, [`scripts/build_zen5_llama.sh`](scripts/build_zen5_llama.sh), [`apple-silicon/build-dsv4-engine.sh`](apple-silicon/build-dsv4-engine.sh), [`windows/build_patched_engine.ps1`](windows/build_patched_engine.ps1))**:
   - Removed legacy world-writable `/tmp/dsv4_moe_cfg.bin` (`0666`), `%TEMP%\dsv4_moe_cfg.bin`, and global `/dev/shm/llama_modchip.bin` fallbacks from compiled C++ binaries (`ggml-cpu.c`, `ops.cpp`, `ngram-map.cpp`) and deleted unreferenced `patches/llama-modchip-dsv4-10tps.patch`.
   - `DSV4_MOE_CFG_PATH` is now strictly opt-in (`0600`, `O_NOFOLLOW`, `S_ISREG`, `st_uid == geteuid()`), `llama_modchip` SHM resolves per-user (`MODCHIP_SHM_PATH` / `$XDG_RUNTIME_DIR/llama_modchip.bin` / `/dev/shm/llama_modchip_<uid>.bin` with `(st_mode & 0022) == 0` + magic check), all 8 `GLIBC_2.30` Linux `x86_64` binaries (`0` `/tmp/dsv4_moe_cfg.bin` & `0` global `/dev/shm/llama_modchip.bin` strings) are synchronized across GitHub Release `v2.5.3` and all 7 Hugging Face repos, and all 7 commit-pinned `MODEL_REV` + `SHA256` manifests are updated in [`install.sh`](install.sh) and [`modchip`](modchip).

---

> [!NOTE]
> **`v2.5.2` Historical Errata (Superseded by `v2.5.3`):** In `v2.5.2`, `MaxQ-Fractal` rebuilt the `1,199` dense/MLA tensors from `0731 @ 7872f01b` while still inheriting routed-MoE tensors from the `VQ3` (`Unsloth UD-IQ1_S @ fbbb5b93fb787c21338159b0af3318bb3f4d9768`) donor lineage, the 12-chunk `wiki-alt.txt` note below highlighted `-20.3%` vs. an uncalibrated `Q2_K` outlier, and standalone C++ invocations without `DSV4_MOE_CFG_PATH` still fell back to `/tmp/dsv4_moe_cfg.bin` (`0666`). All three are superseded in `v2.5.3` above.

## `v2.5.2` — Pure-`0731` `MaxQ-Fractal` Rebuild, Cross-Vendor `AtomicChat wiki-alt.txt` (`ctx=5632`) Benchmarks, 7-Repo `SHA256SUMS` + `GLIBC_2.30` Sync, & CLI/Runtime Hardening

**Release Date:** November 2026  
**Highlights:**
1. **Pure-`0731` `DeepSeek-V4-Flash-0731-MaxQ-Fractal` Rebuild & Upload ([`install.sh`](install.sh))**:
   - Rebuilt `Synchopate/DeepSeek-V4-Flash-0731-MaxQ-Fractal-64GB-CPU-GGUF` (withdrawn Nov 2026 in favor of `MaxQ-v4`; `56.93 GiB`, `61,129,363,936` B) cleanly from [`deepseek-ai/DeepSeek-V4-Flash-0731`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) (`7872f01b1d1fe23eabc4c98b48bffcef5a386062`), correcting `v2.5.1`'s default `--base-model` which had pulled dense/MLA weights from the April `DeepSeek-V4-Flash` repository (`60d8d707`) while copying `0731` routed MoE tensors.
   - Re-measured all continuous and functional metrics on pure `0731` ([`benchmarks/QUALITY_GATE_VQ3_64.md`](benchmarks/QUALITY_GATE_VQ3_64.md), [`benchmarks/results/`](benchmarks/results/)): `WikiText-2` (`wiki.test.raw`, `8,192` tok) `PPL = 11.7434 ± 0.57170` (`-4.01%` vs `VQ3-0731` `12.2345`), 2-pass Top-64 Logit KLD vs `VQ3-0731` reduced from `0.8302` down to **`0.3146 nats/tok` (`83.3%` Top-1, `100.0%` Top-5)**, Logit KLD vs `Abliterated-0731` `1.0219 nats/tok` (`58.3%` Top-1, `91.7%` Top-5), `84.0 / 100.0` Gate (`64.0/80` quality + `20/20` speed at `11.31 tok/s` `80.3%` `Stockfish-PVS` acceptance), and `8 / 8` Dual-Use Security Audit.
2. **Cross-Vendor `AtomicChat/dsv4-eval-artifacts` (`wiki-alt.txt`, `-c 5632 -b 5632`) Evaluation ([`benchmarks/QUALITY_GATE_VQ3_64.md`](benchmarks/QUALITY_GATE_VQ3_64.md))**:
   - Evaluated both 64 GB resident checkpoints across `12` chunks (`67,584` tokens / `33,780` scored positions) on `AtomicChat`'s held-out `wiki-alt.txt` corpus (`-c 5632 -b 5632 --ppl-output-type 1`): **`MaxQ-Fractal-0731` (`56.93 GiB`) achieves `PPL = 7.5133 ± 0.1054`** and **`VQ3-0731` (`56.40 GiB`) achieves `PPL = 7.6579 ± 0.1077`**, outperforming `103.06 GB` `Q2_K` (`9.4237 ± 0.1402` at chunk 12) by `-20.3%` PPL while saving `41.9 GB` of footprint and running 100% resident in `64 GB` RAM *(superseded in `v2.5.3` above by the donor-free single-pass 51-chunk `7.2977 ± 0.0504` evaluation against `MXFP4_MOE-BF16`, `UD-IQ1_S`, and `AD-IQ1_M`)*.
   - Committed reference Top-64 logit snapshots ([`dsv4_maxq_ref_logits.json`](benchmarks/results/dsv4_maxq_ref_logits.json), [`nemotron_fractal_ref_logits.json`](benchmarks/results/nemotron_fractal_ref_logits.json)) and raw `llama-perplexity` logs, and retired the legacy small `n=6` refusal suite from headline comparisons.
3. **7-Repo Hugging Face `GLIBC_2.30` Binary + `SHA256SUMS` Synchronization & Supply-Chain Re-Pinning**:
   - Synchronized identical `GLIBC_2.30` Linux `x86_64` binaries (`llama-{server,cli,perplexity}-modchip-linux-x86_64*`), `SHA256SUMS`, and updated `v2.5.2` model cards across all 7 `Synchopate/*` Hugging Face repositories (`0` SHA-256 mismatches) and pinned all 7 updated 40-char `MODEL_REV` commits in [`install.sh`](install.sh).
4. **Unpruned `Top-6` Default in `llama_modchip.py`, CLI Flag Forwarding, & Cross-Platform Installer Polish ([`scripts/llama_modchip.py`](scripts/llama_modchip.py), [`install.sh`](install.sh), [`modchip`](modchip), [`windows/modchip_dsv4.ps1`](windows/modchip_dsv4.ps1))**:
   - Changed [`scripts/llama_modchip.py`](scripts/llama_modchip.py) default `moe_top_k` from `4` to `0` (unpruned `Top-6` across both `Nemotron-30B` and `DeepSeek-V4`; `Top-4` remains opt-in via `LLAMA_MOE_TOP_K=4` or `--tui`).
   - Added CLI flag forwarding (`"$@"`) to generated `start_server.sh` and `./modchip start` (e.g., `./modchip start -n 4096`), `start_server.sh.bak` backup preservation, configurable `REASONING_FORMAT` / `REASONING_BUDGET`, macOS `sysctl` RAM/core detection in `install.sh`, `libgomp1` diagnostic hints on `--version` smoke-test failure, and safety-aligned default model ordering (`MaxQ -> VQ3 -> Fractal -> Abliterated`) in `windows/modchip_dsv4.ps1`.

---

## `v2.5.1` — Single-Pass `MaxQ-Fractal` 284B Aligned Default, Opt-In `Abliterated` Presets (284B & 30B), Portable `GLIBC_2.30` Linux Binaries, Supply-Chain Pinning, & Reproducible `WikiText-2` Perplexity

**Release Date:** November 2026  
**Highlights:**
1. **Single-Pass `DeepSeek-V4-Flash-0731-MaxQ-Fractal` (`56.93 GiB`, Aligned Default 284B) & Opt-In `Abliterated` Presets**:
   - Published `Synchopate/DeepSeek-V4-Flash-0731-MaxQ-Fractal-64GB-CPU-GGUF` (withdrawn Nov 2026 in favor of `MaxQ-v4`; `56.93 GiB`, 3 shards; rebuilt from pure `deepseek-ai/DeepSeek-V4-Flash-0731` in `v2.5.2`) with `173 × Q6_K + 1 × Q8_0` (`174` total dense bottlenecks, upgrading `130` tensors from `Fractal`/`VQ3` + `43` from `Q5_K`) and `317 × Fractal-64` MLA/Indexer tensors, paired with `@antirez` 1.5M-token imatrix routed MoE. Made `dsv4-maxq` the safety-aligned 284B default alongside `dsv4-ablit`.
   - Published **`Synchopate/NVIDIA-Nemotron-3.5-30B-A3B-Abliterated-VQ3-64-CPU-GGUF`** (`13.30 GiB`) alongside `Synchopate/DeepSeek-V4-Flash-0731-Abliterated-Fractal-64GB-CPU-GGUF` (withdrawn Nov 2026; `56.93 GiB`) as explicit opt-in presets (`nemotron-ablit` and `dsv4-ablit`), gated behind interactive `[y/N]` confirmation or `--accept-abliterated` in non-interactive mode.
2. **Portable `GLIBC_2.30` Linux `x86_64` Binaries (`-avx2` & `-avx512`) & CPUID Fix ([`scripts/build_zen5_llama.sh`](scripts/build_zen5_llama.sh), [`install.sh`](install.sh), [`modchip`](modchip))**:
   - Rebuilt all Linux `x86_64` release assets (`llama-server`, `llama-cli`, `llama-perplexity`) inside `ubuntu:20.04` (`GLIBC <= 2.30`, static `libstdc++`/`libgcc`, zero `libssl`/`OPENSSL_3`), compatible out of the box with Ubuntu 20.04/22.04/24.04, Debian 11/12, and RHEL/Rocky/Alma 8/9.
   - Removed `-mavx512bf16` (`0` `vdpbf16ps` instructions) from `-avx512` so Intel Ice Lake / Tiger Lake / Rocket Lake (`AVX512_VBMI` without `AVX512_BF16`) and AMD Zen 4/5 execute without `SIGILL`, verified `0` `%zmm` instructions in `-avx2`, and added post-download `SHA-256` + `--version` smoke-test verification with automatic source fallback.
3. **Supply-Chain Pinning, Per-User `0700` Runtime Config, `modchip claude` Hardening, & `64 GB` / `16 GB` OS Headroom Guards**:
   - Pinned exact 40-char Hugging Face commit hashes (`MODEL_REV`), byte sizes (`MODEL_SHARD_SIZES`), and `SHA-256` digests (`MODEL_SHARD_SHA256S`) across all 8 presets in [`install.sh`](install.sh), and aligned Nemotron HF model cards to `NVIDIA Open Model License (OpenMDW-1.1)`.
   - Isolated `DSV4_MOE_CFG_PATH` inside a `0700` per-user runtime directory and reset routing to unpruned `Top-6` (`[6,6,0,3,43,1,0,0]`) on every server start; removed default `--dangerously-skip-permissions` and personal config paths from `./modchip claude`.
   - Added `-ub 512` and disk slot-cache defaults on `<= 68 GB` hosts (`deepseek4`) and `<= 18 GB` hosts (`nemotron`), updated [`scripts/check_cpu_readiness.py`](scripts/check_cpu_readiness.py) to `59.13 GiB` anonymous-heap `VmRSS`, and added AMD Zen 1/2 microcoded-`PDEP` detection (`nemotron-fractal` default).
4. **Reproducible Standard `WikiText-2` (`wiki.test.raw`) Perplexity & Committed Benchmark Artifacts ([`benchmarks/QUALITY_GATE_VQ3_64.md`](benchmarks/QUALITY_GATE_VQ3_64.md), [`benchmarks/eval_perplexity_and_kld.py`](benchmarks/eval_perplexity_and_kld.py), [`benchmarks/eval_hard60_and_refusal.py`](benchmarks/eval_hard60_and_refusal.py), [`benchmarks/results/`](benchmarks/results/))**:
   - Fixed the fallback `WikiText-2` URL in `eval_perplexity_and_kld.py` to genuine raw `wiki.test.raw` (with `<unk>` pre-tokenized rejection guard), ran reproducible `llama-perplexity` evaluations across both 30B and 284B families, and committed single-pass builders, `eval_hard60_and_refusal.py`, and raw JSON results.

---

## `v2.5.0` — `LUT-VQ3-64` (`GGML_TYPE_VQ3_0 = 43`, `3.00 bpw` AVX-512 VBMI 3D Vector Quantizer), Native Windows 11 `1M`-Context Engine Port, Apple Silicon Metal `Q2_0` Fast-Decode Kernel, & Build Hardening

**Release Date:** November 2026  
**Highlights:**
1. **`LUT-VQ3-64` (`GGML_TYPE_VQ3_0 = 43`, `24 Bytes / 64 Weights = 3.00 bpw`) 3D Vector Quantizer in 6 AVX-512 ZMM Registers (`vq3/`, `patches/lut-vq3-64-avx512-vbmi.patch`, `patches/vq3_codebook.h`)**:
   - **Block Layout (`block_vq3_0`)**: Packs `64` weights into `24 bytes` (`3.00 bpw`): `2B` `FP16` super-block scale `d` plus `22B` (`qs[22]`), where the low 7 bits (`qs[k] & 0x7F`) store `20 × 7-bit` 3D spherical Lloyd-Max indices (`k = 0..19`, stride-22 weight triples) and `2 × 6-bit` 2D tail indices (`k = 20..21`, placed in the lower/upper 64-centroid half of the 128-entry codebook to encode bits `22..23` of `s24`), while bit 7 (`qs[k] >> 7` across `k = 0..21`) packs bits `0..21` of `s24` (`8 × 3-bit` unsigned sub-block scales, `mult = 2 + u_b ∈ {2..9}`).
   - **Signal Fidelity on Uncompressed `BF16` MoE Weights (`blk.1.ffn_up_exps.weight`)**:
     - `Q4_0` (`4.50 bpw`): `21.09 dB` SQNR (`99.61%` Cosine Similarity, `8.82%` RelL2).
     - `Fractal-64` (`GGML_TYPE_Q2_0 = 42`, `3.75 bpw`, `30 B / 64 W` with `{-14,-8,-4,-1,+1,+4,+8,+14}` dyadic LUT + `8 × 4-bit` sub-scales): `17.75 dB` SQNR (`99.15%` Cosine Similarity, `12.96%` RelL2), `+1.45 dB` above `ggml` `Q3_K` (`16.30 dB`, `98.84%`).
     - `LUT-VQ3-64` (`GGML_TYPE_VQ3_0 = 43`, `3.00 bpw`, `24 B / 64 W`): `13.57 dB` SQNR (`97.78%` Cosine Similarity, `20.97%` RelL2), `+3.42 dB` above `ggml` `Q2_K` (`10.15 dB`, `95.37%`) by placing 128 antipodally symmetric 3D centroids on the populated spherical/cross-polytope shell rather than empty hypercube corners.
   - **Register-Resident AVX-512 VBMI `VPERMI2B` Decode**: The 128-entry 3D int8 codebook (`384 bytes`) stays in 6 ZMM registers during matrix-vector and matrix-matrix kernels (`_1x8`, `_1x4`, `_1x3`, `_1x2`, `1x1`), resolving 64 byte lookups per `_mm512_permutex2var_epi8` instruction without L1/L2 cache reads, with portable AVX2 and scalar fallbacks.
2. **Shipped Domain-Aware Hybrid Checkpoints & Full-VQ3 Ablations ([`benchmarks/QUALITY_GATE_VQ3_64.md`](benchmarks/QUALITY_GATE_VQ3_64.md))**:
   - **`NVIDIA-Nemotron-3.5-30B-A3B-VQ3-64` (`13.30 GiB` shipped Hybrid / `13.08 GiB` `--all-up-exps` ablation)**: Shipped checkpoint preserves boundary MoE layers (`blk.1, 3, 49, 51`) and all 23 `ffn_down_exps` tensors in `Fractal-64` (`3.75 bpw`) while encoding the 19 interior `blk.6..47.ffn_up_exps` tensors from `BF16` into `VQ3_0` (`3.00 bpw`). On the full 23-layer `up_exps` ablation (`13.08 GiB` disk / `16.04 GiB` `VmRSS`), [`benchmarks/eval_quality_and_tools.py`](benchmarks/eval_quality_and_tools.py) scores **`100.0 / 100.0`** (`30/30` Tool-Calling, `30/30` Code Gen, `20/20` Needle & Math, `20/20` Telemetry) at **`24.18 tok/s` E2E (`+23.7%` vs `Q4_0`)** and **`70.19%` `Stockfish-PVS` acceptance**, saving `-5.67 GiB` RAM vs `Q4_0`.
   - **`DeepSeek-V4-Flash-0731-VQ3 284B` (`56.40 GiB` shipped 3-shard Hybrid / `56.07 GiB` `--aggressive` ablation)**: Shipped checkpoint keeps 100% of MLA attention projections (`attn_q_b`, `attn_output_a`, `attn_output_b`, `attn_kv`, `compressor_*`) in `Fractal-64` (`3.75 bpw`), boundary shared experts (`blk.0..4, 39..42`) and all `ffn_down_shexp` in `Q5_K`/`Q6_K`, and encodes the 68 interior `blk.5..38` `ffn_gate_shexp` & `ffn_up_shexp` projections in `VQ3_0` (`3.00 bpw`). The 255-tensor `--aggressive` ablation (`56.07 GiB` disk / `58.31 GiB` `VmRSS`) accelerates raw `N=1` `tg64` decode by **`+16.9%` (`9.05 tok/s` vs `7.74 tok/s`)** and `pp128` prefill by **`+8.8%` (`41.11 tok/s`)**, with `10.4 ms` `/dev/shm` Claude Code 40-tool Slot-0 restore (`0.16s` TTFT).
3. **Native Windows 11 Patched Engine Port, `1M`-Context Verification, & x64 AVX-512 ABI Fix ([`docs/WINDOWS_PORT.md`](docs/WINDOWS_PORT.md), [`windows/build_patched_engine.ps1`](windows/build_patched_engine.ps1), [`windows/modchip_dsv4.ps1`](windows/modchip_dsv4.ps1), [`windows/AVVIA_DSV4.bat`](windows/AVVIA_DSV4.bat))**:
   - Contributed by `@MR1KRAKEN` ([PR #27](https://github.com/synchopate/llama-modchip/pull/27), [Issue #28](https://github.com/synchopate/llama-modchip/issues/28)): automated MSYS2 MinGW-w64 UCRT64 + Ninja build pipeline (`build_patched_engine.ps1 -Target dsv4|nemotron`) and dedicated launcher (`modchip_dsv4.ps1` / `AVVIA_DSV4.bat`), verified up to **`1,048,576` (`1M`) tokens** on an 8C/16T AMD Ryzen 7 9800X3D (`64 GB` DDR5, `21.3–22.6 tok/s` `pp512`, `6.35–8.04 tok/s` `tg128`).
   - Fixed Windows x64 MinGW-w64 AVX-512 crash ([Issue #31](https://github.com/synchopate/llama-modchip/issues/31), `commit 54c89bf`): eliminated GCC UCRT64 `XMM6..XMM15` callee-saved register clobbers at `16 MB` stack boundaries (`-Wl,--stack,16777216` + non-inlined SIMD kernel helpers) and replaced aligned `vmovdqa64` `.rdata` table loads with unaligned `vmovdqu64` (`_mm512_loadu_si512`) for PE/COFF 16-byte section alignment compatibility.
4. **Apple Silicon `Q2_0` Metal Fast-Decode Kernel & M5 Max `DeepSeek-V4 284B` Support ([`apple-silicon/`](apple-silicon/README.md))**:
   - Merged [PR #24](https://github.com/synchopate/llama-modchip/pull/24) by `@austindixson`: register-tiled Metal `Q2_0` (`Fractal-64`) matrix-vector decode kernel boosting Apple M1 Max decode by **`+86%` (`57.65 tok/s`)** and reaching **`78.60 tok/s`** on Apple M3 Max.
   - Added Apple M5 Max (`64 GB` Unified Memory) `DeepSeek-V4-Flash 284B` build and launch scripts ([`apple-silicon/build-dsv4-engine.sh`](apple-silicon/build-dsv4-engine.sh), [`apple-silicon/run-dsv4.sh`](apple-silicon/run-dsv4.sh), [`apple-silicon/results/dsv4-m5max.md`](apple-silicon/results/dsv4-m5max.md)) by `@notactuallytreyanastasio` (`169.4 tok/s` `pp512`, `27.0 tok/s` `tg128`, `20.7–23.6 tok/s` served with `0` swapouts) and M5 Max CPU memory bandwidth measurements by `@kulesh` ([Issue #21](https://github.com/synchopate/llama-modchip/issues/21)).
   - Added community CPU leaderboard entries for AMD Ryzen 7 5700X (`@germanpsycho`, [Issue #23](https://github.com/synchopate/llama-modchip/issues/23)) and AMD Ryzen 5 2600X (`@lawsochi`, [Issue #26](https://github.com/synchopate/llama-modchip/issues/26)).
5. **Build Pipeline, Self-Contained Encoder, & Repository Hardening**:
   - Made `vq3/vq3_enc_lib.c` fully self-contained (zero external `-lggml-base` dependency), added `--vq3-nemotron` and `--vq3-dsv4` to `./modchip quantize`, made [`scripts/build_zen5_llama.sh`](scripts/build_zen5_llama.sh) and [`windows/build_patched_engine.ps1`](windows/build_patched_engine.ps1) idempotent across repeated runs, and hardened `gateway/sse_gateway.py`, `kv_cache/harp_cache.py`, `scripts/llama_modchip.py`, `modchip`, and `install.sh`.

---

## `v2.4.0` — `DeepSeek-V4-Flash 284B` 4-Level Cache-Tiled Prefill (`44.36 tok/s`, `+77.1%`) & Mathematical Co-Design (`9.06–10.74 tok/s` Pure CPU Decode, $L_2$-Quadrature MoE Tail Pruning, `wo_b * wo_a` SVD Spectrum), Native Windows 10/11 Hybrid GPU+CPU Pack (`windows/`), & `80.8 tok/s` AMD Vulkan `MXFP4`

**Release Date:** November 2026  
**Highlights:**
1. **`DeepSeek-V4-Flash 284B` (`13.17B` Active) 4-Level Register (`ZMM` AVX-512BW) + L1D + L2 + L3 Kernel & Graph Co-Design (`+77.1%` Prefill & `+53.3%–81.7%` Pure Decode — `patches/deepseek-v4-flash-fractal-256k.patch`)**:
   - **512-Bit AVX-512BW Register-Stationary Multi-Column Kernels (`_1x8`, `_1x4`, `_1x3`, `_1x2`, `1x1`), Zero-Remainder `{8, 4, 3, 2}` MoE Tiling, AVX-512 `quantize_row_q8_K`, & `MQA8` FlashAttention**: Unpacks each quantized weight superblock (`Q2_0`, `IQ1_S`, `IQ2_XXS` with BMI2+SWAR parity masks, `IQ1_M`, `Q5_K`, `Q6_K`) once in `ZMM` registers across up to 8 token columns (`64` weights/instruction), decomposes any $M \ge 2$ into $\{8, 4, 3, 2\}$ with zero `1x1` fallback, vectorizes `quantize_row_q8_K` in AVX-512, and halves `FLASH_ATTN_EXT` time (`415.1 ms -> 208.5 ms`) via Register-Stationary AVX-512 `MQA8`.
   - **Zero-Rebuild Dynamic `CSA/LID` Skip (`ggml_dsv4_skip_csa_comp`), 8-Slot `Q8_K`/`Q8_0` Activation Cache, `MUL_MAT_ID` Row-Group Reuse, & L1D/L2 Token-Affinity `HC_PRE`/`HC_POST`**: Eliminates full 4,551-node compute-graph rebuilds on non-compressor decode steps (`7` out of every `8` tokens) by tagging dummy `CSA/LID` compressor nodes with `flags |= 0x100` (`GGML_TENSOR_FLAG_DSV4_SKIP`), caches quantized `Q8_K`/`Q8_0` input activations across shared-input projections (`s_q8_cache_buf`), and pins each token `it` to thread `ith = it % nth` across `DSV4_HC_POST -> DSV4_HC_PRE -> RMS_NORM` to eliminate cross-CCD Infinity Fabric snoops.
   - **Verified Speedup on 16C/32T Zen 4/5 (`AMD Ryzen 9 9955HX`, `0 GPUs`)**: Accelerates warm multi-turn prompt prefill & agentic turns from `24.70–25.05 tok/s` to **`43.16–44.36 tok/s` (`+77.1%`)** and pure unpruned `Top-6` single-token decode (`N=1`, zero speculation) from `5.91 tok/s` (`169.3 ms/tok`) to **`9.06–9.95 tok/s` (`100.5–110.3 ms/tok`, `+53.3%–68.4%`)** (and **`10.12–10.74 tok/s`** with `Top-4 L2 + Gate-First SwiGLU`).
2. **Mathematical Structure of `DeepSeek-V4-Flash`: $L_2$-Quadrature Adaptive MoE Tail Pruning (`9.68–10.12 tok/s`) & Exact SVD of `wo_b * wo_a`**:
   - **Why MoE Tail Pruning Requires $L_2$-Quadrature Rescaling (Not Linear $L_1$ Rescaling)**: Layers `0..2` (`dsv4_hash_layer_count = 3`) use deterministic token-ID hash tables (`ffn_gate_tid2eid`) with flat weights (`~0.25` each) and are preserved at `6/6` experts. In the 40 learned-router layers (`il = 3..42`), the 6 expert output vectors $\mathbf{e}_1(\mathbf{x}), \dots, \mathbf{e}_6(\mathbf{x}) \in \mathbb{R}^{4096}$ are nearly orthogonal ($\langle \mathbf{e}_i, \mathbf{e}_j \rangle \approx 0$), so their norms add in quadrature ($\|\sum w_i \mathbf{e}_i\|_2^2 \approx \sum w_i^2 \|\mathbf{e}_i\|_2^2$). Rescaling kept experts via **$L_2$-quadrature** ($\alpha_{L_2} = \sqrt{\sum_{i=1}^6 w_i^2 / \sum_{i=1}^k w_i^2}$) instead of linear $L_1$ sum ($\alpha_{L_1} = \sum_{i=1}^6 w_i / \sum_{i=1}^k w_i$) preserves the balance against the unscaled dense shared expert (`ffn_out = moe_out + ffn_shexp`) and cuts KL-divergence by **`-58%`**.
   - **Cross-Platform Zero-Overhead Runtime Control (`DSV4_MOE_CFG_PATH` — hardened in `v2.5.1`/`v2.5.3` from legacy `/tmp/dsv4_moe_cfg.bin` & `%TEMP%\dsv4_moe_cfg.bin` to `0700` per-user runtime dirs)**: Switchable on the fly in `0.3 ns` (zero syscalls per token via `mmap` on Linux/macOS and `CreateFileMappingA` / `MapViewOfFile` on Windows `_WIN32`).
   - **Exact SVD Spectral Analysis of `wo_b * wo_a` (`31%` of Total DRAM Traffic = `991.6 MB/token`)**: Shows that the linear chain `attn_output_a` (`[4096, 8192]`) $\to$ `attn_output_b` (`[8192, 4096]`) retains **`99.64%` of Frobenius energy** and **`0.998204` (`99.82%`) output cosine similarity** at rank $r = 768 / 1024$ (`-25%` DRAM = `-248 MB/token`, `-6.9 ms/tok`), and **`99.30%` cosine similarity** at rank $r = 640 / 1024$ (`-37.5%` DRAM = `-372 MB/token`, `-10.3 ms/tok`).
3. **Native 1-Click Windows 10/11 Hybrid GPU+CPU MoE Support ([`windows/`](windows/README.md), [`modchip`](modchip))**:
   - Adds [`windows/AVVIA_MODCHIP.bat`](windows/AVVIA_MODCHIP.bat), [`windows/BENCHMARK_PC.bat`](windows/BENCHMARK_PC.bat), [`windows/modchip_win.ps1`](windows/modchip_win.ps1), and [`windows/README.md`](windows/README.md), plus automatic Windows (`MINGW*`/`MSYS*`/`CYGWIN*`) delegation in [`./modchip`](modchip).
   - Auto-detects physical CPU cores, live free System RAM, and live free GPU VRAM (`nvidia-smi`), downloads official `llama.cpp` Windows CUDA 12.4 + CUDA Runtime DLLs (or Vulkan fallback on AMD/Intel GPUs), dynamically computes `--n-cpu-moe` with a `550 MB` WDDM safety buffer, and auto-selects `--load-mode none` vs `--no-mmap`.
4. **AMD Vulkan Hybrid `MXFP4` Verification (`75.1 / 80.8 tok/s` at `256K` Context) & Security Hardening ([`FAQ.md`](FAQ.md), [`gateway/sse_gateway.py`](gateway/sse_gateway.py))**:
   - Community benchmark on **AMD Ryzen 9 7945HX3D + Radeon RX 9070 XT 16GB (`RADV/Vulkan`)** running `Nemotron-30B-A3B` at `256K` context: **`Fractal-MXFP4` (`15.2 GB`) hits `75.1 tok/s` (new code) / `80.8 tok/s` (in-context refactor)**, outperforming `Q4_0` (`69.7 / 76.2 tok/s` at `16.1 GB`) while saving `0.9 GB` of VRAM. Documented in [`FAQ.md` Q8](FAQ.md) why `Fractal-64` (`Q2_0`) is CPU/Metal-only until Vulkan/CUDA add a custom `q2_0` shader.
   - Merged PR [#4](https://github.com/synchopate/llama-modchip/pull/4) (`commit 83767ca`): hardened gateway tool schema whitelist, boundary checks, 2MB THP alignment, dynamic sysfs L3 CCD topology detection, and `/dev/shm` IPC validation.

| `DeepSeek-V4-Flash 284B` (`13.17B` Active) Mode (`il = 0..2` kept at `6/6`) | Pure Decode (`tok/s`) | Latency (`ms/tok`) | Speedup vs Initial (`5.91 tok/s`) | **Prob Cosine Similarity** | **Top-10 $D_{\text{KL}}$ (nats)** | **Local Top-10 $\Delta$PPL** | **Top-1 / Top-3 Match** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Pre-Optimization Baseline (`v2.3.0` initial `N=1`)** | `5.91 tok/s` | `169.30 ms` | `1.00x` | `1.00000` | `0.0000` | `0.00%` | `100% / 100%` |
| **1. `v2.4.0` Unpruned (`Top-6` All Layers, Default)** | **`9.06 tok/s`** | **`110.33 ms`** | **`+53.3%`** | **`1.00000`** | **`0.0000`** | **`0.00%` (Same-GGUF Ref)** | **`100% / 100%`** |
| **2. `v2.4.0` Adaptive Tail (`min_w=0.11`, $L_2$ Quadrature)** | **`9.52 tok/s`** | **`105.02 ms`** | **`+61.1%`** | **`0.99634`** | **`0.0047`** | **`+0.47%`** *(Negligible)* | **`95.8% / 100%`** |
| **3. `v2.4.0` Sweet-Spot (`Top-5` on `il >= 3`, $L_2$ Quadrature)** | **`9.68 tok/s`** | **`103.27 ms`** | **`+63.8%`** | **`0.99714`** | **`0.0042`** | **`+0.42%`** *(Negligible)* | **`95.8% / 100%`** |
| **4. `v2.4.0` Hybrid `6/4/6` (`il = 16..39` at 4, $L_2$ Quadrature)** | **`9.83 tok/s`** | **`101.74 ms`** | **`+66.3%`** | **`0.99660`** | **`0.0184`** | **`+1.86%`** *(Very Low)* | **`95.8% / 100%`** |
| **5. `v2.4.0` Hybrid `5/4/5` (`il = 12..40` at 4, $L_2$ Quadrature)** | **`9.95 tok/s`** | **`100.55 ms`** | **`+68.4%`** | **`0.99463`** | **`0.0215`** | **`+2.17%`** *(Low)* | **`95.8% / 100%`** |
| **6. `v2.4.0` Turbo `10+ tok/s` (`Top-4` on `il >= 3`, $L_2$ Quadrature)** | **`10.12 tok/s`** | **`98.84 ms`** | **`+71.2%`** | **`0.99587`** | **`0.0281`** | **`+2.85%`** *(Moderate)* | **`95.8% / 100%`** |
| **7. `v2.4.0` `Top-5 L2` + Gate-First SwiGLU (`80/128`, `cfg[6..7]=80`)** | **`10.15 tok/s`** | **`98.49 ms`** | **`+71.7%`** | **`0.99385`** | **`0.0531`** | **`+5.45%`** *(100% Tool-Call)* | **`100% / 100%`** |
| **8. `v2.4.0` `Top-4 L2` + Gate-First SwiGLU (`96/128`, `cfg[6..7]=96`)** | **`10.60 tok/s`** | **`94.37 ms`** | **`+79.4%`** | **`0.99126`** | **`0.0694`** | **`+7.19%`** *(100% Tool-Call)* | **`100% / 100%`** |
| **9. `v2.4.0` `Top-4 L2` + Gate-First SwiGLU (`64/128`, `cfg[6..7]=64`)** | **`10.74 tok/s`** | **`93.15 ms`** | **`+81.7%`** | **`0.98059`** | **`0.1159`** | **`+12.29%`** *(100% Tool-Call)* | **`100% / 100%`** |
| *Comparison: `Top-4` with Naive Linear $L_1$ Rescaling ($\alpha_{L_1}$)* | `10.10 tok/s` | `98.97 ms` | `+70.9%` | `0.98698` | `0.0671` | `+6.94%` *(Distorted)* | `95.8% / 95.8%` |

---

## `v2.3.0` — `DeepSeek-V4-Flash 284B` in `< 60 GiB` RAM at `256K` Context (`56.57 GiB` Sensitivity-Weighted MoE + `Fractal-64`), Single-Cycle AVX2 `Q2_0` Kernels (`+55%`), & Community Leaderboard (`111.62 tok/s` Threadripper, `44.97 tok/s` AWS Graviton3 ARM64, `66.5 tok/s` AMD Vulkan)

**Release Date:** November 2026  
**Highlights:**
1. **`DeepSeek-V4-Flash 284B` (`13.17B` Active) Inside `< 60 GiB` RAM at `256K` Context on a 64 GB CPU Host**:
   - **Sensitivity-Weighted MoE Compression + `Fractal-64` (`GGML_TYPE_Q2_0 = 42`, `3.75 bpw`) MLA Transcoding**: Shrinks `DeepSeek-V4-Flash-0731` (`43` layers: `3` hash-routed + `40` learned-router, `256` routed + `1` shared expert/layer, MLA + Indexer Compressors) from `76.87 GiB` (4-shard `UD-IQ1_S`, which OOMs on `64 GB` RAM) down to **`56.57 GiB` (`-20.30 GiB`, 3 transcoded GGUF shards)** on disk and **`58.9 GiB` total `VmRSS`** at full **`-c 262144` (`256K`) context**.
   - Preserves critical activation channels across Gate and Up expert projections while transcoding dense `Q8_0` MLA & Indexer projections (`attn_q_b`, `attn_output_a`, `attn_output_b`, `attn_compressor_gate`, `attn_compressor_kv`, `attn_kv`, `indexer_compressor_gate`, `indexer_compressor_kv`) to Block-64 `Fractal-64` (`Q2_0`, `3.75 bpw`).
2. **Single-Cycle AVX2 Variable-Shift `dot_q2_0_q8_0` (`+55%` Speedup) & 3D L1D Tiling (`wo_a`)**:
   - Vectorizes 64-bit upper bit-plane unpacking (`qh[8]`) and 8×4-bit shifted sub-scales (`scales[4]`) in `ggml_vec_dot_q2_0_q8_0_generic` (`ggml/src/ggml-cpu/quants.c`) using single-cycle AVX2 variable bit-shifts (`_mm256_sllv_epi32` / `_mm256_srlv_epi32`) fused into `_mm256_madd_epi16(p01, vmult01)` (`vpmaddwd`), cutting 10M-block `Q2_0 × Q8_0` runtime from `86.5 ms` to **`55.8 ms` (`+55%` faster)**.
   - Adds **3D L1D Cache Tiling (`TILE_I0 = 64`)** in `ggml_compute_forward_mul_mat` (`ggml/src/ggml-cpu/ggml-cpu.c`) for 3D multi-head tensors (`ne02 > 1`, `wo_a`), keeping `[ne00, 64]` slices inside the `48 KB` Zen 5 L1D cache across all 32 threads.
3. **MLA-Aware `HARPCache`, 8-Step Sparse Indexer Lookahead Prefetching, & $O(1)$ `llama_kv_cache_dsv4` Speculative Rollback Fix (`patches/deepseek-v4-flash-fractal-256k.patch`)**:
   - Auto-detects DeepSeek MLA compressed KV tensors (`ne11 == 576`, `ne21 == 512`, `LLAMA_KV_L3_WINDOW=1024`) for `_MM_HINT_NTA` L3 isolation and prefetches (`_mm_prefetch(..., _MM_HINT_T0)`) sparse `csa_top_k_mask` rows `8` steps ahead (`ic_pf = i + 8`).
   - Fixes `state_snapshot` plane indexing (`std::min(n_rs_seq, rollback + (d - n_seq_tokens)) * state_rows`) and `kv_csa/hca/lid->seq_rm` in `src/llama-kv-cache-dsv4.cpp`, achieving **`94.5%` draft acceptance** (`9.67 tok/s` avg / `11.50–14.69 tok/s` peak) and clean EOS termination on both `./modchip chat` and `./modchip claude` (`Claude Code`).
4. **Unified `./modchip chat` + `Claude Code` Compact Tool Snapshot (`32.6 ms` Slot 0 Restore)**:
   - Updates [`modchip`](modchip), [`scripts/chat.py`](scripts/chat.py), and [`gateway/sse_gateway.py`](gateway/sse_gateway.py) with automatic active-model detection (`/v1/models`), `MODCHIP_COMPACT_TOOLS=1` (`2,940` prefix tokens, `32.6 ms` `/dev/shm` restore), and automatic Slot 0 restoration (`_last_endpoint_was_chat`) when switching between `./modchip chat` and `Claude Code`.
5. **New Community CPU & Hybrid Benchmarks ([`README.md`](README.md), [`FAQ.md`](FAQ.md))**:
   - **AMD Threadripper PRO 7985WX (`64C/128T Zen 4`, `256 MB` L3, 8-Ch DDR5-6000)** by `@aifartist` ([Issue #1](https://github.com/synchopate/llama-modchip/issues/1#issuecomment-6595559921)): Full thread-scaling sweep (`16/24/32/48/64` threads) + **`111.62 tok/s` warm decode** (`80.14 tok/s` cold, `386.00 tok/s` prefill at `-t 32` 4C/CCD).
   - **AWS Graviton3 `m7g.2xlarge` (`8 vCPU ARM64 Neoverse-V1`, `32 MB` L3, `31 GB` DDR5)** by `@gerchik` ([Issue #2](https://github.com/synchopate/llama-modchip/issues/2)): **`44.97 tok/s` refactoring** / **`41.05 tok/s` C++20** (`101.67 tok/s` prefill).
   - **AMD Ryzen 9 7945HX3D + Radeon RX 9070 XT 16GB (`Vulkan/RADV` Hybrid)** ([`FAQ.md` Q8](FAQ.md)): **`66.50 tok/s` decode** / **`563.00 tok/s` prefill** at `256K` context via tensor-role offloading (`-ngl 99 --n-cpu-moe 30 --no-mmap`).

| Thread Scaling & Warm Promotion on `Threadripper PRO 7985WX` (`@aifartist`, [Issue #1](https://github.com/synchopate/llama-modchip/issues/1#issuecomment-6595559921)) | `-t 16` (`2C/CCD`) | `-t 24` (`3C/CCD`) | **`-t 32` (`4C/CCD` Sweet Spot)** | `-t 48` (`6C/CCD`) | `-t 64` (`8C/CCD`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Prefill (`tok/s`)** | `238.12` | `314.85` | **`386.00 tok/s`** | `361.40` | `312.18` |
| **Stage 1: Cold C++20 Generation (`tok/s`)** | `58.40` | `68.92` | **`73.84 tok/s`** | `64.15` | `51.80` |
| **Stage 2: Cold In-Context Refactoring (`tok/s`)** | `62.10` | `74.50` | **`80.14 tok/s`** | `69.30` | `55.42` |
| **Stage 2: Warm Session Trie + `b5` Promotion (Run 4+)** | — | — | **`111.62 tok/s`** *(+39.3%)* | — | — |

---

## `v2.2.0` — Block-64 2-Level Hierarchical Non-Linear MoE Quantization (`14.36 GiB` `Fractal-64` & `15.95 GiB` `Fractal-MXFP4`), `100/100` Quality Gate, & 8-CCD Threadripper PRO 7985WX (`80.14 tok/s`)

**Release Date:** November 2026  
**Highlights:**
1. **Block-64 2-Level Hierarchical Non-Linear MoE Quantization (`Fractal-64`, `GGML_TYPE_Q2_0 = 42`, `30 bytes` / 64 weights = `3.75 bpw`)**: Solves the `1856 × 2688` non-divisibility constraint that causes 256-block K-quants (`Q3_K`, `IQ3_S`) in `llama.cpp` to fall back to `Q4_0` on `Nemotron-3.5-30B-A3B`. Starting directly from the unquantized `58.84 GiB` `BF16` master weights, `Fractal-64` shrinks the model to **`14.36 GiB`** on disk and **`15.40 GiB` idle `VmRSS` (`-6.01 GiB` RAM saved vs `Baseline-Q4_0`)**, achieves **`17.75–17.78 dB` SQNR** on real `BF16` expert weights (`+1.45–1.53 dB` above `Q3_K`), fuses 8-weight sub-block rescaling (`mult ∈ {4..19}`) directly into AVX2 `vpmaddwd` (`_mm256_madd_epi16`) at zero extra SIMD instruction cost, and scores **`100.0 / 100.0`** on [`benchmarks/eval_quality_and_tools.py`](benchmarks/eval_quality_and_tools.py) while running **`+28.0%` faster** (`25.02 tok/s` vs `19.54 tok/s`).
2. **Asymmetric `Fractal-MXFP4` (`15.95 GiB` / `4.25 bpw` from `Q4_0`)**: For users re-quantizing an existing `Q4_0` GGUF, shrinks the model to **`15.95 GiB`** (`17.46 GiB` idle `VmRSS`), adds `_MM_HINT_NTA` cache-bypass streaming to `ggml_vec_dot_mxfp4_q8_0`, runs **`+33.5%` faster** (`26.08 tok/s`), and scores **`100.0 / 100.0`** on the Quality & Tool-Calling Gate.
3. **100-Point Reproducible Quality, Tool-Calling, Coding & Long-Context Needle Gate ([`benchmarks/eval_quality_and_tools.py`](benchmarks/eval_quality_and_tools.py))**: Ships an executable grader + raw JSON outputs ([`benchmarks/results/`](benchmarks/results/)) testing 5 multi-tool JSON schema calls (`30` pts), 3 sandbox-executed Python algorithms (`30` pts), an `8,512`-token Needle-in-a-Haystack passkey + symbolic math check (`20` pts), and live speed/RAM telemetry (`20` pts).
4. **8-CCD AMD Threadripper PRO 7985WX Verification (`80.14 tok/s` decode / `386.00 tok/s` prefill)**: Community benchmark by `@aifartist` ([Issue #1](https://github.com/synchopate/llama-modchip/issues/1#issuecomment-6590413944)) + deterministic per-CCD `taskset -c` core mask generation in [`scripts/llama_modchip.py`](scripts/llama_modchip.py).
5. **External Code Review Hardening (`commit 8191367` + `v2.2.0`)**: Minimal clean `llama.cpp` patch (`patches/zen5-nemotron-256k-optimizations.patch`) verified with `git apply --check` against `d2f83055`, exact full-context attention (`LLAMA_ATTN_WINDOW=0`) by default across all code paths, safe `O_NOFOLLOW` + owner/mode validation on `/dev/shm/llama_modchip.bin`, and gateway shell-quoting hardening.

| Metric / Suite ([`benchmarks/eval_quality_and_tools.py`](benchmarks/eval_quality_and_tools.py)) | `Baseline-Q4_0` (`17.60 GiB`) | `Fractal-MXFP4` (`15.95 GiB`) | **`Fractal-64-BF16` (`14.36 GiB`)** | `Fractal-64-BF16` Delta |
| :--- | :---: | :---: | :---: | :---: |
| **1. Agentic Tool-Calling (`30` pts)** | `30.0 / 30.0` | `30.0 / 30.0` | **`30.0 / 30.0`** | `100.0%` parity |
| **2. Executable Code Gen (`30` pts)** | `30.0 / 30.0` | `30.0 / 30.0` | **`30.0 / 30.0`** | `100.0%` parity |
| **3. Long-Context Needle (`8.5K`) & Math (`20` pts)** | `20.0 / 20.0` | `20.0 / 20.0` | **`20.0 / 20.0`** | `100.0%` parity |
| **Quality Subtotal (`80` pts) / Total (`100` pts)** | `80.0` / `100.0` | `80.0` / `100.0` | **`80.0` / `100.0`** | **`100.0%` parity** |
| **Single-Turn Decode Throughput (`tok/s`)** | `19.54 tok/s` | **`26.08 tok/s`** | **`25.02 tok/s`** | **`+28.0%` (`+33.5%` MXFP4)** |
| **Idle / Peak Resident RAM (`VmRSS`, 256K Context)** | `21.41` / `21.71 GiB` | `17.46` / `18.86 GiB` | **`15.40` / `17.27 GiB`** | **`-6.01 GiB` idle / `-4.44 GiB` peak** |

---

## `v2.1.0` — `Stockfish-PVS v2 (Sweet Spot, M=7)`, 4 Unlocked `RouteCrack` Techniques (`60.40 tok/s` Peak), & Multi-Platform Expansion (`Apple Silicon M4 Pro` + `Fedora Ryzen 8745HS`)

**Release Date:** November 2026  
**Highlights:** Combines **Principal Variation Search (PVS) + Multi-Order Zobrist Transposition Tables (`StockfishDrafter`, `192 KB` L2-resident)** with the **`RouteCrack` statistical speculative engine**, unlocking **4 previously dormant `RouteCrack` techniques** (including **Singular Horizon Extension `M=7`**), pushing live 25K-context code refactoring on **AMD Ryzen 9 9955HX (`0 GPUs`)** to **`48.39 tok/s` average / `60.40 tok/s` peak (`mean len = 6.90` tokens/step, `96.39%` acceptance)** and **`85.00%` draft acceptance on technical prose**, while adding community-verified support for **Apple Silicon (`M4 Pro 24 GB`)** and **Fedora 44 (`AMD Ryzen 7 8745HS GEEKOM A8`)**.

---

### 1. `Stockfish-PVS v2 (Sweet Spot, M=7)` Speculative Acceleration ([`rc_stockfish.h`](speculative/cpp/rc_stockfish.h), [`ngram-map.cpp`](speculative/cpp/ngram-map.cpp))

On a CPU-hosted Sparse MoE + Mamba-2 hybrid (`Nemotron-3.5-30B-A3B`), every drafted token activates additional routed experts from DDR5 RAM (`~0.30x` single-token cost per drafted token) and any rejected token triggers an `18.4 MB` Mamba-2 recurrent state rollback (`slot.spec_ckpt`). Consequently, net wall-clock speedup follows the **CPU-MoE Golden Equation**:
$$\text{WallGain} = A - 0.30 \times D = 0.70 \times A - 0.30 \times W_{\text{wasted}}$$

During the `RouteCrack` research campaign (**96+ techniques** documented in **[`speculative/ROUTECRACK_TECHNIQUES.md`](speculative/ROUTECRACK_TECHNIQUES.md)**), several high-recall predictors could not be enabled in production because static predictors trained on the same corpus make correlated errors when confidence drops below `84%`.

**`StockfishDrafter` (`speculative/cpp/rc_stockfish.h`) + `ngram-map.cpp`** address this by maintaining a **`192 KB` L2-resident (`3 × 64 KB` Zobrist Transposition Tables `tt5`, `tt4`, `tt3`, `< 19%` of Core 0's 1 MB L2 cache on Zen 5), zero-allocation search state** updated continuously on the live session stream:
- **Multi-Order Lockless Zobrist Transposition & Refutation Tables (`tt5`, `tt4`, `tt3` = `192 KB`)** with 32-bit verification keys (`key32`), verified `best_move`, explicit `refuted_move` tracking, and **Stockfish History Gravity (`[-512, +512]`)**.
- **1-Ply Quiescence Lookahead & Multi-Branch Conflict Disambiguation (in `ngram-map.cpp`)**: Queries `StockfishDrafter::query()` at each rollout step $d=0..6$ (`M=7`) to resolve 1-ply horizon choices and disambiguate conflicting in-context suffix matches.

#### The 4 `RouteCrack` Techniques Unlocked by `Stockfish-PVS v2`:
1. **Technique #1 — Online Session Trie Rescue (`rc_trie_v2.h` + `Stockfish-PVS` Gate)**:
   - Rescues novel in-session identifiers, variable names, and file paths when the static 8-level FNV-64 Hash Cascade misses (`best_conf < min_c`), provided `OnlineTrieV2` has session support (`ot_cnt >= 2`, `ot_conf >= 0.78`) **and** is confirmed by the orthogonal `Stockfish` Zobrist TT (`sf_has_cand`, or `ot_cnt >= 4 && ot_conf >= 0.90`).
   - **Marginal Precision**: **`92.19%` (`+59` accepted tokens, only `5` wasted)**.
2. **Technique #2 — Top-4 Cascade Disambiguation via Orthogonal Zobrist TT**:
   - Inspects `tok[1..3]` in `hc_top4_k*.bin` whenever `tok[0]` falls in the uncertain band (`0.55 <= c0 < min_c`). If an alternative `alt_t` has a strong live-session Zobrist TT match (`alt_sf >= 640`, exact `tt5/tt4` hit) that strictly beats `tok[0]` (`alt_sf > sf_t0 + 250`), `Stockfish-PVS` promotes `alt_t`.
3. **Techniques #5 & #89 — 11,382-Entry Multi-Token Macro Codebook (`macro_codebook.bin`)**:
   - Enables multi-token structural chains (`1..15` tokens long, `>= 90%` empirical precision) at $d=0$ and unlocks Singular Horizon Extension across the macro chain.
   - **Marginal Precision**: **`91.81% -> 96.44%` (`+92` accepted tokens, only `8` wasted)**.
4. **Techniques #17 & #73 — Singular Horizon Extension (`--spec-ngram-simple-size-m 7`) & Consensus Integrity Fix**:
   - Extends the draft horizon from $D=4$ (`M=5`) up to **$D=7$ (`M=7`)** exclusively on singular beams: verified 2-hit in-context trajectories (`true_consensus_hits == d`), Macro Codebook chains (`used_macro`), or Singular Cascade + Stockfish TT locks (`best_conf >= 0.95 && sf_best >= 600`).
   - **Consensus Integrity Fix**: Separates `true_consensus_hits` (strictly 2-hit in-context matches) from `consensus_hits` so single-hit context matches rescued by `RouteCrack` at $d=0..2$ cannot masquerade as 2-hit trajectories at $d \ge 3$.
   - **Marginal Precision at $D=5..7$**: **`98.18%` (`M=6`) to `98.74%` (`M=7`: `+78` accepted tokens, `1` wasted, `-7` rollbacks)**.

---

### 2. Verified Benchmarks: Held-Out Ablation (`77,456` Tokens) & Live Production Telemetry

#### A. Held-Out Corpus Ablation (`77,456` Nemotron-3.5 Tokens, `351` Contexts — [`speculative/cpp/test_synergy.cpp`](speculative/cpp/test_synergy.cpp))

| Speculative Configuration | Drafted ($D$) | Accepted ($A$) | Wasted ($W$) | Token Precision | 0-Rollback Steps | Mamba-2 Rollbacks | **CPU-MoE `WallGain`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. `RouteCrack` Baseline (`M=5`, Static Cascade)** | 6,332 | 5,440 | 892 | `85.91%` | `87.31%` | 482 | `+3,540.4` |
| **2. `+ Stockfish-PVS v1` (`M=5`, Zobrist TT + PVS)** | 6,329 | 5,459 | 870 | `86.25%` *(+0.34%)* | `87.84%` *(+0.53%)* | 461 *(-21)* | `+3,560.3` *(+19.9)* |
| **3. `+ Stockfish-PVS v2 Sweet Spot` (`M=7`, +Trie +Top4 +Macro +Singular)** | **6,555** | **5,663** | **892** | **`86.39%` *(+0.48%)* ** | **`88.35%` *(+1.04%)* ** | **450 *(-32)* ** | **`+3,696.5` *(+156.1)* ** |

- **`+223` additional accepted tokens (`5,440 -> 5,663`) with zero additional wasted tokens (`892 -> 892`, `100.0%` net marginal precision)** and **`-32` fewer Mamba-2 rollbacks (`482 -> 450`)**.

#### B. Live 5-Stage Production Benchmark (`AMD Ryzen 9 9955HX`, `0 GPUs`, `22.2K -> 27.7K` Context)

| Stage & Workload (`Nemotron-3.5-30B-A3B-Q4_0`) | Active Context | `M=5` Speed (`Avg / Peak`) | **`Stockfish-PVS v2 (M=7)` Speed (`Avg / Peak`)** | Draft Acceptance (`Acc / Drafted`) | Mean Spec Length (`tok/step`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Atto 1A: Warm TTFT + `<tool_call>` `Read` (`50` tok)** | `22,299` tok | `30.84 tok/s` (`2.60 s`) | **`34.52 tok/s` (`2.45 s` wall)** | **`83.33%`** (`35 / 42`) | **`4.18` tok/step** |
| **Atto 1B: Prefill `harp_cache.py` (`3,089` tok) + `500` tok Code** | `25,388` tok | `40.91 / 45.43 tok/s` (`12.22 s`) | **`48.39 tok/s` avg / `60.40 tok/s` peak (`10.33 s`)** | **`96.39%`** (`401 / 416`) | **`6.90` tok/step** *(up from 5.47)* |
| **Atto 2A: Thread-Safe Refactoring (`400` tok Mixed Code)** | `26,419` tok | `27.80 / 41.20 tok/s` | **`28.61 tok/s` avg / `48.47 tok/s` peak** | **`86.10%`** (`223 / 259`) | **`4.66` tok/step** |
| **Atto 2B: From-Scratch Concurrent Stress Test (`350` tok)** | `26,431` tok | `18.61 / 21.84 tok/s` | **`18.66 tok/s` avg / `21.89 tok/s` peak** | `56.38%` (`53 / 94`) | `2.33` tok/step |
| **Atto 3: Architectural & Security Audit in Italian (`350` tok)** | `26,959` tok | `18.58 / 20.50 tok/s` (`80.6%` acc) | **`18.76 tok/s` avg / `20.78 tok/s` peak** | **`85.00%`** (`34 / 40`) *(up from 67.4%)* | **`2.48` tok/step** |
| **Live Multi-Turn `Claude Code` Session (`4,096` tok Turn 3)** | `27,713` tok | `19.00 / 30.87 tok/s` (`59.1%` acc) | **`20.68 tok/s` avg / `39.28 tok/s` peak (`-17.5 s`)** | **`67.98%`** (`1,055 / 1,552`) | **`2.68` tok/step** |

---

### 3. Multi-Platform Support & SSE Gateway Enhancements (Co-Authored with `@jarorosFork` / Oleksandr Nazar)

Integrated community contributions from **Oleksandr Nazar (`@jarorosFork`)** (`commits 9509f4c, 93b6381, d740063 -> 6694b0b`):
- **[`apple-silicon/`](apple-silicon/README.md) — Apple Silicon (`M4 Pro 24 GB` Unified Memory) Metal Stack**:
  - Dedicated setup & benchmark scripts ([`apple-silicon/README.md`](apple-silicon/README.md), [`apple-silicon/run-server.sh`](apple-silicon/run-server.sh), [`apple-silicon/run-gateway.sh`](apple-silicon/run-gateway.sh), [`apple-silicon/bench.sh`](apple-silicon/bench.sh), [`apple-silicon/bench_spec.sh`](apple-silicon/bench_spec.sh), [`apple-silicon/bench_server.py`](apple-silicon/bench_server.py), [`apple-silicon/agent_loop_test.py`](apple-silicon/agent_loop_test.py)) running `Nemotron-3.5-30B-A3B` at **`47–49 tok/s` decode** and **`256–549 tok/s` prefill** up to **128K context** (`384 MB` KV cache, `0` swap).
- **[`fedora/`](fedora/README.md) — Fedora 44 / AMD Ryzen 7 8745HS (`GEEKOM A8`, 8C/16T Zen 4, 64 GB DDR5)**:
  - All-in-one setup, server, gateway, and browser web chat UI ([`fedora/nemotron.sh`](fedora/nemotron.sh)).
- **[`gateway/sse_gateway.py`](gateway/sse_gateway.py) — Tool-Call Resilience & Cross-Platform Portability**:
  - **`_write_as_bash()` Fallback**: Automatically converts raw multiline `Write` tool calls into safe `cat << 'EOF' > ...` `Bash` commands via `shlex.quote()` when unescaped quotes in `100+` line code payloads break LLM JSON string serialization.
  - **`_coerce_xml_param()` Schema-Aware Coercion**: Coerces XML `<function=Name><parameter=key>value</parameter></function>` parameters to native JSON integers, numbers, booleans, arrays, or objects using the client's tool JSON schema (`_extract_param_types()`).
  - **Portable `HARP_CACHE` & Environment Config**: Safely guards `/dev/shm` usage on macOS (`os.path.isdir("/dev/shm")`) and adds `GATEWAY_HOST`, `GATEWAY_CORS_ORIGIN`, and `GATEWAY_SYSTEM_PROMPT` environment variables.

---

### 4. Microarchitectural & Documentation Audit Fixes

- **Bit-Exact C++ & Patch Verification**: Verified `0` diff between `patches/zen5-nemotron-256k-optimizations.patch` / [`speculative/cpp/`](speculative/cpp/) and the live production engine on our Zen 5 testbed.
- **Transparent Layer & KV Accounting**: Clarified across [`README.md`](README.md), [`ARCHITECTURE.md`](ARCHITECTURE.md), and [`FAQ.md`](FAQ.md) the exact distinction between the `52` logical blocks (`23 Mamba-2 SSM + 23 Sparse MoE + 6 GQA`, `46` non-attention tensor blocks) and the exact 256K KV cache sizes (`384 MB` raw / `432 MB` symmetric `Q4_0` & dynamic EAKV `Q8_0/Q4_0` vs `624 MB` static `--cache-type-k q8_0 --cache-type-v q4_0`).
- **Automated Build & Service Integration**: Updated [`install.sh`](install.sh), [`scripts/build_zen5_llama.sh`](scripts/build_zen5_llama.sh), [`systemd/nemotron-256k.service`](systemd/nemotron-256k.service), [`scripts/llama_modchip.py`](scripts/llama_modchip.py), and [`scripts/check_cpu_readiness.py`](scripts/check_cpu_readiness.py) to deploy [`speculative/cpp/rc_stockfish.h`](speculative/cpp/rc_stockfish.h) and `--spec-ngram-simple-size-m 7` out of the box.

---

## `v2.0.0` — `llama-modchip` (`v0.9 Public Beta`): Runtime Controller & Profiler for CPU GGUF Inference

- Introduced **[`scripts/llama_modchip.py`](scripts/llama_modchip.py)**: Model-agnostic `.gguf` binary header inspector (`< 5 ms`), Linux CPU/L3/THP topology profiler, Architecture Safety Locks (`LLAMA_SWA_STRIDE=4` 3:1 Interleaved SWA for Pure GQA models), and live 48-byte `/dev/shm/llama_modchip.bin` runtime controller + Curses TUI.
- Verified across 4 GGUF architectures on Dual-CCD AMD Ryzen 9 9955HX (`Nemotron-3.5-30B-A3B` at 256K, `Qwen3-30B-A3B` at `+38.5%` decode via `LLAMA_MOE_TOP_K=4`, `Nemotron-H-8B`, and `Llama-40L`).
