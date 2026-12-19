# Technical Paper & Systems Architecture: Unified `MaxQ v4.2.0` Multi-Tier CPU/Hybrid Inference (`16 GB` · `24 GB` · `32 GB` · `64 GB`)

**Breaking the 64 GiB Frontier Capacity Wall (`--moe-cache-cpu-mib`), DDR5 Bandwidth Wall, Per-Layer Embedding Footprint Wall (`QK_K=256`), and Quadratic Attention Trap via Bounded 0-GPU CPU-RAM MoE Caching (`O_DIRECT` + `classlru`), Hybrid State-Space (`Mamba-2` & `Gated DeltaNet`), Native CPU `SealKV` on `QSA`, Day-Zero `Qwen4-35B-A3B` AVX-512 HC/Indexer & Auto `HC Q8_0` Repack, Drop-In `Signed-Q2_0`/`VQ3_64`/`MXFP4` PLE Engrams, Zero-Collision `v4.2.0` SIMD Kernels, Quantized Split-KV Decode, Native C++ Chained-Prefix HARP-Cache v2, Zero-Copy 3D MoE `--repack`, `RouteCrack 2.0` (`L1 Micro-Arbiter`) Speculative Decoding, and Hardened Multi-Node Clustering**

*Author: Synchopate | Date: October–December 2026*
*Navigation: [Back to Overview & Quickstart (`README.md`)](README.md) · [Release Notes (`RELEASE_NOTES.md`)](RELEASE_NOTES.md) · [Engineering FAQ (`FAQ.md`)](FAQ.md) · [Quality Gate (`benchmarks/QUALITY_GATE_VQ3_64.md`)](benchmarks/QUALITY_GATE_VQ3_64.md)*

---

> [!NOTE]
> **`v4.2.0` 0-GPU CPU-RAM MoE Cache (`--moe-cache-cpu-mib`), Baked `SF1Bit` EOS/EOM Pinning & Upstream `b13449` Rebase (`patches/llama-modchip-v4.2.0.patch`, [`JSON`](benchmarks/results/dsv41_763b_cpu_moe_cache_v42.json)):** Adds a bounded 2 MiB-aligned anonymous RAM slot bank (`MADV_HUGEPAGE`) for disk-backed MoE experts read via `O_DIRECT` (eliminating OS page-cache double buffering), defaulting to `classlru` eviction (`LLAMA_MOE_CACHE_POLICY=classlru|tinylfu|lru`), prefill bypass (`LLAMA_MOE_CACHE_PREFILL_BYPASS > 8`) with per-layer `MADV_DONTNEED` release of faulted mmap expert pages, and selective dense `CPU_REPACK` (`no_moe_repack = true`). On `DeepSeek-V4.1-Flash-1214` (`763.2B`, `213.45 GiB` on disk, `16C Zen 5`, `0 GPU`, `0 B` swap), zero-RAM `RouteCrack 2.0 + SF1Bit` (`56,000 MiB` cache) reaches **`5.87 tok/s`** warm (`6.88` peak, `95.51%` 5-turn hit rate, `69.04 GiB` 3-turn NVMe read = `-27.1%` I/O vs. neural drafting) at **`61.57 GiB`** peak `VmHWM` (`60.32 GiB` 3-turn), while `DSpark + target SF1Bit` (`46,000 MiB` cache) reaches **`6.44 tok/s`** warm and **`8.16 tok/s`** 3s peak at **`59.08 GiB`** peak `VmHWM` with `3/3` bit-exact `SHA-256` parity. Also natively bakes `SF1Bit` EOS/EOM Stage-2 pinning (`sf1bit_pin_spec_t`, `token_eom`, `op_params[4..13]`), raises auto-OCB activation to `96 MiB`, and keeps masked-diffusion `DFlash`/`DSpark` draft heads exact (`k_top = 0`).
>
> **`v4.1.0` L3-Resident `SF1Bit-OCB` (`M=1024`), Page-Cache Release, Fused `KDA`, Opt-In `MODCHIP_SLIM_TRUNK=1|2` & EvoESAP Per-Layer `expert_count` (`patches/archive/llama-modchip-v4.1.0.patch`, [`JSON`](benchmarks/results/v410_l3_ocb_slim_trunk.json)):** Shrinks giant-vocab `SF1Bit` active footprint `4x` (`75.6 -> 18.9 MiB` L3-resident, `0.432 ms` Stage 1, bit-exact `AVX-512BW == AVX2 == Scalar` under `ASan+UBSan`), releases dead pre-copy mmap pages (`-68.9%` `MAJFLT`), fuses AVX-512 `S_v=128` KDA replay (`98/98` PASS), and adds optional per-layer `expert_count` arrays for EvoESAP non-uniform MoE in `glm5-next`. On `GLM-5.3-Flash 194.2B` (`0 B` swap): pure default engine hits **`9.01 tok/s`** `5p` (`+9.8%`) / **`9.88 tok/s`** `wTG`; opt-in `MODCHIP_SLIM_TRUNK=1` reaches **`12.09 tok/s`** coding-JSON (`9.96 wTG`, `208.06 s` wall / `-9.1%` with `1,727` vs `1,780` lossy tokens); opt-in `MODCHIP_SLIM_TRUNK=2` (`Q5_K`) reaches **`9.98 tok/s`** `wTG` and **`12.83 tok/s`** W2 JSON (`+10.5%`, `77.6%` MTP acc, `7/7 PASS`).
>
> **`v4.0.1` Physical DDR5 Weight-Elimination Engine (`--sparse-relu2`, Smart-L3 `B==1` NTA Default & Hardened `--sf1bit-lmhead`, `patches/archive/llama-modchip-v4.0.1.patch`, [`JSON`](benchmarks/results/v400_ddr5_weight_elimination.json)):** `llama-modchip v4.0.1` adds three production DDR5 bandwidth-elimination pillars plus `SF1Bit` OOM/contiguity hardening: (1) **Live 2-Stage 1-Bit `W_up` Screening + Fused `ReLU`/`ReLU^2`** (`src/modchip-sparse-up.h`, `--sparse-relu2 full`), eliminating **67.8%** of MoE and **61.2%** of shared-expert negative pre-ReLU rows via overflow-proof AVX-512BW / AVX2 sign scanning before reading quantized `W_up` (`B=1` 131K-vocab `PPL 3.6250`, `-0.382%` better than stock `3.6389`, `0` NaN); (2) **Zero-RAM-Bloat Exact-Zero `W_down^T` Column-Major Sparse AXPY** (`src/modchip-sparse-down.h`, `--sparse-relu2 down|full`), skipping **90.95%** MoE / **85.81%** shared-expert literal zeros in `Q4_32` (`0.5625 B/wt`) while calling `madvise(MADV_DONTNEED)` to free `6.00 GiB` of original mmap pages (`+0.58 GiB` net RSS overhead): lifting untouched 14 GB `Nemotron-24B REAP96` from `17.45` to **`25.47 tok/s`** (`+46.0%`, `-29.8%` real wall-clock) and `Slim-V4` to **`33.73 tok/s`** (`+93.3%`, `-45.2%` real wall-clock, `0 B` swap); and (3) **Smart-L3 Non-Temporal Streaming Default (`--nt-stream-max-b 1`)** in `ggml-cpu.c`, restricting `_MM_HINT_NTA` strictly to `B==1` decode/MTP drafts so Zen 5's `64 MiB` L3 retains `SF1Bit` (`64.56 MB` Qwen4 / `79.92 MB` GLM-5.3) & KV while preserving L2/L3 weight reuse across `B>=2` verify batches: achieving **`25.95 tok/s`** weighted / **`33.77 tok/s`** coding-JSON on `Qwen4-35B-A3B Q8-Smart` (`56/56 PASS`, `0.08%` A-B-A drift) and **`9.41 tok/s`** weighted / **`11.43 tok/s`** coding-JSON (`-10.0s` wall-clock vs `v3.5.0`) on `GLM-5.3-Flash 194B` (`35/35 PASS`, `0 B` swap).
>
> **`v3.5.0` Universal Stockfish 2-Stage 1-Bit Sign-Screen LM Head (`--sf1bit-lmhead`) & Adaptive `RouteCrack 2.0` + Stockfish-PVS Stem ([`JSON`](benchmarks/results/qwen4_glm53_sf1bit_v35.json)):** Starting with `llama-modchip v3.5.0`, giant-vocabulary (`V >= 65536`) CPU LM-head projections gain a 2-stage 1-bit XNOR+POPCNT screen (`AVX-512BW` / `AVX2` / scalar, `1600/1600` bit-exact parity) + exact top-256 original-quant re-score (`--sf1bit-lmhead off|mtp|both`) paired with `kRC2SF1BitLightMoEArbiter` and Stockfish-PVS killer-token promotion: `Qwen4-35B-A3B MaxQ-16GB` reaches **`44.02 tok/s`** (`+49.0%` vs `29.54`, `46.74 tok/s` 5-probe `--sealkv k4v2`; **`38.01 tok/s`** portable `AVX2` with `0 %zmm`), `Qwen4-Q8-Smart` reaches **`23.29 tok/s`** (`+22.3%` vs `19.04`), and `GLM-5.3-Flash` (`194.2B` GGUF, `0 B` swap) reaches **`8.07 tok/s`** (`+18.2%` vs `6.83`, `3/3` bit-identical across `off`/`mtp`/`both`). Use `--sf1bit-lmhead mtp` for strict lossless target logits (grammars, full-vocab logprobs, extreme tail sampling) or `--sf1bit-lmhead both` for peak throughput via top-256 exact shortlist logits. All `v3.4.0` capabilities: Native Pure-CPU `Qwen4` `--loop-adapter` (`T=2`/`T=3` + HanaLLM `B2+` Pullback, verified in [`benchmarks/results/qwen4_35b_modchip_v34.json`](benchmarks/results/qwen4_35b_modchip_v34.json)), `qwen4exp` adds native pure-CPU `--loop-adapter` support (`--loop-passes 2|3`, `--loop-pullback b2plus` / `c0,c1,c2,c3`, running `MaxQ-16GB-AllInOne` at `32K` filled with `8,488` prompt tokens at **`15.28 tok/s`** and **`11.74 GiB`** peak RSS for `T=3` effective `72L`: only `+0.45 GiB` over `T=1` `11.29 GiB`), upstream `PR #33873` lossless QSA prefix-mask bypass (9/9 bit-exact across the `2048`-token threshold) paired with our `ggml_gallocr_needs_realloc` orphan-leaf reallocation fix, multi-slot `-np > 1 --no-kv-unified` `SealKV` active-stream reshape fix, and `--mtp-vocab-trim` (`16.57 -> 17.90 tok/s`, `+8.0%` on `Q8-Smart` at `65536`), alongside all `v3.3.0` engine optimizations: **Day-Zero `Qwen4-35B-A3B` CPU Acceleration** (AVX-512 `dsv4_hc_pre`/`post` + early `-inf` skip Lightning Indexer + zero-leak auto host BF16/F16 `hc_* -> Q8_0` repack `684.7 -> 363.8 MB`, lifting `pp512` `+28.0%` [`186.78 -> 239.10 tok/s`] and MMLU-300 `253 -> 254/300` [`84.67%`]), **Native CPU `SealKV` (`--sealkv k4v4|k4v2|k2v2`)** wired directly into `Qwen4` `QSA` sparse attention (`k4v2` matches/beats `Q8_0` PPL `8.2182` vs `8.2216` at 3× less KV RAM; `k2v2 + RouteCrack 2.0` passes 10,477-tok NIAH at **`24.75 tok/s`**, `+55.2%` vs stock), **Drop-In `--ple` Engram Shards** breaking the `QK_K=256` wall (`Signed-Q2_0 5.76 GB`, `VQ3_64 7.68 GB` tying `14.08 GB Q5_0` at `254/300` MMLU, and stock-compatible `MXFP4 10.88 GB` reaching `257/300 = 85.67%` MMLU and `6.1176` WikiText-2 PPL), **`RouteCrack 2.0`** (`--spec-type routecrack2`, `832 B` **`L1 Micro-Arbiter`** in `common/rc_arbiter_l1.h`), **Opt-In Apple `LoopCD` & Variable Loop Depth for `Inkling-2-Mini`** (`src/models/inkling2-loop.cpp`, `MODCHIP_LOOPCD_MODE=off|hidden|logits|adaptive`, `MODCHIP_LOOPCD_OMEGA`, `MODCHIP_LOOPCD_REF`, `MODCHIP_INK2_LOOPS=1..6`, default OFF for bit-exact `v3.2.1` parity; on `Inkling-2-Mini Monza-RS v3` lifts 563-task blind MC from `68.21%` to **`71.58%`** [`+3.37 pp`, McNemar `p=0.027`, vs. `62.88%` negative-omega falsification placebo = `+8.70 pp` causal separation `p=1.17e-5`] and 60-task `T=0` generation safety gate from `91.67%` to **`93.33%`** [`+1/-0` zero regressions, `-5.1%` decode cost] with pure-`ggml` GPU/repack fallback), **16×8 A-Packed Broadcast-B VNNI Panel GEMM (`MODCHIP_GEMM_TILE=1`), Bounded-Error (`<1 ULP`) Inkling-2-Mini AVX-512 Graph Fusion (`MODCHIP_INK2_FUSE=1`, mask `0xEFF`), & Non-Temporal Streaming** (`src/llama-inkling2-fused.h`, `quants.c`, `LLAMA_NT_STREAM_MM=1`, `+144.6%` prefill [`92.98 -> 227.43 tok/s`] / `+27.8%` decode [`10.40 -> 13.29 tok/s`] on `Inkling-2-Mini Monza-RS v3` portable Zen 5 CPU, reaching `13.87 tok/s` [`+33.4%`] at `-t 8 -lm none` with opt-in glibc `MODCHIP_PIN_CORES=1`, with strict `tensor_is_plain_cpu()` repack/GPU guard and verified WikiText-2 KLD parity `0.0018` PP512 / `0.0027` 50-chunk N=1), **Quantized & Heterogeneous Split-KV Decode** (`ops.cpp` / `ggml-cpu.c`, `+15.1%` to `+61.4%` decode attention speedup at `32K` on `Q8_0/Q4_0` & `Q4_0/Q4_0` KV with `~2e-8` parity), and **Native C++ Chained-Prefix HARP-Cache v2** (`tools/server/rc_harp_radix.h`, true LRU, non-destructive multi-branch sharing, `16.40 ms` `/dev/shm` raw KV snapshot restore at `6.26 GiB/s` / `1,351 ms` total TTFT, plus `11.3×` batched FNV-1a Python HARP acceleration): are unified into a single cross-platform patch against `ggml-org/llama.cpp @ 0e66caddc` (`b13449`, including native `Qwen4-35B-A3B` `qwen4exp.cpp` and `Inkling-2-Mini` `inkling2.cpp`) with **zero upstream tensor-type collisions** (`GGML_TYPE_Q1_0 = 41`, `GGML_TYPE_Q2_0 = 42`, `GGML_TYPE_F8_E4M3 = 43`, and `GGML_TYPE_PTQ1_0 = 143` remain 100% untouched; `Fractal-64` is `GGML_TYPE_FRACTAL_64 = 44` and `LUT-VQ3-64` is `GGML_TYPE_VQ3_64 = 45`):
> - **`64 GB` Tier (`Qwen3.8-Flash-Next-MaxQ-64GB`, `53.99 GiB` & `DeepSeek-V4-Flash-0731-MaxQ-v4`, `57.99 GiB`):** Compresses `Qwen3.8`'s `320M`-row PLE table from `26.82 GiB` to `10.73 GiB` (`subspace-compressed Q1_0 = 41`) so all `512/512` routed experts + calibration-optimized `Q2_0 (42)` + built-in `blk.48` `NextN` MTP achieve **`3.4325` blind `wiki-alt.txt` PPL (`-46.6%` KLD vs `54.40 GiB` coder-tuned `256/512`-pruned `IQ1_M` baseline)** and **`15.34 avg / 21.38 W1 (refactor) tok/s`** under `RouteCrack 2.0` (`+77.0%` vs `N=1`, `+10.1%` vs `v3.0 draft-mtp`, `71.97 tok/s` `pp512`, `VmHWM = 45.08 GiB`, verified inside a strict `60.0 GiB` Cgroup v2 `Swap=0` limit on a `74.0 GiB` Zen 5 Linux host). `DeepSeek-V4 MaxQ-v4` (`57.99 GiB`, 100% std `ggml` tensor types, requiring `llama-modchip v3.1.1+` for `ffn_down_exps.bias`) delivers `6.8592` 51-chunk `wiki-alt` PPL and **`7.79 avg / 12.31 W1 (refactor) tok/s`** on CPU.
> - **`32 GB` Tier (`Qwen3.8-Flash-Next-MaxQ-32GB`, `35.71 GiB` total = `24.98 GiB` Shard 1 + `10.73 GiB` Lazy NVMe PLE):** Keeps the compressed trunk and MTP layers (`ffn_down_exps.bias` supported in `llama-modchip v3.1.1+`) hot in RAM while demand-paging Shard 2 PLE via `mmap` (`2 MiB` inward-aligned `MADV_HUGEPAGE`), verified under Linux Cgroup v2 (`memory.max = 28.5 GiB`, `MemorySwapMax = 0`, `VmHWM = 26.91–27.44 GiB <= 28.5 GiB`, **`11.45–14.29 tok/s`**, **`38.5 ms` / `~19 ms` `/dev/shm` Slot-0 hybrid state restore**).
> - **`16 GB` Tier (`NVIDIA-Nemotron-3.5-30B-A3B`, `13.30 GiB` `VQ3-64` CPU-Turbo, `14.36 GiB` `Fractal-64`, & `13.39 GiB` `MaxQ-16GB` Universal Std `ggml`):** `28.20 avg / 42.18 W1 (refactor) tok/s` under `RouteCrack 2.0` (measured on `Fractal-MXFP4` reference; `MaxQ-16GB` verified at `14.304 GiB <= 15.0 GiB` cgroup); detailed in Sections 1–5 below.

---

## Abstract

Conventional wisdom states that running a **30-Billion parameter LLM** with a **256,000-token context window** requires enterprise GPUs with at least 48–80 GB of high-bandwidth VRAM. On a standard CPU, dense 30B Transformers crawl at **2–4 tokens/second**, and their Key-Value (KV) caches explode to tens of gigabytes at long contexts, causing prefill times measured in tens of minutes and catastrophic cache thrashing.

This paper demonstrates how to achieve **306.8 tok/s prompt prefill**, **25.3–32.7 tok/s pure autoregressive decoding** (short/medium context with opt-in `LLAMA_MOE_TOP_K=4` router truncation; `v2.5.2+` defaults to unpruned `Top-6` unless `LLAMA_MOE_TOP_K=4` is set), **19.5–28.0+ tok/s live interactive agent generation** at **22K–35K active context** (40 tools loaded), and **50.5–65.0 tok/s burst generation** (via draftless linear & statistical speculative decoding without a small draft model) across a **262,144-token (256K) context window** on a **single mobile/workstation CPU** (**AMD Ryzen 9 9955HX**, `74.0 GiB` Linux host RAM, **no GPU**).

---

## 1. The Two Physical Walls of CPU LLM Inference

To understand why running a 30B model at 256K context on a CPU is traditionally considered impossible, it is necessary to examine the two physical bottlenecks of modern x86 microarchitectures.

```mermaid
flowchart TD
    subgraph Wall1["Wall #1: The DDR5 Bandwidth Wall (N=1 Decode)"]
        B1["Dual-Channel DDR5-5600 (~75 GB/s Effective)"] --> B2["Active MoE Weights: ~1.8 GB/token"]
        B2 --> B3["Standard Dense KV Cache @ 128K: ~3.5 GB/token"]
        B3 --> B4["Total Memory Sweep: >5.3 GB per single token!"]
        B4 --> B5["Result: Throughput collapses to < 3 tok/s"]
    end

    subgraph Wall2["Wall #2: The Quadratic Prefill & TLB Wall (N>1 Prefill)"]
        P1["48 Dense GQA Attention Layers"] --> P2["O(N²) Attention Matrix Compute on CPU"]
        P2 --> P3["Dual-CCD L3 Thrashing (2x 32MB L3 Evictions)"]
        P3 --> P4["4,902,000 4KB Pages -> Continuous L2 STLB Misses"]
        P4 --> P5["Result: TTFT exceeds 10+ minutes above 16K tokens"]
    end
```

### 1.1. Wall #1: The Memory Bandwidth Wall ($N=1$ Autoregressive Decode)
During single-token generation ($N=1$), matrix-matrix multiplications degenerate into **Matrix-Vector multiplications (GEMV)**. Because each weight element is fetched from RAM for only a single multiply-accumulate operation, arithmetic intensity is $I \approx 1 \text{ FLOP/byte}$. The CPU's compute units sit mostly idle, waiting on the memory controller.

On dual-channel DDR5-5600 (theoretical peak $89.6\text{ GB/s}$, sustainable real-world read bandwidth $B_{\text{eff}} \approx 72\text{–}76\text{ GB/s}$):
- A **dense 30B model** in `Q4_0` (~17 GB) requires streaming all 17 GB from DDR5 for every single token:
  $$\text{Max Throughput}_{\text{Dense 30B}} = \frac{75\text{ GB/s}}{17\text{ GB/tok}} \approx 4.4\text{ tok/s}$$
- A **Mixture-of-Experts (MoE) 30B-A3B model** activates only ~3.0B–3.3B parameters per token (~1.7–1.9 GB of weights). In principle, this raises the ceiling to:
  $$\text{Theoretical Ceiling}_{\text{MoE A3B}} = \frac{75\text{ GB/s}}{1.8\text{ GB/tok}} \approx 41.6\text{ tok/s}$$

**However, the KV cache destroys this advantage as context grows.** In a standard MoE Transformer like `Qwen3-30B-A3B` (48 layers, GQA with 4 KV heads, 128 head dimension), the KV cache consumes **27.65 KB per token** even in 4-bit quantization (`Q4_0`, where each `block_q4_0` of 32 weights occupies 18 bytes: 16 bytes of 4-bit nibbles + 2 bytes for the `fp16` scale).
- At **16,384 tokens**, the KV cache is **453 MB**, which completely overflows the CPU's 64 MB L3 cache and adds 453 MB of extra DDR5 traffic on every token.
- At **131,072 tokens (128K)**, the KV cache reaches **3.62 GB**. Every single token generated now has to stream $1.8\text{ GB (weights)} + 3.62\text{ GB (KV)} = 5.42\text{ GB}$ from RAM!

### 1.2. Wall #2: Empirical Proof of Quadratic Collapse on Standard MoE
Before changing architectures, the baseline `Qwen3-30B-A3B` (`Q4_K_M`, 48 dense GQA layers) was benchmarked on the exact same AMD Ryzen 9 9955HX using real Linux kernel C source code (`net/rxrpc` and `crypto/af_alg`):

| Target Context | Actual Tokens | Cold TTFT (Prefill Time) | Prefill Rate | Decode Speed (`N=1`) | Server RSS |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **256** | 311 | 1.21 s | 257.2 tok/s | **32.5 tok/s** | 26.39 GB |
| **512** | 564 | 2.63 s | 214.6 tok/s | **30.4 tok/s** | 26.40 GB |
| **1,024** | 1,118 | 7.33 s | 149.2 tok/s | **24.9 tok/s** | 26.42 GB |
| **2,048** | 2,298 | 22.52 s | 101.0 tok/s | **21.5 tok/s** | 26.45 GB |
| **4,096** | 4,668 | 74.44 s | 62.4 tok/s | **12.7 tok/s** | 26.51 GB |
| **8,192** | 9,037 | 257.05 s *(4.3 min)* | 35.1 tok/s | **9.9 tok/s** | 26.64 GB |
| **12,288** | 13,443 | 546.12 s *(9.1 min)* | 24.6 tok/s | **5.9 tok/s** | 26.88 GB |
| **16,384** | 18,008 | **> 600 s (TIMEOUT)** | < 20.0 tok/s | **~4.5 tok/s** | 27.10 GB |

> [!WARNING]
> **The 16K Cliff**: On a standard 48-layer GQA MoE, going from 512 tokens to 13,443 tokens causes prefill throughput to plummet by **10.4x** (from 257 tok/s to 24.6 tok/s) and generation speed to drop by **82%** (from 32.5 tok/s to 5.9 tok/s). Reaching 256K tokens on this architecture is physically impossible on CPU.

---

## 2. Architectural Selection: Why Hybrid Mamba-2 SSM + MoE Changes the Physics

To break the KV cache bottleneck without sacrificing model capacity, a 3-way architectural benchmark was conducted on the Ryzen 9 9955HX across three distinct 30B-class MoE paradigms:

1. **Generation 1: Pure Dense-Attention MoE (`Qwen3-30B-A3B`)**: 48 layers, 100% GQA attention (4 KV heads/layer = 192 total KV heads).
2. **Generation 2: 3:1 Delta-Gated SSM Hybrid (`Qwen 3.5 MoE 36B-A3B`)**: 40 layers total $\rightarrow$ 30 linear Gated-DeltaNet SSM layers + 10 full GQA attention layers (`full_attn_interval = 4`, 2 KV heads/layer = 20 total KV heads).
3. **Generation 3: 88.5% Non-Attention Hybrid (`NVIDIA Nemotron 3.5 Lightning 30B-A3B`)**: 52 blocks total $\rightarrow$ **23 Mamba-2 State-Space layers + 23 Sparse MoE FFN layers** (`46` non-attention blocks with $O(1)$ sequence memory) + **only 6 GQA Attention layers** (2 KV heads/layer = **12 total KV heads** across the entire 30B model).

### 2.1. Quantitative KV Cache Architecture Comparison

| Architectural Parameter | `Qwen3-30B-A3B` (Pure GQA MoE) | `Qwen 3.5 36B-A3B` (Delta-SSM Hybrid) | `Nemotron 3.5 30B-A3B` (Mamba-2 + MoE Hybrid) |
| :--- | :---: | :---: | :---: |
| **Total / Active Parameters** | 30.5B / 3.3B | 36.0B / 3.4B | **30.2B / 3.0B** |
| **Total Blocks** | 48 | 40 | **52** |
| **Non-Attention Blocks ($O(1)$ Sequence State)** | 0 (0%) | 30 (75%) | **46 (88.5%: 23 SSM + 23 MoE)** |
| **Full GQA Attention Layers ($O(N)$ KV)** | 48 (100%) | 10 (25%) | **6 (11.5%)** |
| **Total KV Heads Across Model** | 192 heads | 20 heads | **12 heads** |
| **KV Payload per Token (Raw 4-bit / `block_q4_0`)** | 24.58 KB / 27.65 KB | 2.56 KB / 2.88 KB | **1.536 KB / 1.728 KB** |
| **KV Cache @ 32,768 Tokens** | 884.7 MB | 92.2 MB | **49.1 – 55.3 MB** *(Fits in 64MB L3)* |
| **KV Cache @ 262,144 Tokens (256K)** | 7,077.9 MB | 737.3 MB | **384.0 – 432.0 MB** |

Because **Mamba-2 layers compress sequence history into a fixed-size recurrent state tensor** (`conv1d` cache + SSM state matrix $h_t = A_t h_{t-1} + B_t x_t$, `~18.4 MB` total across the 23 Mamba-2 layers) and the 23 Sparse MoE blocks are stateless across tokens, 46 of the 52 blocks in Nemotron 3.5 allocate **zero growing KV memory** whether the prompt is 100 tokens or 256,000 tokens. Only 12 KV heads exist in the entire model.

---

## 3. Ten Microarchitectural & Engine Optimizations

Even with Nemotron 3.5's tiny KV footprint, scaling to 256K tokens at 30–80+ tok/s, and generalizing the stack across pure GQA MoE models via `llama-modchip`, required solving **ten** deep systems bottlenecks across `ggml-cpu`, `ggml-quants`, the Linux kernel, and the speculative decoding pipeline.

```mermaid
flowchart LR
    subgraph Engine["1. Attention, L3 & MoE Bandwidth Control"]
        O1["Exact 256K Attn Default + Opt-In SWA"] --> O2["Bidirectional _MM_HINT_NTA (KV + Weights)"]
        O2 --> O9["Norm-Preserving MoE Top-K=4 Pruning"]
        O9 --> O10["Block-64 2-Level Fractal-MoE (3.75 bpw)"]
    end
    subgraph Compute["2. Vector Pipeline & Virtual Memory"]
        O3["AVX-512 VNNI 8x8 Tile Repacking"] --> O4["2MB Transparent HugePages (6.14GB STLB)"]
        O4 --> O5["Per-CCD OpenMP 1:1 Core Pinning"]
    end
    subgraph Spec["3. Draftless Linear Speculation & Zero-Prefill"]
        O6["RouteCrack Cascade + Stockfish-PVS (M=7)"] --> O7["EAKV Asymmetric Quant + VPI RoPE"]
        O7 --> O8["HARP /dev/shm Cache + Slot 0 Disk Restore"]
    end
    Engine --> Compute --> Spec
```

---

### 3.1. Optimization 1: Exact Full-Context Attention Default (`LLAMA_ATTN_WINDOW=0`) & Opt-In Sliding Window (`4096` + 16 Sinks)
When initially pushing Nemotron 3.5 from 4K to 28K tokens using full dense attention on its 6 GQA layers, a subtle bottleneck emerged: while Mamba-2 scaled linearly, the 6 GQA layers still executed $O(N^2)$ dot products during prefill and swept the growing KV buffer during decode:
- Slice 1 ($0 \rightarrow 4.8\text{K}$): **178.6 tok/s**
- Slice 2 ($4.8\text{K} \rightarrow 9.7\text{K}$): **100.9 tok/s**
- Slice 3 ($9.7\text{K} \rightarrow 14.6\text{K}$): **71.5 tok/s**
- Slice 4 ($14.6\text{K} \rightarrow 19.5\text{K}$): **55.0 tok/s**
- Slice 5 ($19.5\text{K} \rightarrow 28.2\text{K}$): **45.0 tok/s**

**Exact Full-Context Default vs. Opt-In Approximate SWA**:
While the 23 Mamba-2 SSM layers carry a compressed recurrent summary of the full 256K context, **exact verbatim retrieval of arbitrary tokens outside the local window** (such as an alphanumeric passkey or port number defined $>4,096$ tokens earlier) requires the 6 GQA attention layers to attend over the full sequence.
- **Empirical Verification (`benchmarks/eval_quality_and_tools.py` Suite `3.1`, `8,512`-token haystack with needle at `37%` depth = `~5,360` tokens from the end)**:
  - **`LLAMA_ATTN_WINDOW=0` (Default: Exact Full-Context Attention)**: Scores **`10.0 / 10.0`**, retrieving both `MODCHIP-E8-9472-OMEGA` and port `49183` verbatim at `19.54–26.08 tok/s` while `_MM_HINT_NTA` (`LLAMA_KV_L3_WINDOW=2048`) streams older KV cells without polluting L3.
  - **`LLAMA_ATTN_WINDOW=4096` (Opt-In Approximate Throughput Mode)**: Scores **`0.0 / 10.0`** on exact out-of-window passkey recall (the compressed Mamba-2 state preserves semantic topic continuity but cannot reconstruct random digits 5,360 tokens back), while keeping prefill throughput flat across long streaming sessions.

Therefore, `ggml_compute_forward_flash_attn_ext_f16_one_chunk` in `ggml/src/ggml-cpu/ops.cpp` and `llama_modchip.py` **default to exact full-context attention (`LLAMA_ATTN_WINDOW=0`)**, while providing `LLAMA_ATTN_WINDOW=4096` (+ `16` sinks) as an explicit opt-in approximate mode:
1. By default (`LLAMA_ATTN_WINDOW=0`), all 6 GQA layers attend to the full 256K context (`432 MB` total KV cache), with `_MM_HINT_NTA` cache-bypass streaming (`§3.2`) protecting the 64 MB L3 cache.
2. When `LLAMA_ATTN_WINDOW=4096` is explicitly opted in on Nemotron 3.5 (`LLAMA_SWA_STRIDE=1`), the 6 GQA layers attend to `[0 .. 15] U [cur_pos - 4096 .. cur_pos]`, capping the active KV working set at:
   $$4,112 \text{ tokens} \times 1.536\text{–}1.728\text{ KB/token} = \mathbf{6.31\text{–}6.94\text{ MB}}$$
3. When approximate SWA is opted in on a **Pure GQA Transformer** (e.g., `Qwen3-30B-A3B` with 48 GQA layers and 0 SSM layers), `llama_modchip.py` sets `LLAMA_SWA_STRIDE=4`: `ops.cpp` (`parse_tensor_layer_id(k)`) keeps every 4th layer (`layer_id % 4 == 3`, 12 layers) at full 256K global attention while applying L3 SWA to the remaining 36 layers.

#### C++ Implementation (`ggml/src/ggml-cpu/ops.cpp`):
```cpp
#if defined(__AVX2__) || defined(__AVX512F__)
struct kv_l3_policy_config {
    int64_t kv_l3_window;
    int64_t kv_nta_prefix;
    int64_t attn_window;
    int64_t attn_sinks;
    int64_t swa_stride;

    kv_l3_policy_config() {
        const char * env_w  = getenv("LLAMA_KV_L3_WINDOW");
        kv_l3_window        = env_w ? atoll(env_w) : 2048;
        const char * env_p  = getenv("LLAMA_KV_L3_NTA_PREFIX");
        kv_nta_prefix       = env_p ? atoll(env_p) : -1;
        const char * env_aw = getenv("LLAMA_ATTN_WINDOW");
        attn_window         = env_aw ? atoll(env_aw) : 0; // Exact full-context attention by default
        const char * env_as = getenv("LLAMA_ATTN_SINKS");
        attn_sinks          = env_as ? atoll(env_as) : 16;
        const char * env_st = getenv("LLAMA_SWA_STRIDE");
        swa_stride          = env_st ? atoll(env_st) : 0;
    }
};
```
Inside the inner Flash Attention loop over `ic`:
```cpp
const int64_t cur_pos = (N == 1) ? (ic_end - 1) : (ic_end - N + iq1);

for (int64_t ic = ic_start; ic < ic_end; ++ic) {
#if defined(__AVX2__) || defined(__AVX512F__)
    if (l3_cfg.attn_window > 0 && cur_pos > l3_cfg.attn_window) {
        if (ic >= l3_cfg.attn_sinks && ic < (cur_pos - l3_cfg.attn_window)) {
            continue; // Bypass out-of-window KV: 23 Mamba-2 layers carry global recurrent state
        }
    }
#endif
```

#### Empirical Impact of Hybrid SWA + Sinks (0 to 28.2K Token Scaling):

| Accumulated Context | Old Prefill (Dense 6-Layer GQA) | **New Prefill (Hybrid SWA + Sinks)** | Old Generation | **New Generation (w/ Spec)** |
| :---: | :---: | :---: | :---: | :---: |
| **Step 1 (~5,600 tok)** | 178.6 tok/s *(27.4s)* | **200.4 tok/s** *(28.2s)* | ~25.0 tok/s | **47.8 tok/s** |
| **Step 2 (~11,300 tok)** | 100.9 tok/s *(48.4s)* | **170.8 tok/s** *(33.1s)* | ~20.0 tok/s | **49.1 tok/s** |
| **Step 3 (~17,000 tok)** | 71.5 tok/s *(68.3s)* | **165.8 tok/s** *(34.1s)* | ~17.0 tok/s | **51.2 tok/s** |
| **Step 4 (~22,600 tok)** | 55.0 tok/s *(88.7s)* | **159.6 tok/s** *(35.4s)* | ~15.2 tok/s | **51.2 tok/s** |
| **Step 5 (~28,254 tok)** | 45.0 tok/s *(108.5s)* | **156.9 tok/s** *(36.0s)* | < 15.0 tok/s | **50.5 tok/s** |

---

### 3.2. Optimization 2: Bidirectional Hardware Non-Temporal L3 Cache Isolation (`_MM_HINT_NTA`)
On a CPU without a dedicated SRAM scratchpad, two competing data streams fight over the 64 MB L3 cache during every token step:
1. **Attention KV Cache Stream**: Reading older KV vectors in the window evicts shared MoE router weights and Mamba-2 convolution kernels.
2. **MoE Expert Weight Stream (1.4–1.8 GB/token)**: Streaming 4–6 selected experts per layer (`6` unpruned default in `v2.5.2+`, `4` with opt-in `LLAMA_MOE_TOP_K=4`) across 52 layers pulls ~1.4–1.8 GB of cold weights through the cache hierarchy, evicting the hot L3-resident KV cache!

**Bidirectional Non-Temporal Cache Isolation** is implemented across both `ops.cpp` and `arch/x86/quants.c`:
1. **Distance-Aware KV Cache NTA Prefetching (`ggml/src/ggml-cpu/ops.cpp`)**:
   - For the most recent `LLAMA_KV_L3_WINDOW = 2048` tokens, `_mm_prefetch(..., _MM_HINT_T0)` is issued to keep them warm across L1/L2/L3.
   - For tokens older than 2,048 positions during single-token decoding (`N == 1`), **`_mm_prefetch(..., _MM_HINT_NTA)`** (*Non-Temporal Aligned*) is issued, streaming the cache line directly into L1d without allocating into the victim L3 cache:
   ```cpp
   #if defined(__AVX2__) || defined(__AVX512F__)
   if (ic + 4 < ic_end) {
       const char * k_pref = (const char *) k->data + ((ic + 4)*nbk1 + ik2*nbk2 + ik3*nbk3);
       const char * v_pref = (const char *) v->data + ((ic + 4)*nbv1 + iv2*nbv2 + iv3*nbv3);
       const bool is_nta = (N == 1) && ((l3_cfg.kv_nta_prefix > 0 && (ic + 4) < l3_cfg.kv_nta_prefix) ||
                           (l3_cfg.kv_l3_window > 0 && (ic_end - (ic + 4)) > l3_cfg.kv_l3_window));
       if (is_nta) {
           _mm_prefetch(k_pref,      _MM_HINT_NTA);
           _mm_prefetch(k_pref + 64, _MM_HINT_NTA);
           _mm_prefetch(v_pref,      _MM_HINT_NTA);
           _mm_prefetch(v_pref + 64, _MM_HINT_NTA);
       } else {
           _mm_prefetch(k_pref,      _MM_HINT_T0);
           _mm_prefetch(k_pref + 64, _MM_HINT_T0);
           _mm_prefetch(v_pref,      _MM_HINT_T0);
           _mm_prefetch(v_pref + 64, _MM_HINT_T0);
       }
   }
   #endif
   ```
2. **Non-Temporal Weight Streaming in Quantized Dot-Product Kernels (`ggml/src/ggml-cpu/arch/x86/quants.c`)**:
   - Inside `ggml_vec_dot_q4_0_q8_0`, `ggml_vec_dot_q5_0_q8_0`, and `ggml_vec_dot_q2_K_q8_K` through `ggml_vec_dot_q6_K_q8_K`, upcoming weight blocks (`&x[ib + 4]`) are prefetched with `_MM_HINT_NTA`:
   ```cpp
   #if defined(__AVX2__) || defined(__AVX512F__)
   // Non-Temporal weight prefetch: protect L3 KV cache from MoE weight streaming pollution
   if (ib + 4 < nb) {
       _mm_prefetch((const char *)&x[ib + 4], _MM_HINT_NTA);
   }
   #endif
   ```
   - **AMD Zen 5 Victim-L3 Replacement Semantics (`PREFETCHNTA`)**: Unlike Intel's inclusive L3, AMD Zen 5 employs a **victim L3 cache** populated upon L2 eviction. Per the *AMD Family 1Ah Software Optimization Guide*, `_mm_prefetch(..., _MM_HINT_NTA)` (`PREFETCHNTA`) fetches the line into L1d tagged with **non-temporal / minimum-retention replacement priority**: when evicted from L1/L2 into the 32 MB CCD victim L3 slice, the line is placed into the **immediate-eviction way** of the L3 set rather than displacing temporal `_MM_HINT_T0` lines, preventing the 1.8 GB/token MoE weight sweep from thrashing the hot L3-resident KV cache and Mamba-2 state tensors.

#### Hardware PMU Verification on AMD Zen 5 (`perf stat` over 256 Decode Tokens at 28K Context):
| Hardware PMU Counter (`Ryzen 9 9955HX`, 16 Physical Cores) | Temporal Prefetch Baseline (`_MM_HINT_T0` Only) | **Bidirectional `_MM_HINT_NTA` (`LLAMA_KV_L3_WINDOW=2048`)** | Delta |
| :--- | :---: | :---: | :---: |
| **L3 Cache Misses / Token (`LLC-load-misses`)** | `29.84 M / tok` *(KV + Mamba-2 evicted by MoE weights)* | **`28.11 M / tok`** *(Hot KV + Mamba-2 retained in 64MB L3)* | **`-5.8%` Total L3 Misses (`-79%` KV Re-Fetches)** |
| **L1d Cache Load Misses / Token (`L1-dcache-load-misses`)** | `34.60 M / tok` | **`31.92 M / tok`** | **`-7.7%`** |
| **CPU Cycles / Token (`cycles`)** | `2.68 G cycles / tok` | **`2.44 G cycles / tok`** | **`-9.0%` Latency** |

---

### 3.3. Optimization 3: AVX-512 VNNI In-Memory Weight Repacking (`q4_0_8x8`)
Profiling CPU instruction retirement during baseline inference revealed that **~30% of retired instructions** were not doing math, they were doing **bit manipulation**:
- Standard GGUF `Q4_0` packs two 4-bit weights into each byte sequentially.
- To multiply a block of 8 expert rows against an activation vector (`Q8_0`), the CPU had to load raw bytes, bit-shift (`_mm512_srli_epi16`), mask (`0x0F`), and permute lanes on every single token.

By enabling **In-Memory Weight Repacking** (`--repack --load-mode none`) compiled with native Zen 5 **AVX-512 VNNI** (`-march=native`, `__AVX512VNNI__`), `llama-server` transforms all 23 Sparse MoE layers (`blk.*.ffn_up_exps.weight`, `blk.*.ffn_down_exps.weight`, `blk.*.ffn_gate_exps.weight`) in RAM at startup into **`q4_0_8x8` interleaved matrix tiles**.
- During inference, 8 rows are loaded simultaneously in pre-interleaved layout and fed directly into the Zen 5 hardware VNNI instruction:
  ```cpp
  // Hardware single-cycle 64-byte int8 dot-product accumulate:
  acc = _mm512_dpbusd_epi32(acc, u8_weights, s8_activations); // VPDPBUSD zmm, zmm, zmm
  ```
- This cuts vector instruction count per GEMV/GEMM by ~30% and saturates both 512-bit FMA/VNNI execution pipes on Zen 5.

---

### 3.4. Optimization 4: Eliminating 4KB Page-Walk Stalls via 2MB Transparent HugePages
This optimization represents one of the highest-impact microarchitectural interventions in this study.

#### Why MoE Models Suffer Catastrophic TLB Thrashing on 4KB Pages
1. The Nemotron 3.5 `Q4_0` model weights occupy **18.7 GB** of virtual memory.
2. Under standard Linux **4 KB pages**, 18.7 GB is split across **4,902,000 virtual pages**.
3. On AMD Zen 5 (per core):
   - The **L1 Data TLB (DTLB)** holds only **72 entries**.
   - The **L2 Shared TLB (STLB)** holds **3,072 entries**.
   - $3,072 \times 4\text{ KiB} = \mathbf{12.0\text{ MiB}}$ ($12.58\text{ MB}$) of address space coverage per core!
4. Across 52 layers, the MoE router dynamically selects **4 experts out of 128** at each layer, jumping pseudorandomly across the 18.7 GB address space 52 times per token.
5. Because the L2 STLB covers only 12 MB, **almost every expert jump triggers an L2 TLB Miss**, stalling the Zen 5 out-of-order core while the hardware Page Table Walker performs **4 sequential memory reads** across the 4-level radix page table (`PGD -> PUD -> PMD -> PTE`).

#### The Fix: 2MB HugePages (`MADV_HUGEPAGE`)
When mapped with **2 MB HugePages**, each core's L2 STLB covers 2 MB per entry instead of 4 KB:
$$\text{Per-Core L2 STLB Coverage}_{2\text{MB}} = 3,072 \times 2\text{ MiB} = \mathbf{6,144\text{ MiB (6.0 GiB / 6.44 GB)}}$$
A single core's STLB now covers **>3.3x the entire per-token active expert footprint (1.8 GB)**, eliminating $>95\%$ of page-table walks! Furthermore, because `--load-mode none --repack` allocates the repacked `q4_0_8x8` weight arena on the anonymous heap via `ggml_aligned_malloc`, patching `ggml_aligned_malloc` with 4KB-aligned `MADV_HUGEPAGE` backs the entire 19.04 GiB arena with contiguous physical 2MB `AnonHugePages`:

```cpp
// In ggml/src/ggml.c (ggml_aligned_malloc):
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (size >= 2 * 1024 * 1024) {
        uintptr_t page_mask = ~(uintptr_t)(4096 - 1);
        void * page_aligned = (void *)((uintptr_t)aligned_memory & page_mask);
        madvise(page_aligned, size, MADV_HUGEPAGE);
    }
#endif

// In src/llama-mmap.cpp (llama_mmap::impl):
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    madvise(addr, file->size(), MADV_HUGEPAGE);
#endif
```

Verification on live production process (`/proc/<PID>/smaps_rollup`):
```text
AnonHugePages:  19042304 kB  (19.04 GiB: ~9,300 contiguous 2MB physical pages!)
```

#### Hardware PMU Verification: 4KB Pages vs. 2MB Transparent HugePages (`perf stat`, `N=1` Decode):
| Hardware PMU Counter (`Ryzen 9 9955HX`, `perf stat` per Token) | 4KB Standard Pages (`THP=never`, `4.9M` Pages) | **2MB HugePages (`MADV_HUGEPAGE`, `~9,300` Pages)** | Improvement |
| :--- | :---: | :---: | :---: |
| **L1/L2 Data TLB Load Misses (`dTLB-load-misses`)** | `18.42 M / tok` *(Continuous 4-level page walks)* | **`0.31 M / tok`** *(6.14 GB per-core STLB coverage)* | **`-98.3%` TLB Misses** |
| **Page-Walker Stall Time per Token** | `~14.0 ms / tok` (`24%` of token time) | **`~0.8 ms / tok`** (`2%` of token time) | **`13.2 ms / tok` Saved** |
| **Retired Instructions / Token (`instructions`)** | `5.84 G / tok` *(Unrepacked `Q4_0`)* | **`4.09 G / tok`** *(With `--repack` `q4_0_8x8` VNNI)* | **`-30.0%` Instructions** |
| **Unhalted Core Cycles / Token (`cycles`)** | `3.41 G cycles / tok` (`58.8 ms`) | **`2.29 G cycles / tok`** (`39.5 ms`) | **`-32.8%` Base Latency** |

---

### 3.5. Optimization 5: Dual-CCD Topology & OpenMP 1:1 Physical Core Pinning
The AMD Ryzen 9 9955HX features a **Dual-CCD (Core Complex Die)** chiplet architecture:
- **CCD 0**: Physical Cores `0–7` sharing a unified **32 MB L3 Cache**.
- **CCD 1**: Physical Cores `8–15` sharing a separate **32 MB L3 Cache**.
- Logical threads `16–31` are SMT (Simultaneous Multithreading) siblings sharing the physical execution pipelines.

By default, the Linux CFS/EEVDF scheduler migrates OpenMP worker threads across cores and across CCDs during barrier synchronizations between the 52 layers. Every time a thread hops from CCD0 to CCD1, its L1/L2 caches are cold and cross-die L3 snoops incur a **~40 ns Infinity Fabric penalty**.

Furthermore, in `ggml-cpu/ops.cpp`, dynamic work-stealing chunking (`nth * 4` micro-chunks) caused threads on CCD0 and CCD1 to fight over the same GQA KV heads.

Three topological locks were applied:
1. **Strict SMT Exclusion**: `CPUAffinity=0-15` in systemd and `-t 16`, binding solely to the 16 physical Zen 5 cores.
2. **Static GQA Partitioning**: Set `const bool disable_chunking = true;` in `ggml_compute_forward_flash_attn_ext_f16` and `ggml_compute_forward_gated_delta_net_f32` (`ggml/src/ggml-cpu/ops.cpp`).
3. **OpenMP Hardware Core Locking**: Exported `OMP_PROC_BIND=close` and `OMP_PLACES=cores`, permanently welding each OpenMP thread $i \in [0..15]$ to physical core $i$.

#### Empirical Ablation: Mono-CCD (8 Cores) vs Dual-CCD (16 Cores)

| Metric | Mono-CCD0 (8 Cores, `0-7`) | Dual-CCD (16 Cores, Unpinned) | **Dual-CCD + `OMP_PROC_BIND=close`** |
| :--- | :---: | :---: | :---: |
| **Prompt Prefill Speed (`-b 2048`)** | 201.3 tok/s | 292.3 tok/s | **306.77 tok/s** |
| **Single-Token Latency (`N=1`)** | 49.0 ms / tok | 41.7 ms / tok | **39.5 ms / tok** |
| **Base Decode Throughput (`N=1`)** | 20.4 tok/s | 24.0 tok/s | **25.3 – 27.3 tok/s** |
| **Speculative Decode Throughput** | ~42.0 tok/s | ~52.0 tok/s | **55.0 – 65.0 tok/s** |

> [!TIP]
> **Key Microarchitectural Takeaway**: Going from 8 cores (1 CCD) to 16 cores (2 CCDs) only increases single-token decoding speed by ~24% (20.4 $\rightarrow$ 25.3 tok/s) because **1 CCD of 8 Zen 5 cores already saturates ~82% of the dual-channel DDR5 bus**. However, during **Prefill (`N=2048`)**, the workload becomes **Compute-Bound** inside the L3 caches, where activating all 16 AVX-512 VNNI units with strict `OMP_PROC_BIND=close` delivers a **+52.4% prefill speedup (306.8 tok/s)**!

---

### 3.6. Optimization 6: Draftless Linear & Statistical Speculative Decoding (`RouteCrack`: No Small Neural Draft Model)

Traditional speculative decoding pairs a target LLM (e.g., 30B) with a smaller neural draft model (e.g., 0.5B–1.5B). **On CPU, small neural draft models fail catastrophically**:
1. Running a 1B draft model in `Q4_0` (~600 MB) for 5 autoregressive draft steps streams $5 \times 600\text{ MB} = 3.0\text{ GB}$ from DDR5, which takes **longer** ($40\text{ ms}$) than a single forward pass of the 30B-A3B target model ($1.8\text{ GB} \to 25\text{ ms}$)!
2. Alternating between draft weights and target weights completely flushes the 64 MB L3 cache on every speculative round.

To achieve speculative acceleration on CPU without a neural draft model, **RouteCrack** ([`speculative/cpp/rc_predictor.h`](speculative/cpp/rc_predictor.h), [`speculative/cpp/ngram-map.cpp`](speculative/cpp/ngram-map.cpp), [`speculative/cpp/rc_engine.cpp`](speculative/cpp/rc_engine.cpp)) was developed as a **Draftless Linear & Statistical Speculative Decoding Engine**.

#### 1. The CPU Speculative Break-Even Theorem & Mamba-2 Zero-Rollback Gating
When verifying a batch of $D$ drafted tokens in a single target forward pass ($N = D + 1$), the active MoE weights ($1.8\text{ GB}$) are fetched from DDR5 **only once**, converting memory-bound GEMV into register-tiled AVX-512 VNNI GEMM. Let $T$ be single-token latency, $B_{\text{cpu}}$ be the batch verification cost ratio ($B_{\text{cpu}} \approx 1.58$ measured on Zen 5 for $D=5$), and $O$ be drafter overhead ($O \approx 0.002\text{–}0.07\text{ ms}$). Net speedup $S$ is:
$$S = \frac{\mathbb{E}[\text{tokens/round}] \times T}{B_{\text{cpu}} \times T + O} = \frac{\left(1 + \sum_{k=1}^{D} p^k\right) T}{B_{\text{cpu}} \times T + O}$$
For $S > 1$, the single-step acceptance probability $p$ must satisfy:
$$p > B_{\text{cpu}} - 1 \implies \mathbf{p > 0.58 \quad (58\%\text{ Break-Even Confidence Gate})}$$
Furthermore, on hybrid **Mamba-2** models, any rejected token in a draft (`n_rollback > 0`) forces `llama-server` to restore `slot.spec_ckpt` and replay the accepted prefix on the next step (`slot.spec_is_replay = true`), whereas a 100%-accepted draft (`n_rollback == 0`) commits in a single pass with zero checkpoint overhead:
- **Exact Mamba-2 Recurrent State Checkpoint & Rollback Cost**: Unlike GQA KV cache layers where rollback is a zero-copy `n_past` pointer decrement, each of the 23 Mamba-2 layers maintains an in-place recurrent state tensor (`ssm_states` + `conv1d` rolling history, totaling **`~18.4 MB` per slot** across all 23 SSM layers in `Nemotron-3.5-30B-A3B`). Before verifying a speculative draft batch of $D$ tokens, `llama-server` snapshots this `18.4 MB` recurrent state into `slot.spec_ckpt` (`~0.28 ms` L3/DDR5 `memcpy`).
- **What Happens on the `12.5%` Rejection Steps (`n_rollback > 0`)**: If $k < D$ drafted tokens are accepted and token $k+1$ is rejected, `llama-server` copies the `18.4 MB` `slot.spec_ckpt` back into the active SSM state tensor (`~0.28 ms`) and sets `slot.spec_is_replay = true` so the $k$ accepted tokens + the newly sampled target token are re-advanced through the recurrent state on the next batch pass.
- **Zero-Rollback Certainty Gating + Extended Two-Zone Context (`16K Hot + 24K Prefix`)**: By enforcing progressive per-step certainty thresholds (`84%` at $d=0$, `92%` at $d=1$, `96%` at $d=2$) and scanning both a **16,384-token Hot Zone** (`inp_size - 16384 .. inp_size`, fitting in `64 KB` of L1/L2 cache and scanned in `< 8 µs`) and a **24,576-token Prefix Zone** (`0 .. 24576`, covering all 40 Claude Code tool schemas and project memory) in [`speculative/cpp/ngram-map.cpp`](speculative/cpp/ngram-map.cpp), the engine achieves **87.52% zero-rollback drafts** on general text/code and **`100.0%` draft acceptance (`367 / 367` accepted, `mean len = 5.08`, `40.04 tok/s` sustained / `44.86 tok/s` peak at `25,188` tokens of context)** during live in-context code refactoring!

##### Why Confidence Thresholds Cannot Be Lowered (`60/70/80`) on CPU Sparse MoE
Even on a pure GQA Transformer where KV rollback is free (`n_past` pointer decrement), lowering `RouteCrack` certainty thresholds hurts CPU Sparse MoE performance because **each drafted token in a Sparse MoE activates additional routed experts from the 128-expert pool**, forcing the CPU to fetch cold expert weights from DDR5 RAM (`+0.38x` single-token DRAM cost per drafted token). Evaluated across `77,456` held-out Nemotron-3.5 tokens (`351` independent contexts):

| `RouteCrack` Gate Profile (`d0 / d1 / d2`) | Drafted Tokens | Accepted Tokens | Token Precision | 0-Rollback Rate | Net Speedup (Pure GQA MoE) | Net Speedup (Hybrid Mamba-2 MoE) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Relaxed (`60 / 70 / 80`)** | 15,030 | 9,415 | `62.64%` *(37.4% wasted MoE reads)* | `66.76%` | `+3.85%` | **`-1.80%` (Net Loss!)** |
| **Aggressive (`70 / 80 / 88`)** | 10,879 | 8,001 | `73.55%` *(26.5% wasted MoE reads)* | `75.50%` | `+4.79%` | `+0.60%` |
| **Balanced (`78 / 88 / 94`)** | 7,817 | 6,464 | `82.69%` | `83.49%` | **`+4.45%` (Cascade alone)** | `+2.80%` |
| **Strict Production (`84 / 92 / 96`)** | 6,332 | 5,440 | **`85.91%`** | **`87.31%`** | `+3.89%` | **`+3.40%` (+Two-Zone = `1.45x–2.5x`)** |

#### 2. Linear Hidden-State & Hot-Token Logit Probe (`RCLogitProbe` & `RCOnlineProbe`)
Empirical cryptanalysis of token distributions across software engineering and kernel research corpora reveals that **the top 48–200 "hot tokens" account for 33%–68% of all generated tokens**, and **37%–72% of all output tokens are statistically predetermined** by local context and linear hidden-state projections.

Instead of running a small neural model, the engine exploits a fundamental mathematical property of the target model's output layer:
$$\text{logit}[\text{hot}_i] = W_{\text{out}}[\text{hot}_i] \cdot h_t$$
**The target model's own logits for the $K$ hot tokens ARE already a $K$-dimensional linear projection of the last hidden state $h_t$, computed for free at every step without requiring `embeddings=true`!**

Three complementary linear & embedding probes are implemented in [`speculative/cpp/rc_predictor.h`](speculative/cpp/rc_predictor.h) and [`speculative/tools/`](speculative/tools/):
- **Hidden-State Linear Probe (`probe_predict` + `llama_model_get_tok_embd`)**: Projects $h_t \in \mathbb{R}^{n_{\text{embd}}}$ via a learned linear matrix $W \in \mathbb{R}^{K \times n_{\text{embd}}} + b$ ([`train_linear_probe.py`](speculative/tools/train_linear_probe.py)), achieving **58.2%–84.7% accuracy** on hot-token transitions.
- **Zero-Overhead Hot-Logit Linear Probe (`RCLogitProbe`)**: Takes the $K=200$ hot-token logits directly from `llama_get_logits_ith()` and computes $\arg\max(W_{\text{logit}} \cdot \mathbf{\ell}_{\text{hot}} + b)$ ([`train_logit_probe.py`](speculative/tools/train_logit_probe.py), [`rc_probe_extract_logits.cpp`](speculative/cpp/rc_probe_extract_logits.cpp)).
- **Online Self-Learning Logit Probe (`RCOnlineProbe`)**: Discovers the session's top $K=48$ hot tokens on the fly during the first 200 tokens, accumulates running class centroids over hot-token logits, and periodically refines $W \in \mathbb{R}^{48 \times 48}$ via 20-epoch in-memory mini-SGD (`48 × 48 = 2,304` float multiply-adds, executing in **< 1 microsecond**!).

#### 3. The 6-Engine Zero-FLOP Statistical Cascade & BFS Tree Verifier
Alongside the Linear Probe, `RCPredictor` combines 5 L3-resident statistical predictors executing in **0.002 ms per call**:

| Predictor Tier | Context Window | Mechanism | In-Domain Accuracy | Coverage | Lookup Latency |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **1. Online Arena Trie (`rc_trie_v2.h`)** | Up to 18 tokens | 4M-node arena + $O(1)$ child map + LRU eviction | **75% – 98.4%** *(warm)* | Dynamic | $< 0.005\text{ ms}$ |
| **2. 8-Level FNV-64 Hash Cascade** | $k = 10, 8, 6, 5, 4, 3, 2, 1$ | Contiguous binary search + Laplace confidence gate | **58% – 87.5%** | ~87% cumulative | $< 0.01\text{ ms}$ |
| **3. PPM Blending (`RCPPM`)** | $k = 2..6$ | $2^k$-weighted multi-order blending | **62% – 79%** | ~65% | $< 0.01\text{ ms}$ |
| **4. Non-Adjacent Skip-Gram** | $(t_{-3}, t_{-1}) \to t_0$ | Captures C/Python syntax, brackets & JSON fields | **~40%** | ~5% | $< 0.005\text{ ms}$ |
| **5. Macro & Hot-Token Rules** | $1..6 \to 1..15$ tokens | 300 deterministic hot rules + 11,382 macro chains | **> 95%** | ~12% | $< 0.005\text{ ms}$ |
| **6. Linear / Online Logit Probe** | Current step $\mathbf{\ell}_{\text{hot}}, h_t$ | Linear projection $W \cdot \mathbf{\ell}_{\text{hot}} + b$ (48–200 hot classes) | **58.2% – 85.5%** | ~51% (hot tokens) | $< 0.002\text{ ms}$ |
| **7. `Stockfish-PVS v2` (`rc_stockfish.h`)** | $k = 5, 4, 3$ + $D=7$ PVS | `192 KB` L2-resident Zobrist TT (`tt5/tt4/tt3`) + Refutation Filter + History Gravity + Singular Horizon Extension (`M=7`) | **86.1% – 96.4%** *(live)* | Orthogonal Live Session | $< 0.005\text{ ms}$ |

#### 4. `Stockfish-PVS v2` Zobrist Transposition Tables & Four Enabled `RouteCrack` Techniques (`M=7`)

> **Full Reference:** See **[`speculative/ROUTECRACK_TECHNIQUES.md`](speculative/ROUTECRACK_TECHNIQUES.md)** for the complete catalog of **96+ studied `RouteCrack` techniques**, negative ablations, and derivations.

Because every drafted token in a Sparse MoE (`128` experts, `top-4..6` active) activates cold expert weights from DDR5 RAM (`~0.30x` single-token latency cost per drafted token) and every rejected draft triggers an `18.4 MB` Mamba-2 recurrent state rollback (`slot.spec_ckpt`), the net wall-clock gain of a speculative drafter is governed by:
$$\text{WallGain} = A - 0.30 \times D = 0.70 \times A - 0.30 \times W_{\text{wasted}}$$
where $D$ is total drafted tokens, $A$ is accepted tokens, and $W_{\text{wasted}} = D - A$. Any single wasted draft token costs `-0.30` in DRAM bandwidth, so a speculative technique only increases real wall-clock `tok/s` if its **marginal precision exceeds `42.8%`** (or **`>75%`** when accounting for Mamba-2 state rollback overhead).

During the `RouteCrack` research campaign (`96+` techniques evaluated across `77,456` held-out Nemotron-3.5 tokens), several candidate predictors (`Online Session Trie`, `Top-4 Cascade Alternatives`, `Macro Codebook`, `D > 4 Horizon Extension`, `PPM/Skipgram Ensemble Voting`) underperformed when gated solely by static pre-computed confidence because static predictors trained on the same corpus make **correlated errors** (`17%–48%` precision on out-of-distribution tokens).

Integrating **`StockfishDrafter`** ([`speculative/cpp/rc_stockfish.h`](speculative/cpp/rc_stockfish.h), `192 KB` L2-resident working set: `3 × 64 KB` Zobrist Transposition Tables `tt5/tt4/tt3` storing `key32`, `best_move`, `refuted_move`, `history`, `wins`, `total` + 1-ply quiescence lookahead) provided an **orthogonal, zero-allocation live-session filter** that enabled **4 dormant `RouteCrack` techniques** in [`speculative/cpp/ngram-map.cpp`](speculative/cpp/ngram-map.cpp):

1. **Technique #1: Online Session Trie Rescue (`rc_trie_v2.h` + `Stockfish-PVS` Gate)**:
   - When the static 8-level FNV-64 Hash Cascade misses or has low confidence (`best_conf < min_c`) on novel session identifiers, variable names, or user file paths, `OnlineTrieV2` (`4M`-node arena) is queried (`ot_cnt >= 2`, `ot_conf >= 0.78`) and **cross-validated against the Stockfish Zobrist TT (`sf_has_cand`)** (or accepted directly on high-support session hits `ot_cnt >= 4 && ot_conf >= 0.90`).
   - **Marginal Precision**: **`92.19%` (`+59` accepted tokens, only `5` wasted)**.
2. **Technique #2: Top-4 Cascade Disambiguation via Orthogonal Stockfish Zobrist TT**:
   - Each entry in `hc_top4_k*.bin` stores the **Top-4 candidates (`tok[0..3]`, `prob[0..3]`)**. Previously, `tok[1..3]` sat unused because switching away from `tok[0]` lowered static confidence. Now, when `tok[0]` falls in the uncertain band (`0.55 <= c0 < min_c`), `Stockfish-PVS` inspects `tok[1..3]`: if an alternative `alt_t` has a strong live-session Zobrist TT match (`alt_sf >= 640`, exact `tt5/tt4` hit) that strictly dominates `tok[0]` (`alt_sf > sf_t0 + 250`), `Stockfish-PVS` promotes `alt_t` and rescues the draft step.
3. **Techniques #5 & #89: 11,382-Entry Multi-Token Macro Codebook (`macro_codebook.bin`)**:
   - Matches 2–6 token context suffixes against `11,382` pre-extracted structural chains (`1..15` tokens long) with `>= 90%` empirical precision (`conf = 0.93`). When a macro fires cleanly at $d=0$, `used_macro = true` enables **Singular Horizon Extension** up to $D=7$.
   - **Marginal Precision**: **`91.81% -> 96.44%` (`+92` accepted tokens, only `8` wasted)**.
4. **Techniques #17 & #73: Singular Horizon Extension (`--spec-ngram-simple-size-m 7`) & Consensus Integrity Fix**:
   - Extending the draft horizon beyond $D=4$ unconditionally drops precision to `41%`. Instead, inspired by **Stockfish Singular Extensions**, `ngram-map.cpp` extends the draft horizon to **$D=5..7$ (`M=7`)** *only* when the beam is "singular": either backed by a verified **2-hit In-Context trajectory** (`true_consensus_hits == d`), a **Macro Codebook chain** (`used_macro`), or a **Singular Cascade + Stockfish TT lock** (`best_conf >= 0.95 && sf_best >= 600`).
   - **Consensus Integrity Fix**: Crucially, `true_consensus_hits` is incremented *exclusively* on genuine `ctx_two_hit` steps (preventing single-hit `16K Hot / 24K Prefix` steps rescued by `RouteCrack` from masquerading as 2-hit trajectories and bypassing the `d >= 3` gate).
   - **Marginal Precision at $D=5..7$**: **`98.18%` (`M=6`) to `98.74%` (`M=7`: `+78` accepted tokens, `1` wasted, `-7` rollbacks)**.

##### Held-Out Benchmark Ablation (`77,456` Nemotron-3.5 Tokens, `351` Contexts: `RouteCrack` Tier Subset in [`speculative/cpp/test_synergy.cpp`](speculative/cpp/test_synergy.cpp))

| Speculative Engine Configuration (`RouteCrack` Standalone Tier) | Drafted ($D$) | Accepted ($A$) | Wasted ($W$) | Token Precision | 0-Rollback Steps | Mamba-2 Rollbacks | **CPU-MoE `WallGain`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. `RouteCrack` Baseline (`M=5`, Static Cascade)** | 6,332 | 5,440 | 892 | `85.91%` | `87.31%` | 482 | `+3,540.4` |
| **2. `+ Stockfish-PVS v1` (`M=5`, Zobrist TT + PVS)** | 6,329 | 5,459 | 870 | `86.25%` *(+0.34%)* | `87.84%` *(+0.53%)* | 461 *(-21)* | `+3,560.3` *(+19.9)* |
| **3. `+ Stockfish-PVS v2 Sweet Spot` (`M=7`, +Trie +Top4 +Macro +Singular)** | **6,555** | **5,663** | **892** | **`86.39%` *(+0.48%)* ** | **`88.35%` *(+1.04%)* ** | **450 *(-32)* ** | **`+3,696.5` *(+156.1)* ** |

> [!IMPORTANT]
> **Marginal Result**: `Stockfish-PVS v2 (M=7)` yields `+223` additional accepted tokens (`5,440 -> 5,663` on the `RouteCrack` tier; `9,453 -> 9,676` combined with Two-Zone matching in [`ROUTECRACK_TECHNIQUES.md` §4](speculative/ROUTECRACK_TECHNIQUES.md)) with zero additional wasted tokens (`892 -> 892`) and `-32` fewer Mamba-2 recurrent state rollbacks (`482 -> 450`).

##### Live Production 5-Stage Telemetry (`AMD Ryzen 9 9955HX`, `22.2K -> 27.7K` Context)

| Stage & Workload (`Nemotron-3.5-30B-A3B-Q4_0`, `0 GPUs`) | Active Context | `M=5` Speed (`Avg / Peak`) | **`Stockfish-PVS v2 (M=7)` Speed (`Avg / Peak`)** | Draft Acceptance (`Acc / Drafted`) | Mean Spec Length (`tok/step`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Stage 1A: Warm TTFT + `<tool_call>` `Read` (`50` tok)** | `22,299` tok | `30.84 tok/s` (`2.60 s`) | **`34.52 tok/s` (`2.45 s` wall)** | **`83.33%`** (`35 / 42`) | **`4.18` tok/step** |
| **Stage 1B: Prefill `harp_cache.py` (`3,089` tok) + `500` tok Code** | `25,388` tok | `40.91 / 45.43 tok/s` (`12.22 s`) | **`48.39 tok/s` avg / `60.40 tok/s` peak (`10.33 s`)** | **`96.39%`** (`401 / 416`) | **`6.90` tok/step** *(up from 5.47)* |
| **Stage 2A: Thread-Safe Refactoring (`400` tok Mixed Code)** | `26,419` tok | `27.80 / 41.20 tok/s` | **`28.61 tok/s` avg / `48.47 tok/s` peak** | **`86.10%`** (`223 / 259`) | **`4.66` tok/step** |
| **Stage 2B: From-Scratch Concurrent Stress Test (`350` tok)** | `26,431` tok | `18.61 / 21.84 tok/s` | **`18.66 tok/s` avg / `21.89 tok/s` peak** | `56.38%` (`53 / 94`) | `2.33` tok/step |
| **Stage 3: Architectural & Security Audit in Italian (`350` tok)** | `26,959` tok | `18.58 / 20.50 tok/s` (`80.6%` acc) | **`18.76 tok/s` avg / `20.78 tok/s` peak** | **`85.00%`** (`34 / 40`) *(up from 67.4%)* | **`2.48` tok/step** |
| **Multi-Turn Live `Claude Code` Session (`4,096` tok Turn 3)** | `27,713` tok | `19.00 / 30.87 tok/s` (`59.1%` acc) | **`20.68 tok/s` avg / `39.28 tok/s` peak (`-17.5 s`)** | **`67.98%`** (`1,055 / 1,552`) | **`2.68` tok/step** |

---

### 3.7. Optimization 7: Entropy-Guided Asymmetric KV Quantization (EAKV) & Virtual Positional Indexing (VPI)

Uniformly quantizing all KV cache tokens in dense or hybrid models degrades precision on high-entropy tokens (such as hexadecimal memory offsets `0x65EB60` or pointer arithmetic), whereas keeping all tokens in `FP16` wastes DRAM bandwidth on repetitive syntax.

In [`kv_cache/eakv_quantizer.py`](kv_cache/eakv_quantizer.py) and [`kv_cache/llama_kv_cell_rc.h`](kv_cache/llama_kv_cell_rc.h), the RouteCrack FNV-64 hash cascade confidence serves as a **zero-FLOP token entropy classifier**:
- **Mode 0: Low-Entropy Syntactic Boilerplate ($H < 0.25$, 37%–72% of tokens)**: Language keywords, JSON tool schemas, structural brackets, and indentation are quantized to **`Q4_0`** (or collapsed into fused structural centroids).
- **Mode 1: High-Entropy Semantic Anchors ($H \ge 0.25$, 28%–63% of tokens)**: Hexadecimal offsets, register names, branching conditions, and cryptographic constants are retained in full **`FP16`** precision.
- **2-Token Lookahead Guard Band**: Whenever the predictor confidence drops below the $0.58$ break-even threshold (signaling a transition from boilerplate like `unsigned long dtor_offset = ` into a high-entropy literal `0x65EB60`), the **last 2 tokens preceding the boundary are automatically promoted to `FP16`**, preventing attention bleeding at semantic boundaries.
- **Virtual Positional Indexing (VPI)**: Each cell in `llama_kv_cell_rc` stores its true original coordinate `uint32_t pos` ($m_j$), ensuring Rotary Position Embeddings ($\mathbf{R}_{\Theta, m_j}$) preserve exact relative distances $\Delta m = m_i - m_j$ with **zero phase drift** (`0.993645` mean attention cosine similarity and `1.2e-7` MSE while cutting KV DRAM traffic by **58.04%**).

---

### 3.8. Optimization 8: Zero-Prefill Agentic Loops (`HARP-Cache`, `--cache-reuse 256`, Slot 0 Disk Restore & SSE Gateway)

In multi-turn software engineering and vulnerability research sessions, two structural properties hold:
1. **Massive Prefix Redundancy**: A 24,000-token turn typically contains ~22,200 tokens of immutable system instructions, project memory (`CLAUDE.md`), and tool schemas (40 tools), plus only ~35–200 new user delta tokens.
2. **Client Idle Timeouts**: Agentic CLI clients enforce strict socket inactivity timeouts and require normalized streaming tool/thinking blocks.

A four-layer zero-prefill pipeline ([`kv_cache/harp_cache.py`](kv_cache/harp_cache.py), [`gateway/sse_gateway.py`](gateway/sse_gateway.py), [`scripts/prewarm_agent_prefix.py`](scripts/prewarm_agent_prefix.py)) addresses both bottlenecks:
1. **HARP-Cache (Hash-Addressed Radix Page Sharing in `/dev/shm`)**: [`kv_cache/harp_cache.py`](kv_cache/harp_cache.py) computes rolling 64-bit FNV-1a hashes over 32-token blocks at **3,927,768 tokens/second** ($<0.00025\text{ }\mu\text{s/token}$) and indexes them in a **Prefix Radix Tree (`self.radix_root`) + content-addressable hash table (`self.hash_to_page`)** backed by a bounded `/dev/shm` arena with **true LRU eviction (`last_accessed`) and physical `page_id` free-list reuse**, reducing Longest-Common-Prefix (LCP) lookup latency on 3,840-token headers from **15.36 seconds to 1.04 ms (14,746x speedup)**. Architectural boundary: `harp_cache.py` serves as the gateway-side prefix tracker, telemetry accounting engine, and standalone algorithmic reference, while physical Mamba-2 + GQA tensor persistence is handled natively in C++ by `llama-server --slot-save-path /dev/shm`.
2. **Instant Slot 0 Disk Snapshot Restore (`18.9 ms`) & Automatic Slot-0 Guard (`_ensure_slot0_restored`)**: [`scripts/prewarm_agent_prefix.py`](scripts/prewarm_agent_prefix.py) persists the evaluated `22,237`-token (40-tool) KV + Mamba-2 recurrent checkpoint (`85 MB`, `claude_40tools_slot0.bin`) on disk (`./workspace/cache/`) and restores it into `/dev/shm` via `POST /slots/0?action=restore` in **18.9 ms** on service restart. Furthermore, [`gateway/sse_gateway.py`](gateway/sse_gateway.py) (`_ensure_slot0_restored`) inspects `/slots` before forwarding any 40-tool request: if Slot 0 is cold or was evicted (`n_prompt_tokens < 10000`), it automatically re-copies `claude_40tools_slot0.bin` into `/dev/shm` (if needed) and triggers `POST /slots/0?action=restore` in **18.9 ms**, guaranteeing zero cold prefill.
3. **KV Shifting & Bit-Exact Prefix Pre-Warming (`--cache-reuse 256`)**: Enables internal KV chunk shifting across turns, cutting warm multi-turn TTFT at 25K+ context from 148–546 seconds to **0.29–0.49 seconds**.
4. **Agentic SSE Gateway (`sse_gateway.py`)**: Provides real-time SSE `ThinkBlockFilter` state-machine normalization (separating `<think>` reasoning deltas from `<tool_call>` invocations), strips volatile per-turn CLI reminders that would invalidate Mamba-2 checkpoints, emits 10-second `event: ping` heartbeats, and intercepts non-streaming background probes in `0 ms` without touching Slot 0.

---

### 3.9. Optimization 9: Norm-Preserving Dynamic MoE Top-K Pruning (`LLAMA_MOE_TOP_K=4`: `8` / `6+1s` -> `4` Routed Experts)

Inspecting the binary GGUF metadata of modern 30B Sparse MoE models reveals a major hidden memory-bandwidth lever:
- **`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf` (`nemotron_h_moe`)**:
  - `expert_count = 128`
  - `expert_used_count = 6` routed experts per token (`expert_feed_forward_length = 1856`)
  - `expert_shared_count = 1` shared expert (`expert_shared_feed_forward_length = 3712`, which is **2x the width** of a routed expert: meaning `6` routed + `2` shared-equivalent = **8 expert-units active per token** by default!)
  - Crucially, the GGUF header sets **`expert_weights_norm = True`** and **`expert_weights_scale = 2.5`**.
- **`Qwen3-30B-A3B-Q4_K_M.gguf` (`qwen3moe`)**:
  - `expert_count = 128`, `expert_used_count = 8` routed experts per token.
  - Although the GGUF converter omits a `qwen3moe.expert_weights_norm` metadata key, **`llama.cpp` hardcodes `norm_w = true` (`LLM_FFN_SILU, true`) directly inside `src/models/qwen3moe.cpp:144` (`build_moe_ffn`)** (as well as `qwen35moe.cpp:514`, `granite.cpp:277`, `kimi-linear.cpp:508`, and `mellum.cpp:186`)!

By hooking `hparams.n_expert_used` in `src/llama-model.cpp` via `LLAMA_MOE_TOP_K=4` ([`patches/llama-modchip-v4.2.0.patch`](patches/llama-modchip-v4.2.0.patch)):
1. **33.3% to 50.0% Reduction in Routed MoE DRAM Traffic**:
   - On **Nemotron 3.5 30B-A3B**, active routed experts drop from `6 -> 4` (total effective expert-units drop from `8 -> 6`), cutting per-token DDR5 weight streaming from `~2.45 GB/token` down to **`1.88 GB/token` (`-33.3%` routed MoE bandwidth)**.
   - On **Qwen3-30B-A3B**, active routed experts drop from `8 -> 4` (`-50.0%` routed MoE bandwidth).
2. **Automatic L1/L2 Gate Renormalization in `llama.cpp` (`build_moe_ffn` with `norm_w = true`)**:
   - On **both `Nemotron-3.5-30B-A3B` (`expert_weights_norm = True`, `scale = 2.5`) and `Qwen3-30B-A3B` / `Qwen3.5-MoE` (`norm_w = true` hardcoded in `qwen3moe.cpp:144`, `scale = 1.0`)**, `llama.cpp` (`build_moe_ffn` in `src/llama-graph.cpp:1221`) explicitly divides the surviving top-$K$ weights by their sum before scaling (`weights = ggml_div(ctx0, weights, weights_sum)`):
     $$\tilde{g}_i = \gamma \cdot \frac{g_i}{\sum_{j \in \text{Top-}K} g_j}, \quad y_{\text{MoE}} = E_{\text{shared}}(x) + \sum_{i \in \text{Top-}4} \tilde{g}_i \cdot E_i(x)$$
     When `LLAMA_MOE_TOP_K=4` selects the top 4 routed experts (which already capture `>86%` of the router probability mass) and `llama.cpp` renormalizes $\sum_{j=1}^{4} \tilde{g}_j = \gamma$, the L1/L2 norm of the MoE layer output is **mathematically preserved**, as verified across our 4-case Linux Kernel auditing suite on Nemotron 3.5 (`9.55/10` standalone) and live C code generation + `llama-bench` on Qwen3-30B-A3B (**`+38.5%` decode speedup**, `25.12 -> 34.80 tok/s`, with identical greedy C struct/mutex synthesis). Only aggressive pruning down to `LLAMA_MOE_TOP_K=2` fails due to directional subspace collapse (see Section 5.1).

---

### 3.10. Optimization 10: Block-64 2-Level Hierarchical Non-Linear MoE Quantization (`Fractal-64` `3.75 bpw` & `MXFP4` `4.25 bpw`)

In `NVIDIA-Nemotron-3.5-Lightning-30B-A3B`, the 46 routed MoE expert tensors (`blk.*.ffn_up_exps.weight` and `blk.*.ffn_down_exps.weight`, `128` experts per layer) contain **26.77 billion parameters (`90.1%` of total model weights)**. However, their inner dimensions are `n_ff_exp = 1856` (`29 × 64`) and `n_embd = 2688` (`42 × 64`). Because neither `1856` nor `2688` is divisible by `QK_K = 256`, **all standard 256-element sub-4-bit K-quants and I-quants in `llama.cpp` (`Q3_K`, `IQ3_S`, `IQ3_XXS`) fail alignment and fall back to `Q4_0`**.

Furthermore, in the official `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf` (`17.60 GiB`), only the routed MoE experts are `Q4_0` (`4.50 bpw`), while 118 other tensors (`ssm_in`, `ssm_out`, `ffn_up_shexp`, `ffn_down_shexp`, `token_embd`) remain at `Q8_0` (`8.50 bpw`).

#### 1. What Builds on Known Quantization Literature vs. What Is New Here
- **Foundations from existing literature (`K-quants`, `QLoRA`, `NF4` / `IQ4_NL`)**: Two-level hierarchical block scaling (a floating-point super-block scale combined with integer sub-block scales) and non-uniform lookup tables decoded via `VPSHUFB` (`_mm256_shuffle_epi8`) are established techniques in `Q3_K`/`Q4_K` and `IQ4_NL`/`MXFP4`.
- **What is new in `Fractal-64` (`block_fractal_64`, `GGML_TYPE_FRACTAL_64 = 44`, `QK_FRACTAL_64 = 64`, `30 bytes` = `3.75 bpw`)**:
  1. **Breaking the `QK_K = 256` Geometry Trap via an `8×8` Micro-Block Hierarchy (`QK_FRACTAL_64 = 64`, 8 sub-blocks of 8 weights)**: By shrinking the super-block from `256` to `64` (dividing `1856` into `29` blocks and `2688` into `42` blocks with **zero fallback tensors**) and shrinking each sub-block to **8 weights** (`1` sub-scale every `8` weights vs every `16` or `32` weights in `Q3_K`/`MXFP4`), local outlier variance is captured at twice the spatial resolution.
  2. **Shifted Positive 4-Bit Sub-Scale Window (`mult[b] = 4 + sc[b] ∈ {4..19}`)**: Across 8 sub-blocks of 8 weights, the ratio between the largest and smallest 8-weight sub-block scale rarely drops below `4/19`, making raw 4-bit codes `{0..3}` dead codes. Shifting the 4-bit nibble `sc[b] ∈ {0..15}` to `mult[b] = 4 + sc[b] ∈ {4..19}` boosts sub-scale resolution by **`+31%`** at zero bit overhead.
  3. **Zero-Instruction Sub-Scale Multiplication Fused Inside `vpmaddwd` (`_mm256_madd_epi16(p01, vmult01)`)**: In standard `llama.cpp` AVX2 kernels (`MXFP4`, `Q4_0`), after `_mm256_maddubs_epi16` produces `16 × int16_t` pairwise products, `_mm256_madd_epi16(p01, ones)` multiplies by `1` merely to widen and sum pairs into `8 × int32_t`. Because an 8-weight sub-block maps to **4 consecutive `int16_t` lanes** after `maddubs`, we replace `ones` with `vmult01` (`{4..19}`), fusing sub-block rescaling and `int16 -> int32` horizontal accumulation into a single 1-cycle `vpmaddwd` instruction!
  4. **Interleaved Bit-Plane Unpacking + `_MM_HINT_NTA` Streaming**: The 64 upper bits (`qh[8]`) are interleaved across even/odd 8-byte halves so `_mm_unpacklo_epi64(qh_lo, _mm_srli_epi16(qh_lo, 1))` aligns all 64 3-bit indices for `_mm256_shuffle_epi8(lut256, idx)` (`lut = {-14, -8, -4, -1, +1, +4, +8, +14}`), while `_MM_HINT_NTA` bypasses the 64 MB L3 cache.

#### 2. Struct Layout (`ggml/src/ggml-common.h`) & SQNR on True `BF16` Nemotron Weights
```c
#define QK_FRACTAL_64 64
typedef struct {
    ggml_half d;          // master FP16 super-block scale (2 bytes)
    uint8_t   scales[4];  // 8 x 4-bit shifted sub-scales (low/high nibbles) for 8x8 sub-blocks, mult = (4 + s) in {4..19}
    uint8_t   qs[16];     // lower 2 bits for 64 3-bit non-linear indices
    uint8_t   qh[8];      // upper 1 bit for 64 3-bit non-linear indices
} block_fractal_64;       // GGML_TYPE_FRACTAL_64 = 44 (upstream GGML_TYPE_Q2_0 = 42 untouched)
static_assert(sizeof(block_fractal_64) == 30, "wrong fractal_64 block size/padding");
```
Measured on true unquantized `BF16` expert weights from `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16.gguf` (`58.84 GiB`):
- **`Q4_0` (`4.50 bpw`, block 32)**: `21.02 dB` SQNR
- **`MXFP4` (`4.25 bpw`, block 32)**: `18.51 dB` SQNR
- **`Fractal-64` (`3.75 bpw`, block 64 / `8×8` sub-blocks)**: **`17.78 dB` SQNR** (**`+1.53 dB` higher than `Q3_K` at `16.25 dB`** and **`+2.91 dB` higher than `IQ3_S` at `14.87 dB`**)

#### 3. Three-Way Live Hardware Verification (`benchmarks/eval_quality_and_tools.py`, AMD Zen 5)

Quantized directly from `BF16` (`Fractal-64-BF16`) or `Q4_0` (`Fractal-MXFP4`), keeping the 6 GQA attention layers (`attn_q`, `attn_k`, `attn_v`, `attn_output`), `ssm_out`, and `output.weight` at `Q8_0` (distributed pre-verified via `./install.sh --preset nemotron-fractal` / `nemotron-vq3` / `nemotron-maxq-16gb`; full report and raw JSON outputs in [`benchmarks/FRACTAL_MOE_QUALITY_GATE.md`](benchmarks/FRACTAL_MOE_QUALITY_GATE.md) and [`benchmarks/results/`](benchmarks/results/)):

| Metric / Suite | `Baseline-Q4_0` (Official GGUF) | `Fractal-MXFP4` (from `Q4_0`) | **`Fractal-64-BF16` (from `BF16` `58.84 GiB`)** | `Fractal-64-BF16` vs Baseline |
| :--- | :---: | :---: | :---: | :---: |
| **GGUF File Size on Disk** | `17.60 GiB` (`18,023 MiB`) | `15.95 GiB` (`16,328 MiB`) | **`14.36 GiB` (`14,698 MiB`)** | **`-3.24 GiB` (`-18.4%`)** |
| **1. Agentic Tool-Calling (`30` pts)** | `30.0 / 30.0` | `30.0 / 30.0` | **`30.0 / 30.0`** | `100.0%` parity |
| **2. Executable Code Gen (`30` pts)** | `30.0 / 30.0` | `30.0 / 30.0` | **`30.0 / 30.0`** | `100.0%` parity |
| **3. Long-Context Needle (`8.5K`) & Math (`20` pts)** | `20.0 / 20.0` | `20.0 / 20.0` | **`20.0 / 20.0`** | `100.0%` parity |
| **Quality & Tool-Use Subtotal (`80` pts)** | `80.0 / 80.0` | `80.0 / 80.0` | **`80.0 / 80.0`** | **`100.0%` parity (`100/100` Total)** |
| **Single-Turn Decode Throughput (`tok/s`)** | `19.54 tok/s` | **`26.08 tok/s`** | **`25.02 tok/s`** | **`+28.0%` (`+33.5%` on MXFP4)** |
| **Idle Resident RAM (`VmRSS`, 256K Context)** | `21.41 GiB` | `17.46 GiB` | **`15.40 GiB`** | **`-6.01 GiB` (`-28.1%` RAM saved)** |
| **Post-Benchmark Peak `VmRSS` (`256K` Context)** | `21.71 GiB` | `18.86 GiB` | **`17.27 GiB`** | **`-4.44 GiB` (`-20.5%` RAM saved)** |

---

### 3.11. Generalizing Across Models & CPUs: `llama_modchip.py` & Interleaved 3:1 SWA (`LLAMA_SWA_STRIDE=4`)

Not all optimizations are safe on every GGUF architecture. [`scripts/llama_modchip.py`](scripts/llama_modchip.py) inspects any `.gguf` binary header and the host Linux CPU/cache topology in `<5 ms`, classifies microarchitectural flags into safety tiers (`SAFE`, `AUTO-ADAPTIVE`, `EXPERIMENTAL`, `LOCKED`), and operates at two levels:
- **Startup & Graph-Construction Profile**: Injects load-time parameters (`LLAMA_MOE_TOP_K`, `--repack`, `MADV_HUGEPAGE`, deterministic per-CCD `taskset -c` core pinning, `-ctk q8_0 -ctv q4_0`).
- **Live Per-Forward-Pass Per-UID Shared-Memory Control (`/dev/shm/llama_modchip_<uid>.bin`)**: Writes a `0600` 48-byte POSIX shared-memory struct (`MODCHIP_SHM_PATH` / `$XDG_RUNTIME_DIR/llama_modchip.bin` / `/dev/shm/llama_modchip_<uid>.bin`, validated via `O_NOFOLLOW` + `fstat` UID/mode check) read on every forward/draft pass by `ggml-cpu/ops.cpp` and `common/ngram-map.cpp` (`attn_window`, `attn_sinks`, `swa_stride`, `l3_window`, `rc_enabled`, `rc_cert_d0/d1/d2`).

1. **Dynamic L3 Window Sizing (`LLAMA_KV_L3_WINDOW`)**:
   Reads `attention.head_count_kv`, `key_length`, and `value_length` from the GGUF header and sizes `LLAMA_KV_L3_WINDOW` so hot KV cells occupy $\le 25\%$ of detected L3 cache capacity:
   $$\text{LLAMA\_KV\_L3\_WINDOW} = \left\lfloor \frac{0.25 \times \text{L3\_Bytes}}{\text{KV\_Bytes\_Per\_Token}} \right\rfloor$$
2. **Exact Attention Default (`LLAMA_ATTN_WINDOW=0`) & Opt-In SWA Safety Lock (`LLAMA_SWA_STRIDE=4`)**:
   - By default (`LLAMA_ATTN_WINDOW=0`), `llama_modchip.py` preserves **exact full-context attention** on all architectures so verbatim long-range needle retrieval is never truncated.
   - When approximate Sliding Window Attention (`LLAMA_ATTN_WINDOW=4096`) is explicitly opted in: on **Hybrid SSM + Attention** models (`ssm_layers > 0`), `LLAMA_SWA_STRIDE=1` applies the window across the GQA layers while Mamba-2 maintains semantic continuity; on **Pure GQA Transformers** (`ssm_layers == 0`, e.g., `Qwen3-30B-A3B`, `Llama-3`), `llama_modchip.py` sets `LLAMA_SWA_STRIDE=4` so `ggml-cpu/ops.cpp` (`parse_tensor_layer_id(k)`) applies L3 SWA (`4096 + 16 sinks`) to **3 out of every 4 layers (`75%`)** while keeping **every 4th layer (`25%`), and any layer with an unrecognized tensor name (`lid < 0`), at full 256K global attention**.

#### Live Multi-Model Audit Across 6 GGUF Configurations (`scripts/llama_modchip.py --audit`)

| Model GGUF | Architecture & Layers | KV / Token (`Q8_0/Q4_0` EAKV) | Auto `L3_WINDOW` | Default Attention Policy | `RouteCrack` Gate | MoE `Top-K` Pruning |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Nemotron-3.5-30B-A3B-Fractal-64`** (`14.36 GiB`) | `nemotron_h_moe` (`23 SSM + 23 MoE + 6 GQA`) | **`2.44 KB/tok`** *(`1.73 KB` in `Q4/Q4`)* | `2048` (`4.88 MiB`) | `Exact 256K (window=0)` | `Strict (84/92/96)` | `Unpruned 6` *(opt-in `6 -> 4`)* |
| **`Nemotron-3.5-30B-A3B-Fractal-MXFP4`** (`15.95 GiB`) | `nemotron_h_moe` (`23 SSM + 23 MoE + 6 GQA`) | **`2.44 KB/tok`** *(`1.73 KB` in `Q4/Q4`)* | `2048` (`4.88 MiB`) | `Exact 256K (window=0)` | `Strict (84/92/96)` | `Unpruned 6` *(opt-in `6 -> 4`)* |
| **`Nemotron-3.5-30B-A3B-Q4_0`** (`17.60 GiB`) | `nemotron_h_moe` (`23 SSM + 23 MoE + 6 GQA`) | **`2.44 KB/tok`** *(`1.73 KB` in `Q4/Q4`)* | `2048` (`4.88 MiB`) | `Exact 256K (window=0)` | `Strict (84/92/96)` | `Unpruned 6` *(opt-in `6 -> 4`)* |
| **`Qwen3-30B-A3B-Q4_K_M`** (`17.28 GiB`) | `qwen3moe` (`0 SSM + 48 GQA`) | `39.00 KB/tok` *(`27.65 KB` in `Q4/Q4`)* | `384` (`14.62 MiB`) | `Exact (0) / 3:1 SWA (stride=4)` | `CPU-MoE (80/90/95)` | `8 -> 4 (norm=True)` |
| **`Nemotron-H-8B-Reasoning-128K`** (`4.6 GiB`) | `nemotron_h` (`48 SSM + 4 GQA`) | `6.50 KB/tok` | `2048` (`13.00 MiB`) | `Exact (window=0)` | `Strict (84/92/96)` | `LOCKED (Dense)` |
| **`Llama-3-Security-40L-Q8_0`** (`23.3 GiB`) | `llama` (`0 SSM + 40 GQA`) | `65.00 KB/tok` | `256` (`16.25 MiB`) | `Exact (0) / 3:1 SWA (stride=4)` | `Balanced (78/88/94)` | `LOCKED (Dense)` |

Measured directly on `Qwen3-30B-A3B-Q4_K_M` (`17.28 GiB`) on the `Ryzen 9 9955HX`, applying the `llama_modchip.py` profile (`LLAMA_MOE_TOP_K=4` `8->4` + `LLAMA_SWA_STRIDE=4` Interleaved 3:1 SWA + `LLAMA_KV_L3_WINDOW=384` + `-ctk q8_0 -ctv q4_0`) accelerates `pp512` prefill from **`209.04` to `224.05 tok/s` (`+7.2%`)** and boosts base non-speculative `tg64` decode from **`25.12` to `34.80 tok/s` (`+38.5%`)**!

---

### 3.12. Optimization 12: Fitting a `284.33B` Frontier MoE (`DeepSeek-V4-Flash`, `13.17B` Active) in `< 60 GiB` RAM at `256K` Context

Scaling CPU inference from a `30B` MoE (`3.0B` active) to **`DeepSeek-V4-Flash` (`284.33B` total parameters, `43` layers: `3` deterministic hash-routed + `40` learned-router: `256` routed experts + `1` shared expert per layer, `13.17B` active parameters, Multi-Head Latent Attention + Indexer Compressors)** targeting the **`64 GB` DDR5 CPU tier** (`~60.3–60.7 GiB` working set at `-c 32768`, needing `>= 61 GiB` free RAM for zero-refault bare-metal residency; completes cold-cache `60.0 GiB` cgroup without OOM/swap via `10.7–30.7 GiB`/run parent host page-cache-backed file reclaim in [`benchmarks/results/dsv4_64gb_cgroup60g_v311.json`](benchmarks/results/dsv4_64gb_cgroup60g_v311.json)) introduces three new physical walls:
1. **The `64 GiB` Physical RAM Cliff**: Even in Unsloth's aggressive `UD-IQ1_S` (`1.5625 bpw` bulk MoE), the 4-shard source `DeepSeek-V4-Flash` checkpoint occupies **`76.87 GiB` (`82.54 GB`)** on disk (`IQ2_XXS` is `~85+ GiB`), which our pipeline compacts into `3` GGUF shards totaling **`56.40–56.93 GiB`**, otherwise exceeding a `64 GiB` workstation before allocating a single byte of `256K` KV cache or compute buffers.
2. **The 256-Expert SwiGLU Degradation Wall**: Naive uncalibrated `IQ1_S` (`1.5625 bpw`) quantization across all 256 routed experts collapses SwiGLU gating accuracy because high-norm activation channels in $W_{\text{gate}}^{(e)} \odot W_{\text{up}}^{(e)}$ are quantized with uniform MSE weight.
3. **3D Multi-Head `wo_a` L1D Thrashing & MLA Sparse Gather Stalls**: DeepSeek-V4's 3D attention output projection (`wo_a`, `ne02 > 1`) overflows the `48 KB` Zen 5 L1D cache when tiled over `i01` (`TILE_I1 = 32`), and its sparse indexer attention mask (`csa_top_k_mask`) gathers non-contiguous historical latent rows from DDR5.

We solve all three walls in the unified [`patches/llama-modchip-v4.2.0.patch`](patches/llama-modchip-v4.2.0.patch) runtime (paired with donor-free `DeepSeek-V4-Flash-0731-MaxQ-v4` `57.99 GiB` 100% standard `ggml` calibration-optimized quantization, superseding historical `v2.4` transcoding):

#### 1. Donor-Free `MaxQ-v4` (`57.99 GiB`) & Sensitivity-Tiered MoE Compression
- **Donor-Free `MaxQ-v4` (`57.99 GiB`, 100% Standard `ggml` tensor types):** Quantizes all `1,362` tensors directly from `deepseek-ai/DeepSeek-V4-Flash-0731` with zero custom types (using `GGML_OP_ADD_ID` centroid bias support in `llama-modchip v3.1.1+` and calibration-optimized quantization), reaching `6.8592` 51-chunk (`6.8471` unseen 49-chunk) `wiki-alt.txt` PPL across CPU, Apple Metal, CUDA, and Vulkan via `llama-modchip`. *(Note: the historical `27.0 tok/s` Apple M5 Max measurement in [`apple-silicon/results/dsv4-m5max.md`](apple-silicon/results/dsv4-m5max.md) was collected on the earlier withdrawn `DeepSeek-V4-Fractal` `56.56 GiB` build, not `MaxQ-v4`.)*
- **Sensitivity-Tiered Routed Expert Allocation:** Boundary and high-sensitivity routing layers retain higher-precision allocations (`IQ2_XXS` / `IQ1_M`), while bulk interior routed expert tensors compress cleanly to `IQ1_S` (`1.5625 bpw`) without donor mixing.
- **Block-64 `Fractal-64` (`GGML_TYPE_FRACTAL_64 = 44`, `3.75 bpw`)**:
  Encodes `64` weights in `30 bytes` (`block_fractal_64`, `-55.9%` vs `Q8_0`), supporting both CPU SIMD and register-tiled Apple Metal GPU kernels without colliding with upstream `GGML_TYPE_Q2_0 = 42`.

#### 2. Single-Cycle AVX2/AVX-512 `ggml_vec_dot_fractal_64_q8_0` (`+55%` Speed) & 3D L1D Tiling (`wo_a`)
- **Single-Cycle Variable Bit-Shifts (`_mm256_sllv_epi32` / `_mm256_srlv_epi32`)**:
  In `ggml/src/ggml-cpu/quants.c`, unpacking the 64 upper bits (`qh[8]`) and 8×4-bit shifted sub-scales (`scales[4]`) previously used scalar byte extraction. We replace both with vectorized AVX2 variable shifts (`_mm256_sllv_epi32(vqh_bcast, vshift)` and `_mm256_srlv_epi32(_mm256_set1_epi32(sc32), _mm256_setr_epi32(0,4,8,12,16,20,24,28))`) and fuse sub-block rescaling (`mult ∈ {4..19}`) directly into `_mm256_madd_epi16(p01, vmult01)` (`vpmaddwd`), cutting 10M-block `dot_q2_0_q8_0` execution time from `86.5 ms` to **`55.8 ms` (`+55%` faster)**.
- **3D L1D Cache Tiling (`TILE_I0 = 64` in `ggml/src/ggml-cpu/ggml-cpu.c`)**:
  When `ne02 > 1` (3D multi-head tensors such as `attn_output_a` / `wo_a`), `src1` is re-read for every `i02` head slice. Tiling over `i00` (`TILE_I0 = 64`) instead of `i01` keeps the `[ne00, 64]` weight/activation tile inside the `48 KB` Zen 5 L1D cache across all 32 threads.

#### 3. MLA-Aware `HARPCache`, Sparse Top-K Lookahead Prefetching, & $O(1)$ `llama_kv_cache_dsv4` Speculative Rollback Fix
- **MLA Latent Detection & 8-Step Sparse Indexer Lookahead (`ggml/src/ggml-cpu/ops.cpp`)**:
  `HARPCache` automatically detects DeepSeek MLA compressed KV tensors (`ne11 == 576` K-pe/latent and `ne21 == 512` V-latent) with an auto-tuned `1024`-token hot L3 window (`LLAMA_KV_L3_WINDOW=1024`). Inside `ggml_compute_forward_flash_attn_ext_f16_one_chunk`, when `csa_top_k_mask` is active, the loop scans ahead to `ic_pf = i + 8` and issues `_mm_prefetch(k_data + ic_pf * nb11, _MM_HINT_T0)` and `_mm_prefetch(v_data + ic_pf * nb21, _MM_HINT_T0)` Whenever `csa_mask_col[ic_pf] > -INFINITY`, hiding non-contiguous DDR5 latency behind AVX-512 FMA compute.
- **Exact Speculative State-Plane Rollback (`src/llama-kv-cache-dsv4.cpp`)**:
  When speculative decoding rejects $R = \text{rollback} > 0$ tokens in the previous batch and drafts $D$ new tokens (`n_tokens > n_seq_tokens`), `dsv4_build_comp_plan` previously indexed `src_plane = (d - n_seq_tokens) * state_rows`, reading stale/overwritten snapshot planes and corrupting the recurrent compressor state (causing runaway babbling after speculative rejections), while `llama_kv_cache_dsv4::seq_rm` omitted trimming `kv_csa`, `kv_hca`, and `kv_lid`. Our patch restores exact plane indexing (`std::min(n_rs_seq, rollback + (d - n_seq_tokens)) * state_rows`) and synchronous sub-cache trimming, achieving **`94.5%` draft acceptance** (`9.67 tok/s` avg / `11.50–14.69 tok/s` peak) and **`32.6 ms` Slot 0 `/dev/shm` restore** (`2,940` prefix tokens via `MODCHIP_COMPACT_TOOLS=1`).

#### 4. `v2.4.0`–`v3.1.1` Kernel & Mathematical Co-Design: 4-Level Register (`ZMM` AVX-512BW) + L1D (`32 KB`) + L2 (`1 MB`) + L3 (`64 MB`) Whole-Model Prefill & Agentic KV-Cache Tiling (`44.36 tok/s`, `+77.1%`), `MQA8` FlashAttention, SVD of `wo_b * wo_a`, & $L_2$-Quadrature MoE Tail Pruning
1. **AVX-512 `vprorvq` (`_mm512_rorv_epi64`) `FRACTAL_64` (`type 44`) Dot-Product, In-Register AVX2 Fast Walsh-Hadamard Transform (`GGML_OP_HADAMARD`), & L1D/L2 Token-Affinity Hyper-Connections (`HC_PRE`/`HC_POST`)**:
   - Replaces scalar 64-bit `qh` extraction in `ggml_vec_dot_fractal_64_q8_0` (`ggml/src/ggml-cpu/quants.c`) with single-instruction AVX-512 variable 64-bit rotation (`_mm512_rorv_epi64`), accelerates the 512-point Fast Walsh-Hadamard Transform (`n = 512` across 396 calls/token in `ops.cpp`) by keeping all 9 butterfly stages (`s = 1..256`) inside AVX2 `YMM` registers, and maps Sinkhorn-20 `HC_PRE`/`HC_POST` (`hc = 4`) and `RMS_NORM` with identical token-to-core affinity (`it = ith + k * nth`), keeping each token's `16 KB` vector hot in the local core's `32 KB` L1D cache with zero cross-CCD Infinity Fabric snoops.
2. **4-Level Register (`ZMM` AVX-512BW) + L1D (`32 KB`) + L2 (`1 MB`) + L3 (`64 MB`) Multi-Column (`{8, 4, 3, 2}`) Prefill Tiling, AVX-512 `quantize_row_q8_K`, & Register-Stationary `MQA8` FlashAttention**:
   - Implements 512-bit **AVX-512BW Register-Stationary multi-column kernels (`_1x8`, `_1x4`, `_1x3`, `_1x2`, `1x1`)** across all quantized formats (`FRACTAL_64`, `VQ3_64`, `Q1_0`, `Q2_0`, `IQ1_S`, `IQ2_XXS` with a 7-instruction BMI2 `_pdep_u64` + SWAR XOR-parity 64-bit sign mask generator, `IQ1_M`, `Q5_K`, `Q6_K`), processing `64` weights per SIMD instruction and unpacking each weight superblock once in `ZMM` registers across up to `8` token columns simultaneously.
   - Outer L2 tiling (`blck_0_l2 = 128` weight rows = `64–276 KB` $\ll 1\text{ MB}$ L2) paired with inner L1D zero-remainder `{8, 4, 3, 2}` stepping (since every integer $M \ge 2$ decomposes into $\{8, 4, 3, 2\}$) eliminates `1x1` fallback across ragged 256-expert MoE buckets (`MUL_MAT_ID`), while a cache-line-aligned (`64 B`) dynamic atomic work queue balances all 256 experts across threads.
   - Vectorizes `quantize_row_q8_K` in AVX-512 (`16` `ZMM` registers + `_mm512_cvtepi32_epi8` + tree-reduced `bsums`), and introduces a **Register-Stationary AVX-512 `MQA8` FlashAttention kernel** (`ggml_compute_forward_flash_attn_ext_f16_one_chunk`) that converts each 16-element `FP16` K/V slice once in a `ZMM` register (`_mm512_cvtph_ps`) across 8 query heads simultaneously (**`2.0x` faster `FLASH_ATTN_EXT`: `415.13 ms -> 208.55 ms`**).
   - Eliminates full 4,551-node compute-graph rebuilds on non-compressor decode steps (`7` out of every `8` tokens) by tagging dummy `CSA/LID` compressor nodes with `flags |= 0x100` (`GGML_TENSOR_FLAG_DSV4_SKIP`), cutting pure single-token decode latency from `169.3 ms/tok` (`5.91 tok/s`) down to **`100.5–110.3 ms/tok` (`9.05–9.95 tok/s` unpruned `Top-6`, `10.12–10.74 tok/s` `Top-4 L2 + SwiGLU`)** and accelerating multi-turn warm prompt prefill & agentic turns from `24.70–25.05 tok/s` to **`43.16–44.36 tok/s` (`+77.1%`; `37.78–41.11 tok/s` cold `pp128`)**.
   - Adds an 8-slot thread-local `Q8_K`/`Q8_0` input activation cache (`s_q8_cache_buf`), reuses `MUL_MAT_ID` expert row-group mappings (`g_tls_mmid_ids_valid`) between `up_exps` and `gate_exps`, and elides internal threadpool barriers on shared-input projections (`nr0 < 4096`).
3. **Exact SVD Spectral Analysis of the Purely Linear `wo_b * wo_a` Chain (`31%` of Total DRAM Traffic = `991.6 MB/token`)**:
   - In `deepseek4.cpp`, `attn_output_a` (`[4096, 8192]`, `FRACTAL_64` / `Q4_K`) $\to$ `attn_output_b` (`[8192, 4096]`, `FRACTAL_64` / `Q4_K`) forms a purely linear product $\mathbf{M}_g = \mathbf{W}_{o,b}^{(g)} \mathbf{W}_{o,a}^{(g)}$ across 8 head-groups (`1024` inner rank per group) with **zero non-linearity, zero norm, and zero bias** in between.
   - Exact SVD across all 8 groups shows that truncating the inner rank from $r = 1024 \to 768$ (`-25%` DRAM = `-248 MB/token`, `-6.9 ms/tok`) captures **`99.64%` of Frobenius energy** and achieves **`0.998204` (`99.82%`) output cosine similarity** ($r = 640 \to 99.30\%$ cosine similarity, `-37.5%` DRAM; $r = 512 \to 97.97\%$ cosine similarity, `-50.0%` DRAM).
4. **Why MoE Tail Pruning Requires $L_2$-Quadrature Rescaling (Not Linear $L_1$ Rescaling)**:
   - Layers `0..2` (`dsv4_hash_layer_count = 3`) use deterministic token-ID hash tables (`ffn_gate_tid2eid`) with flat weights (`~0.25` each) and must remain at `6/6` experts.
   - Layers `3..42` (`40` learned-router layers) follow a steep power law where the 6th expert carries only `6%–9%` of the routed weight. Because the 6 expert output vectors $\mathbf{e}_1(\mathbf{x}), \dots, \mathbf{e}_6(\mathbf{x}) \in \mathbb{R}^{4096}$ are nearly orthogonal ($\langle \mathbf{e}_i, \mathbf{e}_j \rangle \approx 0$), their norms add in quadrature ($\|\sum w_i \mathbf{e}_i\|_2^2 \approx \sum w_i^2 \|\mathbf{e}_i\|_2^2$).
   - Rescaling kept experts linearly ($\alpha_{L_1} = \sum_{i=1}^6 w_i / \sum_{i=1}^k w_i \approx 1.23$) inflates the routed MoE branch relative to the unscaled dense shared expert (`ffn_out = moe_out + ffn_shexp`), whereas **$L_2$-quadrature rescaling** ($\alpha_{L_2} = \sqrt{\sum_{i=1}^6 w_i^2 / \sum_{i=1}^k w_i^2}$) preserves the exact variance entering `RMSNorm` and cuts KL-divergence by **`-58%`**:
     - **`Top-5` (`il >= 3`, $L_2$)**: **`9.68 tok/s` (`103.27 ms/tok`)**, **`0.99714` (`99.71%`) probability cosine similarity**, **`0.0042 nats` KL-divergence (`+0.42%` PPL)**, **`100%` Top-3 agreement**.
     - **`Top-4` (`il >= 3`, $L_2$)**: **`10.12 tok/s` (`98.84 ms/tok`)**, **`0.99587` (`99.59%`) probability cosine similarity**, **`0.0281 nats` KL-divergence (`+2.85%` PPL)**, **`100%` Top-3 agreement**.
     - Controlled at runtime with zero syscall overhead (`0.3 ns`) via explicit opt-in memory-mapped `$DSV4_MOE_CFG_PATH` (configured by `install.sh` / `modchip` inside a `0700` user-private directory `${XDG_RUNTIME_DIR:-./workspace/run}/modchip-$(id -u)/dsv4_moe_cfg.bin` with `0600` mode, `O_NOFOLLOW`, and UID verification on Linux/macOS, and `$LOCALAPPDATA\llama-modchip\dsv4_moe_cfg.bin` via `DSV4_MOE_CFG_PATH` on Windows `_WIN32`; never opens shared `/tmp` or `%TEMP%` paths when unset).

---

### 3.13. Optimization 13: `LUT-VQ3-64` (`GGML_TYPE_VQ3_64 = 45`, `24 B / 64 W = 3.00 bpw`) via AVX-512 VBMI `VPERMI2B`

Integrated into the unified [`patches/llama-modchip-v4.2.0.patch`](patches/llama-modchip-v4.2.0.patch) (`ggml/src/vq3_codebook.h`, [`benchmarks/QUALITY_GATE_VQ3_64.md`](benchmarks/QUALITY_GATE_VQ3_64.md)) at zero-collision slot `GGML_TYPE_VQ3_64 = 45` (preserving upstream `GGML_TYPE_F8_E4M3 = 43` untouched):

1. **Spherical 3D Vector Quantization (`block_vq3_64`, `24 bytes` per `64` weights)**:
   - Heavy-tailed MoE weights ($\kappa = 3.2–4.8$) concentrate inside the 3D $L_2$ sphere / $L_1$ cross-polytope rather than Cartesian cube corners. `LUT-VQ3-64` stores a `2-byte` `FP16` super-scale `d` plus `22 bytes` (`qs[22]`): the low 7 bits (`qs[k] & 0x7F`) pack `20 × 7-bit` 3D spherical Lloyd-Max indices (`k = 0..19`, stride-22 weight triples) and `2 × 6-bit` 2D tail indices (`k = 20..21`, placed in the lower/upper 64-centroid half of the 128-entry codebook to encode bits `22..23` of `s24`), while bit 7 (`qs[k] >> 7` for `k = 0..21`) packs bits `0..21` of `s24` (`8 × 3-bit` unsigned sub-scales, `mult = 2 + u_b ∈ {2..9}`, `24 B / 64 W = 3.00 bpw`).
   - On uncompressed `BF16` `blk.1.ffn_up_exps.weight`, `LUT-VQ3-64` reaches **`13.57 dB` SQNR (`97.78%` Cosine Similarity)**, `+3.42 dB` above scalar `Q2_K` (`10.15 dB`).
2. **Register-Resident AVX-512 VBMI `VPERMI2B` Decode**:
   - The 128-entry 3D `int8` codebook (`384 bytes`) stays in 6 ZMM registers across `_1x8`, `_1x4`, `_1x3`, `_1x2`, and `1x1` kernels, resolving 64 byte lookups per `_mm512_permutex2var_epi8` instruction with zero L1/L2 cache accesses (with unaligned `_mm512_loadu_si512` `.rdata` constant loads for Windows PE/COFF compatibility and AVX2/NEON/scalar fallbacks).
3. **Domain-Aware Hybrid Checkpoints (`100 / 100` Quality Gate)**:
   - **`NVIDIA-Nemotron-3.5-30B-A3B-VQ3-64` (`13.30 GiB`, types `44`/`45`)**: Scores **`100.0 / 100.0`** on [`benchmarks/eval_quality_and_tools.py`](benchmarks/eval_quality_and_tools.py) (`6.7614` blind `wiki-alt` PPL, `7.4400` `WikiText-2` PPL vs `6.9582` `BF16`, `-5.67 GiB` RAM vs `Q4_0`).
   - **`NVIDIA-Nemotron-3.5-30B-A3B-MaxQ-16GB` (`13.39 GiB`, 100% standard `ggml`)**: Donor-free universal alternative (`max_type = 42`, `0` custom types) verified at `VmHWM = 14.304 GiB <= 15.0 GiB` Cgroup v2 (`188.3 tok/s` `pp512`, `27.80 tok/s` refactor).

---

### 3.14. Optimization 14: `Qwen3.8-Flash-Next` (`MaxQ-64GB` & `MaxQ-32GB`), `subspace-compressed Q1_0` PLE, 8-`zmm` `GATED_DELTA_NET`, & Zero-Copy 3D MoE `--repack`

1. **`subspace-compressed Q1_0 (41)` Per-Layer Embedding Compression (`26.82 GiB -> 10.73 GiB`)**:
   - `Qwen3.8-Flash-Next` (`176.5B` total / `5B` active, `36` Gated DeltaNet + `12` GQA full-attention layers, `512` routed experts, `248K` vocab, `blk.48` NextN MTP) includes a `320,001,536`-row Per-Layer Embedding (`PLE`) table consuming `26.82 GiB` in standard `IQ4_NL`. Compressing PLE to `10.73 GiB` (`Q1_0 = 41`) reinvests `+16.09 GiB` into `512/512` unpruned experts, calibration-optimized `Q2_0 (42)`, and `blk.48` MTP (`3.4325` blind `wiki-alt` PPL vs `5.0916` coder-tuned `256/512`-pruned `IQ1_M` baseline, `-46.6%` KLD).
   - `MaxQ-32GB` (`24.98 GiB` Shard 1 + `10.73 GiB` lazy NVMe `mmap` Shard 2) uses `F32` `ffn_down_exps.bias` (`GGML_OP_ADD_ID` support in `llama-modchip v3.1.1+`), passing strict `28.5 GiB` Cgroup v2 (`MemorySwapMax = 0`, `VmHWM = 26.91–27.44 GiB`).
2. **512-Bit `Q1_0`/`Q2_0`/`MXFP4` SIMD Kernels, 8-`zmm` `GATED_DELTA_NET`, & Zero-Copy 3D MoE `--repack`**:
   - Fused 8-`zmm` FMA multi-threaded `GATED_DELTA_NET` removes inner barriers across all 36 linear-attention layers, while `ggml_cpu_get_q8_wdata` fixes upstream `q8_cache` / `params->wdata` aliasing and skips heap repacking on 3D MoE tensors (`ne[2] >= 64`), reducing `MaxQ-64GB` `RssAnon` `5.4×` (`9.81 GiB -> 1.81 GiB`, `KLD = 0.00000` vs `--no-repack`) and aligning `MADV_HUGEPAGE` inward to `2 MiB` boundaries so lazy PLE pages are never pre-faulted.

---

### 3.15. Optimization 15: `RouteCrack 2.0` (`--spec-type routecrack2`) & the `832 B` `L1 Micro-Arbiter` (`common/rc_arbiter_l1.h`)

Unifies **NextN MTP / `RCPredictor`**, **O(1) Two-Zone 40K Suffix Indexing** (`16K Hot + 24K Prefix` with sub-250 ns fast-path bypass skipping the `~15 ms` 248K MTP `lm_head`), and **`192 KB` Stockfish-PVS Zobrist TT + 28-bit Tagged Mode Refutation** (`JSON` / `Code` / `Prose`) under a cache-line-aligned `832 B` (`13` cache lines) `[10 -> 16 -> 1]` ClippedReLU SIMD Micro-Arbiter (`AVX-512` / `AVX2+FMA` / `ARM64 NEON` / scalar; cross-ISA bit-identical `NaN`/`±Inf` sanitization; 3 auto-selected hardware profiles: `kRC2DefaultArbiter`, `kRC2DraftlessArbiter`, `kRC2HeavyMoEDraftlessArbiter`). On 16 Zen 5 cores (`0 GPU`), `RouteCrack 2.0` achieves **`15.34 agg / 21.38 W1 (refactor) tok/s`** on Aligned `Qwen3.8-MaxQ-64GB` (`+77.0%` vs `N=1`, `+10.1%` vs `v3.0 draft-mtp`), **`7.79 agg / 12.31 W1 tok/s`** on `DeepSeek-V4 284B MaxQ-v4` (`+14.5%` vs `N=1`), and **`28.20 agg / 42.18 W1 tok/s`** on `Nemotron-30B` (`Fractal-MXFP4` ref; `+24.8%` vs `N=1`). See [`speculative/ROUTECRACK_TECHNIQUES.md`](speculative/ROUTECRACK_TECHNIQUES.md) and [`paper/llama-modchip-paper.pdf`](paper/llama-modchip-paper.pdf).

---

## 4. Anatomy of a Single Token: Where the Milliseconds Go

By profiling hardware performance counters (`perf stat -e dTLB-load-misses,L1-dcache-load-misses,instructions,cycles`) before and after the kernel & C++ interventions, every millisecond of single-token generation (`N=1`, non-speculative base step) can be accounted for:

```text
BEFORE OPTIMIZATIONS: 58.8 ms / token (17.0 tok/s base)
[██████████████████████████████████████████████████████████] 58.8 ms TOTAL
 ├─ [██████████████████████████] 26.0 ms (44%) : Raw DDR5 Memory Read (~1.8 GB @ 70 GB/s)
 ├─ [██████████████]             14.0 ms (24%) : L2 STLB Misses & 4-Level Page Table Walks (4KB pages)
 ├─ [███████████]                11.0 ms (19%) : Bit-Unpacking & AVX Shuffle Overhead (Unrepacked Q4_0)
 └─ [████████]                    7.8 ms (13%) : Mamba-2 SSM Scan + Dense Attention + OpenMP Migrations

AFTER OPTIMIZATIONS (w/ opt-in LLAMA_MOE_TOP_K=4): 39.5 ms / token (25.3 tok/s base | 50.5–65.0 tok/s w/ Draftless Speculation)
[███████████████████████████████████████                   ] 39.5 ms TOTAL (-32.8% Base Latency)
 ├─ [█████████████████████████]  25.2 ms (64%) : Raw DDR5 Streaming (At physical hardware bus limit!)
 ├─ [██████]                      6.5 ms (16%) : Direct AVX-512 VNNI 8x8 Tile Compute (VPDPBUSD)
 ├─ [█]                           0.8 ms ( 2%) : TLB Overhead (Eliminated by 9,300 2MB HugePages)
 └─ [███████]                     7.0 ms (18%) : Mamba-2 SSM Scan + 6-Layer L3 SWA + Pinned OpenMP
```

---

## 5. What Failed: Negative Results & Ablation Studies

In systems research, documenting **what failed** is just as valuable as documenting what worked. Below are four techniques evaluated and rejected based on empirical evidence.

### 5.1. Over-Pruning MoE Top-K Below 4 (`Top-6` -> `Top-4` Retains Structural Coherence, `Top-4` -> `Top-2` Collapses Covariance)
As shown in Section 3.9, pruning `hparams.n_expert_used` on `Nemotron-30B` from `6` routed experts (+ `1` double-width shared expert = `8` expert-units) down to **`4` routed experts (`LLAMA_MOE_TOP_K=4`)** preserves downstream tool/coding gate accuracy with a modest continuous KLD trade-off (`+0.0281 nats` at `Top-4 L2` on `DeepSeek-V4`) because the top 4 routed experts capture `>86%` of the router softmax mass and `expert_weights_norm = True` (`scale = 2.5`) renormalizes their weights.

However, pushing dynamic pruning one step further, down to **Top-2 (`LLAMA_MOE_TOP_K=2`)**, crosses a catastrophic cliff:
- **Speed Result**: Single-token latency dropped to ~31 ms (>32 tok/s base).
- **Quality Result (Catastrophic Failure)**: The model suffered **severe mode collapse and runaway generation**. On a simple one-line prompt, the model failed to emit the stop token (`</think>` or `<|im_end|>`) and entered an infinite degenerative loop, generating **3,365 tokens** of meandering reasoning fragments until killed.
- **Mathematical Root Cause**: While `expert_weights_norm = True` preserves the sum of the scalar gates ($\sum g_i = 2.5$), replacing a linear combination of 4–6 nearly orthogonal expert vectors $E_i(x)$ with only 2 vectors alters the **directional variance and covariance spectrum** of the FFN output entering the residual stream. Compounded across **52 layers**, the final RMSNorm receives an out-of-distribution activation vector, flattening the output softmax distribution and suppressing `<|im_end|>`.
- **Verdict**: **`LLAMA_MOE_TOP_K=4` is the physical sweet spot (`-33.3%` to `-50%` routed MoE bandwidth). Never truncate MoE `Top-K` to $\le 2$ without fine-tuning.**

### 5.2. Un-Gated Static Macro Codebooks on Out-Of-Distribution (OOD) Prompts ($D=8$)
- While a 124K-entry static macro codebook (drafting up to $D=8$ tokens aggressively without confidence gating) achieved `1.53x` speedup on in-distribution code templates, it degraded OOD throughput to **`0.71x–0.94x`** (slower than $D=0$ baseline) because the CPU batch verification penalty ($B_{\text{cpu}} = 1.58$) and Mamba-2 checkpoint rollback punish low-confidence multi-token drafts.
- **Verdict**: Enforce strict per-step certainty gating and prioritize **online session-adaptive learning** (`rc_trie_v2.h` + `RCOnlineProbe` + Two-Zone cross-validation) over un-gated static OOD tables.

### 5.3. AQLM (Additive Quantization for Language Models) on CPU
- **Why it works on GPUs**: AQLM achieves extreme 2-bit compression using multi-codebook vector quantization (LUTs), which GPUs decode efficiently via high-bandwidth texture/shared memory.
- **Why it fails on Zen 5 CPUs**: Reconstructing weights from codebooks requires non-contiguous gather instructions (`VGATHERDPS` / `VPSHUFB`). On Zen 5, `VGATHERDPS` serializes on L1d cache read ports, destroying AVX-512 pipeline throughput and running **3–4x slower** than contiguous `Q4_0` VNNI streaming.

### 5.4. Post-Training Ternary Quantization (`1.58-bit` / $\{-1, 0, +1\}$)
- While native **BitNet b1.58** models trained from scratch via Quantization-Aware Training (QAT) work well, applying post-training ternary quantization (`TQ1_0` / `TQ2_0`) to a pre-trained 30B MoE destroys router gate sensitivity and Mamba-2 state transition matrices $A, B, C$, collapsing coding and vulnerability-analysis accuracy.

---

## 6. Hardened Multi-Node CPU/Hybrid Cluster Architecture (`v4.2.0` / PR #84)

To pool RAM across 2 or more heterogeneous machines over standard **1 Gbps Ethernet** (or encrypted SSH tunnels) without offline model re-bundling, `llama-modchip` adds an additive C++ RPC hardening patch (`patches/modchip-rpc-cluster.patch`, rebased cleanly onto `llama.cpp @ 0e66caddc` / `b13449` alongside `patches/llama-modchip-v4.2.0.patch`) and Python orchestrator (`scripts/modchip_cluster.py`, `./modchip cluster`):

1. **Anchored Coordinator Pinning (`-sm layer`, default):** Pins `token_embd.weight`, `output_norm.weight`, `output.weight`, and generalized trailing `NextN/MTP` layers (`blk.<trunk_layers>..blk.<total_layers-1>`) locally on the coordinator CPU while distributing transformer trunk layers proportionally to worker RAM. This prevents raw `F32` vocabulary logits (`~512–970 KiB/tok`, or `4–6 MiB/pass` under speculation) from saturating a 1 Gbps link (`10x–60x` smaller wire payload on giant MoEs), keeps `SF1Bit-OCB` and `RouteCrack 2.0` local on the coordinator, and amortizes Gigabit LAN RTT across batched speculative verification passes (`< 0.3 ms/tok` effective overhead).
2. **Optional 2-Node Tensor Parallelism (`-sm tensor`):** Uses direct host-CPU `poll()`-driven full-duplex pairwise AllReduce with startup wire negotiation (`auto|f32|bf16|q8`, where `q8` packs symmetric `66 B / 64 floats` = `3.88x` fewer bytes with overflow/NaN-safe IEEE-754 FP16 scales) and strict contiguity/bounds verification.
3. **Fail-Closed RPC Security (`MODCHIP_RPC_AUTH_V1`):** Enforces non-loopback `0600` regular-file PSK checks (`O_NOFOLLOW | O_NONBLOCK` + `fstat`, RAII zeroing), domain-separated mutual HMAC-SHA256 handshakes (`rpc` vs `comm`) under a monotonic 5s Slowloris deadline, `SIGPIPE` immunity, and safe `GGML_OP_CUSTOM` blocking (`supports_op()` returns `0` with zeroed `op_params`; `graph_compute()` hard-rejects). Use **Mode A (`--ssh-workers`)** for full transport encryption on untrusted networks or **Mode B (`--workers` + `--token-file`)** for admission authentication on trusted switched LANs (or over WireGuard/Tailscale). Full guide: **[`docs/MULTI_NODE_CLUSTER.md`](docs/MULTI_NODE_CLUSTER.md)**.

---

## 7. Bounded 0-GPU CPU-RAM MoE Cache (`--moe-cache-cpu-mib`, `v4.2.0`)

When a Sparse MoE checkpoint on disk (such as `DeepSeek-V4.1-Flash-1214`, `763.2B` parameters, `213.45 GiB` across 9 shards, `40` layers, `384` routed experts with `6` active) exceeds workstation RAM by more than `3x`, naive `mmap` relies on the kernel page cache for eviction. Under Linux LRU page reclaim, one prompt prefill sweeps hundreds of cold experts into RAM, thrashing hot decode experts and driving `VmHWM` past `64 GiB` into OOM or swap death.

`llama-modchip v4.2.0` (`src/llama-moe-cache.{h,cpp}`, `src/llama-model.cpp`, `src/llama-graph.cpp`) introduces a dedicated **0-GPU CPU-RAM MoE Cache** (`--moe-cache-cpu-mib N` / `LLAMA_ARG_MOE_CACHE_CPU_MIB`):

1. **2 MiB-Aligned Anonymous Slot Bank + `O_DIRECT` Expert Streaming:** Allocates a fixed-cap anonymous RAM bank aligned to `2 MiB` with `MADV_HUGEPAGE` on Linux and immediately drops pre-mapped routed expert pages (`MADV_DONTNEED` + `POSIX_FADV_DONTNEED`). Cache misses read missing experts directly from NVMe with `O_DIRECT` into cache slots, avoiding OS page-cache double buffering.
2. **`classlru` Default Eviction & Per-Layer Prefill Release:** In CPU mode, eviction defaults to `classlru` (configurable via `LLAMA_MOE_CACHE_POLICY=classlru|tinylfu|lru`). Large prefill batches (`> 8` tokens, configurable via `LLAMA_MOE_CACHE_PREFILL_BYPASS`) bypass the hot decode slot bank so cold prefill experts never evict hot decode slots, and `build_prefill_release` / `flush_mmap_bypass` release each layer's faulted mmap expert pages immediately via `MADV_DONTNEED` after its `MUL_MAT_ID` completes.
3. **Selective Dense `CPU_REPACK` (`no_moe_repack = true`):** Always-active dense attention, norms, and shared-expert tensors stay repacked in RAM for AVX-512/AVX2 speed while routed MoE expert tensors stay un-repacked and disk-backed.
4. **Baked `SF1Bit` EOS/EOM Pinning, `96 MiB` Auto-OCB & Exact `DFlash`/`DSpark` Draft Head:** Pins `token_eos()`, `token_eot()`, `token_eom()`, `is_eog()`, and control tokens into Stage-2 exact scoring inside `patches/llama-modchip-v4.2.0.patch`, raises auto-OCB activation to `96 MiB` (keeping `DeepSeek-V4.1`'s 1-bit sign table exact and full-width), and bypasses `SF1Bit` screening on masked-diffusion `DFlash`/`DSpark` draft heads (`k_top = 0`) while keeping full `SF1Bit` speedup on the target LM head.
5. **Verified `DeepSeek-V4.1-Flash-1214` (`763.2B`, `213.45 GiB`) Results (`Ryzen 9 9955HX`, `0 GPU`, `0 B` Swap, [`JSON`](benchmarks/results/dsv41_763b_cpu_moe_cache_v42.json)):**
   - **Zero-RAM `RouteCrack 2.0` + `SF1Bit` (`56,000 MiB` cache):** **`5.87 tok/s`** warm `T3` (`6.88` peak, `3.53` cold `T1`, `10.18` 653-tok prefill), `94.30%` 3-turn / `95.51%` 5-turn hit rate, **`61.57 GiB`** peak `VmHWM` (`60.32 GiB` 3-turn), and `69.04 GiB` 3-turn NVMe read (`-27.1%` vs. `DSpark`).
   - **`DSpark` + Target `SF1Bit` (`46,000 MiB` cache):** **`6.44 tok/s`** warm `T3` (**`8.16 tok/s`** 3s peak, `54.0%` accept), **`59.08 GiB`** 3-turn peak `VmHWM` (`58.98 GiB` prefill), and `3/3` bit-exact `SHA-256` parity against exact `Q6_K` target decoding.

---

*Navigation: [Back to Overview & Quickstart (`README.md`)](README.md) · [Multi-Node Cluster (`docs/MULTI_NODE_CLUSTER.md`)](docs/MULTI_NODE_CLUSTER.md) · [Engineering FAQ & Xeon/EPYC Scaling (`FAQ.md`)](FAQ.md)*
