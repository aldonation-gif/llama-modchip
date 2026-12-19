# Benchmark Methodology, Arm Decompositions & Tier Scope

*Navigation: [Back to Overview (`../README.md`)](../README.md) · [Technical Architecture (`../ARCHITECTURE.md`)](../ARCHITECTURE.md) · [Engineering FAQ (`../FAQ.md`)](../FAQ.md) · [Quality Gate (`../benchmarks/QUALITY_GATE_VQ3_64.md`)](../benchmarks/QUALITY_GATE_VQ3_64.md) · [Release Notes (`../RELEASE_NOTES.md`)](../RELEASE_NOTES.md)*

---

## 1. Reference Testbed & Release Pinning

- **Hardware Platform:** Single **AMD Ryzen 9 9955HX** (`16` Zen 5 physical cores, `64 MiB` dual-CCD L3 cache, dual-channel DDR5-5600) inside a `74.0 GiB` RAM Linux container (`SwapTotal = 0`, `0 GPU` / `nvidia-smi` absent, Transparent HugePages `madvise`, `RC_TABLES_DIR=/nonexistent` on all non-Nemotron models).
- **Binary Provenance:** Core `MaxQ` quality evaluations, cold-cache Cgroup v2 runs, and `RouteCrack 2.0` four-workload comparisons were recorded on the pinned `v3.1.1` (`de32b268c` / `b12416`) binary. Releases `v3.2.0` through `v4.1.0` rebased onto `llama.cpp @ 017c3a785` (`b12981`), while `v4.2.0` rebases onto `llama.cpp @ 0e66caddc` (`b13449`) while keeping `MaxQ` checkpoints intact and adding the 0-GPU CPU-RAM MoE Cache (`--moe-cache-cpu-mib`), natively baked `SF1Bit` EOS/EOM pinning, `96 MiB` auto-OCB, and exact `DFlash`/`DSpark` draft heads.
- **Parameter Declarations:** Model labels report total parameter counts alongside active parameters where declared (`DeepSeek-V4.1-Flash-1214` `763.2B` 384/6 experts, `Qwen4-35B-A3B`, `Qwen3.8` `176.5B/5B`, `DeepSeek-V4` `284.3B/13.2B`, `Nemotron-120B` `120B/12B`, `Nemotron-30B` `30.2B/3.0B`, `Unlimited-SVG` `3.34B/0.5B`). `0 GPU` CPU claims apply strictly to those pure-CPU benchmark rows; Apple Metal, Vulkan, and CUDA hybrid results are reported separately.

---

## 2. Headline Speedup Decompositions & Lossiness Disclosures

All arms referenced below come directly from committed benchmark JSONs under [`benchmarks/results/`](../benchmarks/results/) and the corresponding release tables in [`RELEASE_NOTES.md`](../RELEASE_NOTES.md).

### A. `--sparse-relu2`, `Slim-V4`, & `--sf1bit-lmhead` (`Nemotron-24B REAP96`)

Raw artifact: [`benchmarks/results/v400_ddr5_weight_elimination.json`](../benchmarks/results/v400_ddr5_weight_elimination.json).

- **`+93.3%` (`33.73 tok/s`) on `Slim-V4` is a combined effect vs. the original stock GGUF, not sparse execution alone:**
  - Original untouched `14 GB` GGUF (`O1_ORIG_STOCK`): **`17.45 tok/s`** (`22.89s` wall)
  - Untouched GGUF + `--sparse-relu2 down` (`O2_ORIG_DOWN_Q4`): **`20.76 tok/s`** (`+19.0%`, `18.80s`)
  - Untouched GGUF + `--sparse-relu2 full` (`O3_ORIG_UP_DOWN_10`): **`22.37 tok/s`** (`+28.2%`, `17.70s`)
  - Untouched GGUF + `--sparse-relu2 full` + `--sf1bit-lmhead both` (`O4_ORIG_V400_A10`): **`25.47 tok/s`** (`+46.0%`, `16.08s`, `-29.8%` wall)
  - `Slim-V4` requant alone (`S1_SLIM_STOCK`): **`20.75 tok/s`** (`+18.9%`, `19.91s`)
  - `Slim-V4` + `--sparse-relu2 down` + `--sf1bit-lmhead both` (`S2_SLIM_DOWN_SF1`): **`30.27 tok/s`** (`+73.5%`, `13.60s`)
  - `Slim-V4` + `--sparse-relu2 full` + `--sf1bit-lmhead both` (`S3_SLIM_V400_A10`): **`33.73 tok/s`** (`+93.3%`, `12.55s`, `-45.2%` wall)
- **Lossiness & Logit Shortlist Scope:** No `Slim-V4` + `SF1Bit`-only arm was benchmarked separately. Full `--sparse-relu2` introduces small lossiness on `B=1` 131K-vocab evaluation (`PPL +0.715%` / `93.18%` Top-1 on the original GGUF; `PPL +1.363%` / `92.06%` Top-1 on `Slim-V4`). `--sf1bit-lmhead both` re-scores an exact top-256 shortlist (expanded to top-512 when L3-resident `SF1Bit-OCB` activates on large-hidden models such as `GLM-5.3-Flash`) and fills non-shortlist logits with `-1e30f`. Use `--sf1bit-lmhead mtp` whenever strict full-vocabulary target logits are required (grammars, logprobs, extreme tail sampling).

### B. `Smart-L3` `--nt-stream-max-b 1`, `SF1Bit-OCB`, & `MODCHIP_SLIM_TRUNK`

Raw artifacts: [`benchmarks/results/v400_ddr5_weight_elimination.json`](../benchmarks/results/v400_ddr5_weight_elimination.json) and [`benchmarks/results/v410_l3_ocb_slim_trunk.json`](../benchmarks/results/v410_l3_ocb_slim_trunk.json).

- **Draft horizon (`n_max`) vs. `Smart-L3` NTA at fixed `n_max=8`:** On `Qwen4-35B-A3B Q8-Smart` at fixed `n_max=8`, `Smart-L3` on vs. NTA off measures `25.95` vs. `25.84 wTG tok/s` (`+0.4%`) and `33.77` vs. `33.84` coding `tok/s` (`-0.2%`; wall `89.1s` vs. `89.5s`). The `+17.1%` coding speedup (`28.84 -> 33.77 tok/s`) comes primarily from widening `n_max` from `3` to `8`. On `GLM-5.3-Flash 194B`, the `-10.0s` wall improvement (`236.8s -> 226.8s`) compares `v4.0.0` `n_max=8` Smart-L3 against `v3.5.0`'s `n_max=5` legacy NTA baseline; at fixed `n_max=8`, the declared arms measure `230.3s` (old NTA), `230.0s` (NTA off), and `226.8s` (`Smart-L3`).
- **`v4.1.0` `SF1Bit-OCB` & Opt-In `MODCHIP_SLIM_TRUNK=1|2`:** Keeping weights untouched (`MODCHIP_SLIM_TRUNK=0`), L3-resident `SF1Bit-OCB` + page-cache release lifts `GLM-5.3` `5p` decode from `8.21` to `9.01 tok/s` (`+9.8%`) and `wTG` to `9.88 tok/s` while cutting major faults `-68.9%`. Opt-in `MODCHIP_SLIM_TRUNK=1` (`IQ4_NL` FFN slimming) is lossy (`-9.1%` wall `208.06s` combines `+6.1%` throughput `9.96 wTG` / `12.09` coding-JSON with shorter completions: `1,727` vs. `1,780` tokens); `MODCHIP_SLIM_TRUNK=2` (`Q5_K`) delivers `9.98 wTG` / `12.83 tok/s` W2 JSON (`7/7 PASS`, `1,892` tokens).

### C. `Inkling-2-Mini Monza-RS v3` Fusion A/B Scope

Raw artifact: [`benchmarks/results/inkling2_monza_v3_fuse_zen5_v321.json`](../benchmarks/results/inkling2_monza_v3_fuse_zen5_v321.json).

- The `+144.6%` prefill (`92.98 -> 227.43 pp512 tok/s`) and `+27.8%` decode (`10.40 -> 13.29 tg128 tok/s`; `13.87 tg128` / `+33.4%` at `-t 8` with `MODCHIP_PIN_CORES=1`) compare `MODCHIP_INK2_FUSE=1 MODCHIP_GEMM_TILE=1 LLAMA_NT_STREAM_MM=1` against `MODCHIP_INK2_FUSE=0 MODCHIP_GEMM_TILE=0 LLAMA_NT_STREAM_MM=0` **inside the same `llama-modchip` binary**, where the unfused arm still retains `1xK` `IQ4_NL` VNNI dot kernels. Upstream `llama.cpp b12604+` compatibility is a separate drop-in property, not the baseline for those speedups.

### D. `Qwen4-35B-A3B` Footprint & Speed Comparison vs. Unsloth

Raw artifact: [`benchmarks/results/qwen4_35b_modchip_v33.json`](../benchmarks/results/qwen4_35b_modchip_v33.json).

- Comparing `Synchopate-MaxQ-24GB + SignedQ2_0` (`22.06 GB` disk, `18.52 GiB` peak `VmHWM`, `28.25 tok/s` `3x256` / `31.52 tok/s` 10K NIAH) against `Unsloth UD-Q4_K_XL + MTP` (`38.25 GB` disk, `27.82 GiB` `VmHWM`, `17.31 tok/s` `RC2 + SealKV k4v2`) mixes engine gains with a significantly smaller quantization footprint (`+63.2%`); `Q8-Smart + MXFP4` (`49.11 GB` vs. `62.00 GB` `Q8_0+MTP`) provides the near-lossless accuracy anchor (`6.0275` WT2 PPL, `85.33%` MMLU-300).

### E. `v4.2.0` 0-GPU CPU-RAM MoE Cache (`DeepSeek-V4.1-Flash-1214` 763.2B)

Raw artifact: [`benchmarks/results/dsv41_763b_cpu_moe_cache_v42.json`](../benchmarks/results/dsv41_763b_cpu_moe_cache_v42.json).

- Measured on the same 16-core Zen 5 host (`74 GiB` RAM host limit, PCIe Gen4 NVMe, `0 GPU`, `0 B` swap) running the `213.45 GiB` 9-shard `DeepSeek-V4.1-Flash-1214` checkpoint (`40` layers, `384` routed experts, `6` active) with `--moe-cache-cpu-mib` (`classlru` + `O_DIRECT` + per-layer `MADV_DONTNEED` prefill release + selective dense `CPU_REPACK`):
  - Plain `N=1` (`56,000 MiB`): `5.60 tok/s` warm `T3` (`5.76` peak, `2.45` cold `T1`, `92.90%` hit rate, `72.96 GiB` `VmHWM`).
  - Zero-RAM `RouteCrack 2.0 + SF1Bit` (`56,000 MiB`, `0 MiB` extra drafter RAM): `5.87 tok/s` warm `T3` (`6.88` peak, `3.53` cold `T1`, `10.18` 653p prefill, `94.30%` 3-turn / `95.51%` 5-turn hit rate, `60.32` 3-turn / `61.57 GiB` 653p `VmHWM`, `69.04 GiB` 3-turn NVMe read = `-27.1%` vs. `DSpark`).
  - `DSpark + target SF1Bit` (`46,000 MiB`, `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`): `6.44 tok/s` warm `T3` (`8.16` 3s peak, `54.0%` accept, `59.08 GiB` 3-turn / `58.98 GiB` 653p `VmHWM`, `94.67 GiB` 3-turn NVMe read, `3/3` bit-identical `SHA-256` parity vs. exact `Q6_K` target decoding).

---

## 3. Cold-Cache Linux Cgroup v2 Residency (`n = 3` Restarts)

To measure true RAM residency without warm outside-cgroup OS page cache and without Stockfish transposition-table carryover, all four original `MaxQ` flagships were evaluated across **`n = 3` independent cold-server restarts** per setting (`-c 32768`, `-t 16 -tb 16`, `cache_prompt=False`) inside transient `systemd-run` scopes (`MemoryAccounting=yes`, `MemorySwapMax=0`, `swap.peak = 0 B`, `oom_kill = 0`, 95% Student-$t$ CIs with `df = 2`) after **parent host `drop_caches=3` + `POSIX_FADV_DONTNEED`** (guest `Cached = 0.3 GiB` at start):

- **Verified strictly below cap (`pgsteal = 0`, `workingset_refault = 0`):**
  - [`qwen38_64gb_cgroup60g_v311.json`](../benchmarks/results/qwen38_64gb_cgroup60g_v311.json) (`60.0 GiB` cap): `N=1` **`8.78 ± 0.02 tok/s`** (`cg.peak 46.53 GiB`) vs. `RouteCrack 2.0` **`15.64 ± 0.05 tok/s`** (`W1 22.00 ± 0.19`, `VmHWM 48.09 / cg.peak 48.35 GiB`).
  - [`qwen38_32gb_cgroup28g_v311.json`](../benchmarks/results/qwen38_32gb_cgroup28g_v311.json) (`28.5 GiB` cap, `--ctx-checkpoints 0`): `N=1` **`10.00 ± 0.01 tok/s`** (`cg.peak 26.79 GiB`) vs. `RouteCrack 2.0` **`14.58 ± 0.32 tok/s`** (`W1 15.31`, `VmHWM 28.08 / cg.peak 28.26 GiB`, leaving `0.24 GiB` headroom at 32K with `>10.5 GiB` PLE lazily unfaulted).
- **Near-cap boundary (`~0.22 GiB` refault):**
  - [`nemotron_16gb_cgroup15g_v311.json`](../benchmarks/results/nemotron_16gb_cgroup15g_v311.json) (`15.0 GiB` cap, `N=1`): **`22.64 ± 0.03 tok/s`** (`~15.03 GiB` needed, `55,521–59,708` refaulted pages).
- **Exceeds cap at `-c 32768` (OOM-free via parent host page-cache reclaim; bare-metal throughput unverified):**
  - [`dsv4_64gb_cgroup60g_v311.json`](../benchmarks/results/dsv4_64gb_cgroup60g_v311.json) (`60.0 GiB` cap): `DeepSeek-V4 MaxQ-v4` needs `~60.3–60.7 GiB` (`>= 61 GiB` free RAM for zero refaults); completes without OOM/swap via `10.7–30.7 GiB`/run file reclaim (`8.88 ± 0.25` RC2 / `7.68 ± 0.01` `N=1`).
  - [`nemotron_16gb_cgroup15g_v311.json`](../benchmarks/results/nemotron_16gb_cgroup15g_v311.json) (`15.0 GiB` cap, `RC2`): `Nemotron MaxQ-16GB RC2` needs `~15.75 GiB` (`>= 16 GiB` free RAM for zero refaults); completes without OOM/swap via `8.4–9.2 GiB`/run file reclaim (`26.28 ± 0.19`). Because file refaults are served from parent host page-cache RAM rather than NVMe storage, reclaim-bound throughput rates do not carry over to bare-metal 64/16 GB machines lacking sufficient free RAM.

---

## 4. `RouteCrack 2.0` Greedy Parity (`identity_vs_n1`) & Baseline Provenance

- **Greedy `T=0` Token Match vs. `N=1`:** Across all three head-to-head families ([`qwen38_routecrack2_v31.json`](../benchmarks/results/qwen38_routecrack2_v31.json), [`dsv4_routecrack2_v31.json`](../benchmarks/results/dsv4_routecrack2_v31.json), [`nemotron_routecrack2_v31.json`](../benchmarks/results/nemotron_routecrack2_v31.json)), `RouteCrack 2.0` achieves `100%` exact parity on structured `W1` refactoring + `W2` multi-tool JSON (`Qwen3.8`: `254/254`, `DeepSeek-V4`: `191/191`, `Nemotron`: `255/255`), resolving `v3.0`'s `W2` divergence on non-MTP models. On high-entropy `W3`/`W4`, all batched speculative methods (`MTP-1`, `v3.0`, `RouteCrack 2.0`) diverge at near-tied logits due to batched GEMM vs. `N=1` GEMV FP32 FMA accumulation order.
- **`Qwen3.8` Baseline & Log Provenance:** `GSQ-RCO-Coder-IQ1_M` is the only published third-party `<= 55.5 GiB` checkpoint of `Qwen3.8-Flash-Next`; because it is coder-calibrated with `256/512` routed experts pruned, Wikipedia evaluation reflects both general-domain unpruned experts and PLE bit reinvestment. `Qwen3.8` `llama-perplexity` numbers are summary-logged from our quantization harness, while `RouteCrack 2.0`, cold-cache cgroup `n=3` suites, `DeepSeek-V4` 51-chunk logs, and `Nemotron` KLD/WT2 runs have raw outputs committed under [`benchmarks/results/`](../benchmarks/results/).
