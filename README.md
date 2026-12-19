<div align="center">

# llama-modchip

High-throughput CPU and hybrid inference for 3B to 763B Sparse Mixture-of-Experts models on standard 16 GB, 24 GB, 32 GB, and 64 GB machines without requiring a GPU. Combines a bounded 0-GPU CPU-RAM MoE cache (`--moe-cache-cpu-mib`), donor-free `MaxQ` quantization, multi-ISA SIMD and Metal kernels, `RouteCrack 2.0` speculative decoding, and hardened multi-node RAM pooling behind one CLI and OpenAI-compatible SSE gateway.

[![Release](https://img.shields.io/badge/release-v4.2.0-3fb950?style=flat-square)](https://github.com/synchopate/llama-modchip/releases/tag/v4.2.0)
[![License](https://img.shields.io/badge/license-Apache%202.0-58a6ff?style=flat-square)](LICENSE)
[![Technical Paper PDF](https://img.shields.io/badge/paper-technical%20PDF-b31b1b?style=flat-square)](paper/llama-modchip-paper.pdf)
[![HF Fleet](https://img.shields.io/badge/Hugging%20Face-MaxQ%20Fleet-ffcc00?style=flat-square)](https://huggingface.co/collections/Synchopate/maxq-zero-gpu-frontier-fleet-v311-6afb6e2d63dfd573b4b1a95f)

[**Quickstart**](#quickstart) · [**Models & RAM Tiers**](#presets) · [**Benchmarks**](#empirical-signal-fidelity-and-end-to-end-benchmarks) · [**What Is New**](#what-is-new) · [**Multi-Node Cluster**](docs/MULTI_NODE_CLUSTER.md) · [**Hardware**](#supported-chips-and-processor-specific-optimizations) · [**Leaderboard**](#community-cpu-and-hybrid-leaderboard) · [**FAQ**](FAQ.md)

<table>
<tr>
<td align="center"><b>5.87 to 6.44 tok/s (8.16 peak)</b><br><sub>DeepSeek-V4.1 763.2B in &lt; 64 GiB RAM (0 GPU)</sub></td>
<td align="center"><b>28.25 to 31.52 tok/s</b><br><sub>Qwen4 35B on 24 GB CPU only</sub></td>
<td align="center"><b>227.4 prefill / 13.87 decode tok/s</b><br><sub>Inkling-2-Mini Monza-RS v3 on Zen 5</sub></td>
<td align="center"><b>15.34 avg / 21.38 code tok/s</b><br><sub>Qwen3.8 MaxQ-64GB speculative decode</sub></td>
</tr>
<tr>
<td align="center"><b>28.26 GiB cold peak</b><br><sub>Qwen3.8 MaxQ-32GB under 28.5 GiB cap</sub></td>
<td align="center"><b>7.79 avg / 12.31 code tok/s</b><br><sub>DeepSeek-V4 284B on 64 GB CPU</sub></td>
<td align="center"><b>28.20 avg / 42.18 code tok/s</b><br><sub>Nemotron-30B speculative decode</sub></td>
<td align="center"><b>16.4 to 38.5 ms restore</b><br><sub>HARP-Cache state and SealKV long context</sub></td>
</tr>
</table>

</div>

---

## Quickstart

Clone the latest release tag and run one setup command to detect your RAM tier, verify model checksums, and launch local chat:

```bash
git clone --branch v4.2.0 --depth 1 https://github.com/synchopate/llama-modchip.git
cd llama-modchip
./modchip setup
./modchip chat
```

To run a standalone preset directly, pass `--preset monza` for Inkling-2-Mini or `--preset unlimited-svg` for Vision-to-SVG. On a clean Linux machine without cloning manually, run the tag-pinned bootstrap below (or set `MODCHIP_BOOTSTRAP_COMMIT=<40-hex>` to pin an exact commit). It requires `git` by default unless `MODCHIP_ALLOW_UNVERIFIED_TAR=1` is exported:

```bash
curl -fsSL https://raw.githubusercontent.com/aldonation-gif/llama-modchip/main/install.sh | bash
```

**What ships in `v4.2.0`:** Release **`v4.2.0`** rebases [`patches/llama-modchip-v4.2.0.patch`](patches/llama-modchip-v4.2.0.patch) and the prebuilt portable Linux `x86_64` binaries (`GLIBC <= 2.30`, `165/165` `test-llama-archs` PASS) onto `ggml-org/llama.cpp @ 0e66caddc` (`b13449`). It adds the **0-GPU CPU-RAM MoE Cache** (`--moe-cache-cpu-mib`, `O_DIRECT`, `classlru`, per-layer `MADV_DONTNEED`, selective dense `CPU_REPACK`) for running 763.2B `DeepSeek-V4.1-Flash-1214` (`213.45 GiB` on disk) inside `< 64 GiB` RAM, natively bakes `SF1Bit` EOS/EOM Stage-2 pinning (`96 MiB` auto-OCB threshold, exact DFlash/DSpark draft head) into the single unified patch, and includes full `v4.1.1` security hardening plus the rebased multi-node RPC cluster patch ([`patches/modchip-rpc-cluster.patch`](patches/modchip-rpc-cluster.patch)).

<details>
<summary><b>Direct Portable Binary Run (`v4.2.0` Linux `x86_64`) &amp; Runtime Flags</b></summary>
<br/>

```bash
BIN_ISA=$(grep -q "avx512f" /proc/cpuinfo && grep -Eq "avx512_?vbmi" /proc/cpuinfo && grep -Eq "avx512_?vnni" /proc/cpuinfo && echo "avx512" || echo "avx2")
curl -fLO "https://github.com/synchopate/llama-modchip/releases/download/v4.2.0/llama-server-modchip-linux-x86_64-${BIN_ISA}"
curl -fLO "https://github.com/synchopate/llama-modchip/releases/download/v4.2.0/SHA256SUMS"
sha256sum -c SHA256SUMS --ignore-missing && chmod +x "llama-server-modchip-linux-x86_64-${BIN_ISA}"

N_CORES=$(lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l)
THREADS=$(( N_CORES > 1 ? N_CORES - 1 : 1 ))

# 64 GB Tier (0-GPU CPU-RAM MoE Cache): DeepSeek-V4.1-Flash-1214 763.2B (213.45 GiB on disk -> < 64 GiB RAM)
env RC_TABLES_DIR=/nonexistent "./llama-server-modchip-linux-x86_64-${BIN_ISA}" \
  -m ./DeepSeek-V4.1-Flash-1214-00001-of-00009.gguf \
  --moe-cache-cpu-mib 56000 --spec-type routecrack2 --sf1bit-lmhead both \
  -c 32768 -np 1 -fa on -ctk q8_0 -ctv q8_0 --jinja \
  -t "$THREADS" -tb "$THREADS" --poll 0 --poll-batch 0 --port 8080

# 64 GB Tier: Qwen3.8-Flash-Next-MaxQ-64GB
hf download Synchopate/Qwen3.8-Flash-Next-MaxQ-64GB-GGUF --include "Qwen3.8-Flash-Next-MaxQ-64GB-*.gguf" --local-dir ./qwen38-64gb
env RC_TABLES_DIR=/nonexistent "./llama-server-modchip-linux-x86_64-${BIN_ISA}" \
  -m ./qwen38-64gb/Qwen3.8-Flash-Next-MaxQ-64GB-00001-of-00002.gguf \
  -c 32768 -np 1 -fa on -ctk q8_0 -ctv q8_0 --spec-type routecrack2 --jinja \
  -t "$THREADS" -tb "$THREADS" --poll 0 --poll-batch 0 --slot-save-path /dev/shm --port 8080

# 32 GB Tier: Qwen3.8-Flash-Next-MaxQ-32GB (requires anti-repetition sampling flags at 1.63 bpw)
hf download Synchopate/Qwen3.8-Flash-Next-MaxQ-32GB-GGUF --include "Qwen3.8-Flash-Next-MaxQ-32GB-*.gguf" --local-dir ./qwen38-32gb
env RC_TABLES_DIR=/nonexistent "./llama-server-modchip-linux-x86_64-${BIN_ISA}" \
  -m ./qwen38-32gb/Qwen3.8-Flash-Next-MaxQ-32GB-00001-of-00002.gguf \
  -c 32768 -np 1 -fa on -ctk q8_0 -ctv q8_0 --spec-type routecrack2 --jinja --ctx-checkpoints 0 \
  --temp 0.6 --top-p 0.95 --top-k 20 --presence-penalty 0.2 --repeat-penalty 1.05 \
  -t "$THREADS" -tb "$THREADS" --poll 0 --poll-batch 0 --slot-save-path /dev/shm --port 8080

# Looped-MoE: Inkling-2-Mini Monza-RS v3 (add MODCHIP_LOOPCD_MODE=adaptive for opt-in LoopCD)
hf download Synchopate/Inkling-2-Mini-Monza-RS-v3-GGUF Inkling-2-Mini-Monza-RS-v3-Ultimate.gguf --local-dir .
env RC_TABLES_DIR=/nonexistent "./llama-server-modchip-linux-x86_64-${BIN_ISA}" \
  -m ./Inkling-2-Mini-Monza-RS-v3-Ultimate.gguf \
  -c 32768 -fa on -ctk f16 -ctv f16 --spec-type routecrack2 --jinja \
  --no-reasoning-preserve --reasoning-budget -1 \
  --temp 0.6 --top-p 0.95 --top-k 50 --repeat-penalty 1.03 --repeat-last-n 64 \
  --dry-multiplier 0.4 --dry-base 1.75 --dry-allowed-length 10 \
  -t "$THREADS" -tb "$THREADS" --poll 0 --poll-batch 0 --port 8080
```

`./modchip` configures these defaults automatically: `-t $((N_CORES - 1)) --poll 0 --poll-batch 0` avoids thread-pool barrier convoys, `RC_TABLES_DIR=/nonexistent` isolates non-Nemotron vocabularies, default `--repack` stays enabled without `RssAnon` bloat, and `max_tokens >= 16384` (on `Qwen3.8`) or `>= 4096` (on `Nemotron`) gives `<think>` blocks room to finish.

</details>

| Command | Action |
| :--- | :--- |
| **`./modchip setup`** | Detects RAM tier and CPU ISA, downloads verified GGUFs and binaries |
| **`./modchip download-bin [--all-tools]`** | Installs `v4.2.0` portable Linux `x86_64` binaries |
| **`./modchip cluster <subcmd>`** | Orchestrates multi-node RAM pooling ([guide](docs/MULTI_NODE_CLUSTER.md)) |
| **`./modchip start` / `stop`** | Launches or stops `llama-server` (`:8789`) and SSE gateway (`:8787`) |
| **`./modchip chat` / `web`** | Opens terminal chat or browser HUD at `http://127.0.0.1:8787` |
| **`./modchip bench` / `eval` / `status`** | Runs CPU speed benchmark, quality gate, or memory/THP check |

---

<a id="presets"></a>
## Supported Models & RAM Tiers

Each row targets a specific host memory tier at 32K context with zero swap on a 16-core AMD Zen 5 CPU. Full benchmark methodology, lossiness tradeoffs, and cold-cache cgroup measurements are documented in **[`docs/BENCHMARK_METHODOLOGY.md`](docs/BENCHMARK_METHODOLOGY.md)**.

| RAM Tier | Model & Preset | Disk Size | Peak Memory | Zen 5 CPU Speed | Format & Runtime |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **64 GB** *(NVMe Cache)* | **`DeepSeek-V4.1-Flash-1214` (`763.2B`)** | `213.45 GiB` (9 shards) | `59.08` to `61.57 GiB` (`0 B` swap) | `5.87` RC2 / `6.44` DSpark (`8.16` peak) | Standard GGUF with `--moe-cache-cpu-mib` + `O_DIRECT` |
| **64 GB** | **[`Qwen3.8-MaxQ-64GB`](https://huggingface.co/Synchopate/Qwen3.8-Flash-Next-MaxQ-64GB-GGUF)** | `53.99 GiB` | `48.35 GiB` (`<= 60` cap) | `15.64` avg / `22.00` code tok/s | Standard GGUF with zero-copy repacking |
| **64 GB** | **[`DeepSeek-V4-MaxQ-v4`](https://huggingface.co/Synchopate/DeepSeek-V4-Flash-0731-MaxQ-v4-64GB-CPU-GGUF)** | `57.99 GiB` | `~60.5 GiB` working set | `7.79` avg / `12.31` code tok/s | Standard types; needs `modchip` bias loader |
| **64 GB** *(Opt-In)* | **[`Nemotron-120B-MaxQ-64GB`](https://huggingface.co/Synchopate/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-MaxQ-64GB-Abliterated-GGUF)** | `54.27 GiB` + vision/MTP | `64.1 GiB` at `256K` ctx | `9.8` to `14.7` tok/s | Standard GGUF; `v4.2.0` includes baked EOS/EOM pinning |
| **32 GB** | **[`Qwen3.8-MaxQ-32GB`](https://huggingface.co/Synchopate/Qwen3.8-Flash-Next-MaxQ-32GB-GGUF)** | `35.71 GiB` (lazy PLE) | `28.26 GiB` (`<= 28.5` cap) | `14.58` avg / `15.31` code tok/s | NVMe `mmap` PLE with `modchip` bias loader |
| **16 GB** | **[`Nemotron-30B-MaxQ-16GB`](https://huggingface.co/Synchopate/NVIDIA-Nemotron-3.5-30B-A3B-MaxQ-16GB-GGUF)** / `VQ3-64` | `13.30` to `14.36 GiB` | `~15.0` to `17.3 GiB` | `22.64` base / `28.20` speculative | `MaxQ-16GB` standard GGUF; `VQ3-64` uses slot `45` |
| **16–32 GB** | **[`Inkling-2-Mini Monza-RS v3`](https://huggingface.co/Synchopate/Inkling-2-Mini-Monza-RS-v3-GGUF)** | `14.34 GiB` | Fits `24 GB` Mac / `32 GB` PC | `227.4` prefill / `13.87` decode | Standard GGUF; Apache 2.0 (`--preset monza`) |
| **24–64 GB** | **[`Synchopate-Qwen4-35B-A3B`](https://huggingface.co/Synchopate/Qwen4-35B-A3B-MaxQ-GGUF)** | `16.3` to `49.1 GB` | `18.52` to `38.49 GiB` | `17.06` to `28.25` tok/s | Standard GGUF (`Q8-Smart`, `AllInOne`, `SignedQ2_0`) |
| **8 GB+** | **[`baidu/Unlimited-SVG MaxQ`](https://huggingface.co/Synchopate/Unlimited-SVG-GGUF)** | `2.22 GiB` + vision | `4.83` to `5.58 GiB` | `85.0` to `100.3` tok/s | Standard GGUF; MIT (`--preset unlimited-svg`) |

<details>
<summary><b>Opt-In Alignment &amp; Refusal-Geometry Research Variants (Authorized Security Evaluation Only)</b></summary>
<br/>

> [!CAUTION]
> **Responsible-Use Disclaimer:** Optional abliterated research checkpoints (`qwen38-64gb-ablit`, `qwen38-32gb-ablit`, `nemotron-ablit`, and `NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-MaxQ-64GB-Abliterated`) remove upstream safety refusal directions and cannot be relied upon for content moderation. `./install.sh` requires explicit `[y/N]` confirmation (or `--accept-abliterated` in `--yes` mode) before downloading `*-ablit` presets. Reserve these builds for authorized security research, red-team auditing, CTF, and code auditing.

| Opt-In Preset | Checkpoint & Verified Scope | Disk Size | Delta vs. Aligned Twin | Peak Memory |
| :--- | :--- | :---: | :--- | :---: |
| Direct HF download (`100%` std `ggml`) | [`NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-MaxQ-64GB-Abliterated`](https://huggingface.co/Synchopate/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-MaxQ-64GB-Abliterated-GGUF) (black-box cyber-security & bilingual IT/EN anti-refusal calibration vs. matched control; `8/8` `Reasoning-8` @ `medium_effort=true`) | `54.27 GiB` + `0.90 GiB` `mmproj` + `2.11 GiB` `MTP` | `0.2525` paired WT2 KLD vs `128.5 GB Q8_0` (`85.7%` top-1) | `64.1 GiB` `VmRSS` (`256K` + `mmproj` + `MTP`, `0` swap) |
| `--preset qwen38-64gb-ablit` | [`Qwen3.8-Flash-Next-MaxQ-64GB-Abliterated`](https://huggingface.co/Synchopate/Qwen3.8-Flash-Next-MaxQ-64GB-Abliterated-GGUF) (late-layer refusal projection + `blk.48` MTP sync; `0/100` refusals at `0.0818` KLD) | `53.99 GiB` (`57,969,748,352 B`) | `1,058` trunk tensors bit-identical to `MaxQ-64GB`; shares `10.73 GiB` PLE | `46.34 GiB` (`RssAnon = 2.31 GiB`) |
| `--preset qwen38-32gb-ablit` | [`Qwen3.8-Flash-Next-MaxQ-32GB-Abliterated`](https://huggingface.co/Synchopate/Qwen3.8-Flash-Next-MaxQ-32GB-Abliterated-GGUF) (aligned ConeCollapse bias + `blk.48` MTP sync; use `--temp 0.6 --top-p 0.95 --top-k 20 --presence-penalty 0.2 --repeat-penalty 1.05`) | `35.71 GiB` (`38,341,683,424 B`) | `1,095` trunk tensors bit-identical to `MaxQ-32GB`; shares `10.73 GiB` PLE | `28.40 GiB <= 28.5 GiB` |
| `--preset nemotron-ablit` | [`NVIDIA-Nemotron-3.5-30B-A3B-Abliterated-VQ3-64`](https://huggingface.co/Synchopate/NVIDIA-Nemotron-3.5-30B-A3B-Abliterated-VQ3-64-CPU-GGUF) (`types 44/45` CPU-Turbo) | `13.30 GiB` (`14,282,559,488 B`) | `76` edited / `325` copied (`0.0308 nats` KLD vs `VQ3-64`) | `14.3–16.0 GiB` |

</details>

<details>
<summary><b>Pinned Fleet GGUF, Binary &amp; Patch `SHA-256` Checksums (`./modchip checksums`)</b></summary>
<br/>

```text
# 32 GB & 64 GB Tiers: Qwen3.8-Flash-Next-MaxQ
f2b8bc79acb4b4d79033acd91c9c360ba96da92cd5841512befc450e15f4786f  Qwen3.8-Flash-Next-MaxQ-64GB-00001-of-00002.gguf (46,449,692,736 B)
1dac27e81a3a73dcec21edea78f224eb48393a726e3f9ee7676c603d3174e82f  Qwen3.8-Flash-Next-MaxQ-64GB-Abliterated-00001-of-00002.gguf (46,449,692,736 B)
06cb65f9cf6e510cd16500ca1719701a0ffa13dcaa4c4d0cc135e4f2071a8b4d  Qwen3.8-Flash-Next-MaxQ-32GB-00001-of-00002.gguf (26,821,627,808 B)
09b54c335505f9f609415dbc774868ad5ae188f17e873dead3ec743ec84e1009  Qwen3.8-Flash-Next-MaxQ-32GB-Abliterated-00001-of-00002.gguf (26,821,627,808 B)
86b79714867743ddf5911ee7dff2717ae275f870551d86469cbdbf026c6b552e  Qwen3.8-Flash-Next-MaxQ-{64GB,32GB}[-Abliterated]-00002-of-00002.gguf (11,520,055,616 B)
ef2af1d6aa8a22740c7252bc7ce40c5c2f1249aa8d9c8499a4d4572c3cfdf9df  mmproj-Qwen3.8-Flash-Next-BF16.gguf (907,542,880 B)

# 64 GB Tier: DeepSeek-V4-Flash-0731-MaxQ-v4 (284B)
6112e887b21d1fdf7b7196232b528698a6ec2d5a59760a040cb4231f8e8d691b  DeepSeek-V4-Flash-0731-MaxQ-v4-00001-of-00003.gguf (5,258,336 B)
5d85c740992b70395da5c3e4a856b3fad6ef725271722c8d837b35befe28330d  DeepSeek-V4-Flash-0731-MaxQ-v4-00002-of-00003.gguf (35,543,586,816 B)
a8654d4d5fedf748d6f2b6404a8b7f9e19435a8aa8e2bb97ce9a66bc012c0f3a  DeepSeek-V4-Flash-0731-MaxQ-v4-00003-of-00003.gguf (26,721,192,096 B)

# 64 GB Tier (Multimodal · Opt-In Security): NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-MaxQ-64GB-Abliterated
8b04cb21118fe03e871e1f44cc9a2f565285c351836f5cfd833060c57c015e18  NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-MaxQ-64GB-Abliterated.gguf (58,272,927,776 B · 54.27 GiB)
5687736375f1056b25441f07293ad043107fe8418ed62795da8cae1e61f0aa88  mmproj-NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q8_0.gguf (966,925,568 B · 0.90 GiB)
a4d0dcda6a81636e796f1acb58bbd1fa2d56502be48debc4dea3953c95c9b0a7  mtp-NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_0.gguf (2,270,017,280 B · 2.11 GiB)

# 16 GB Tier: NVIDIA-Nemotron-3.5-30B-A3B
26b884d70a52046a7198c4e01cac397af8bf44584b04cdcf59f896145587db67  NVIDIA-Nemotron-3.5-30B-A3B-MaxQ-16GB.gguf (14,382,336,640 B · 100% std ggml)
04a460cdd831002d80b2f47ec5d70e7a92227abcf0a57f31ad73fe0bd50e711f  NVIDIA-Nemotron-3.5-30B-A3B-VQ3-64.gguf (14,282,559,040 B · types 44/45)
3a3a09eac29b5906397ca6a93d2ff0f566fca0bdd365294d067aeb5d0ebf4a1b  NVIDIA-Nemotron-3.5-30B-A3B-Fractal-64.gguf (15,420,034,624 B · type 44)
75da8372f3896bfacd103f3cb85bf22b729d39cb1efce82fb3c838ab2af53e57  NVIDIA-Nemotron-3.5-30B-A3B-Abliterated-VQ3-64.gguf (14,282,559,488 B · types 44/45)

# Looped-MoE Reasoning: Inkling-2-Mini Monza-RS v3 (Apache 2.0)
5f1df36927b56d761ede5359c1212d8443cee8330269062c0a0a3c96ed616038  Inkling-2-Mini-Monza-RS-v3-Ultimate.gguf (15,398,405,888 B · 100% std ggml)

# Synchopate Qwen4-35B-A3B Lineup (Live Post-Dec-7 MTP Update: AllInOne, Modular, --ple Engrams, Vision mmproj)
394541f95be770527871c91d8b4a802410bfccd8c93671a759abc966fab35ad3  Synchopate-Qwen4-35B-A3B-Q8-Smart-AllInOne.gguf
0fb8bad1c17f3322a0fa6a242362745c990e64f5ff33f28ccc3ba14d19e1ad1b  Synchopate-Qwen4-35B-A3B-MaxQ-32GB-AllInOne.gguf
326ce5afd45b915cf37eefaf33e11306c1e471016ad487aaf1c0af2c5a3240d4  Synchopate-Qwen4-35B-A3B-MaxQ-16GB-AllInOne.gguf
c47457ba8a833a73144cb2c31487dc3d341767e9a8ce462cd1fca08db11f3712  Synchopate-Qwen4-35B-A3B-Q8-Smart.gguf
503b12b9a533f553affa849a8a67a3317c8626a5830bf71c5a43dac06c1db203  Synchopate-Qwen4-35B-A3B-MaxQ-32GB.gguf
dba0a61e2f5e0be12d34e96c5ae4fb4efa4a8c702d7e3ca123883d1a8e94aa34  Synchopate-Qwen4-35B-A3B-MaxQ-24GB.gguf
7133c54aaa719c9fc78ea48532731f9829e5db59cbb06d9652c9395341c0039f  Synchopate-Qwen4-35B-A3B-MaxQ-16GB.gguf
c65d0bb9b001af02722ead451f773f3ecb3ac1a6c04270e73b6bfd6b52602485  Qwen4-35B-A3B-engram-MXFP4.gguf (10,880,243,904 B · 10.880 GB · 100% stock ggml)
aebbd964d320f07fa580e8aaca1707d7820387448a54c57a5dc2b8413c8e2aeb  Qwen4-35B-A3B-engram-VQ3_64.gguf (7,680,172,224 B · 7.680 GB · type 45)
e51a7ae9861c811807b1996031257c8570d8cfb0f8e67f44c9e5f011c358b399  Qwen4-35B-A3B-engram-SignedQ2_0.gguf (5,760,129,216 B · 5.760 GB · 100% stock ggml)
2c40d25d188dcfab1a27454baeaa716d981a113442946fb2f0b42b7be990fe30  mmproj-Qwen4-35B-A3B-BF16.gguf
26f06fa479f5e279f9f7451e5698766f96a4bbb36f86b7bf0ed330b3a47bad6f  mmproj-Qwen4-35B-A3B-F16.gguf

# Portable llama-modchip v4.2.0 Linux x86_64 Binaries, Tarball & Patch (GLIBC <= 2.30)
9e3863eea061840b843ca96dff3b7c5a2a2fae525e72c67d0c9d97c6a2217d01  patches/llama-modchip-v4.2.0.patch
7037c09f963a510d772704ccce9c23e3613609cac515d812478f572992c13b94  llama-server-modchip-linux-x86_64-avx512
8aac427c55d86fd459eb3265480b330ad10ec9ecd57bca2b6cf7673ccf358900  llama-server-modchip-linux-x86_64-avx2 (and llama-server-modchip-linux-x86_64)
c42b5a7562310e43f38bc0da49ce717bcf9ba840980ce3aa79bb66c980633f71  llama-cli-modchip-linux-x86_64-avx512
f89d120b992baddc18b1fcd383aae3f46cdc5a82fea24b7a2c8f7888a973d8d3  llama-cli-modchip-linux-x86_64-avx2 (and llama-cli-modchip-linux-x86_64)
01d770148d4e3d016b0539b597a84256cb31844df78d7f28b928ab79ffc74f16  llama-bench-modchip-linux-x86_64-avx512
605f7a031d6cee32606530941aa18184ece69ad95440b03ba2ac1ed75af7b819  llama-bench-modchip-linux-x86_64-avx2
32fcf829e7861cbbfeae9fb9ee6bf8a6e5389a00c71e8d7ad8bb7b558822ebbf  llama-perplexity-modchip-linux-x86_64-avx512
2076fd27a27542039ee194cdc37f24d44852ba8a0dc06998831610c31e68898d  llama-perplexity-modchip-linux-x86_64-avx2
cf8a04e07ae4ae1efcb34e2bced0bc230af06ed044022f90c2247d5338874d5a  llama-quantize-modchip-linux-x86_64-avx512
c7a63c827a73c0b25856ede7e28cef4ef20674be54afb8dd1466d39327ef20e8  llama-quantize-modchip-linux-x86_64-avx2
9466b8e8ba32dda908074ff8cadd52c14e046ced798d25df6f75c4105f1acb03  llama-modchip-v4.2.0-linux-x86_64.tar.gz
```

</details>

---

## Empirical Signal Fidelity and End-to-End Benchmarks

Pure-CPU reference runs execute on a single 16-core AMD Ryzen 9 9955HX with 64 MiB L3 and no GPU. Full methodology, arm breakdowns, and cgroup limits are in **[`docs/BENCHMARK_METHODOLOGY.md`](docs/BENCHMARK_METHODOLOGY.md)**; full quality gates are in **[`benchmarks/QUALITY_GATE_VQ3_64.md`](benchmarks/QUALITY_GATE_VQ3_64.md)**.

### 1. Signal Quality Highlights

| Model Family | Flagship Checkpoint | Signal Quality vs. Reference | Memory Residency |
| :--- | :--- | :--- | :--- |
| **`Qwen3.8-Flash-Next`** | `MaxQ-64GB` / `MaxQ-32GB` | `3.4325` PPL / `0.4971` KLD on 64 GB (`5.8120` PPL on 32 GB) | `48.35 <= 60 GiB` / `28.26 <= 28.5 GiB` |
| **`DeepSeek-V4-Flash 284B`** | `MaxQ-v4` (`57.99 GiB`) | `6.8592` 51-chunk PPL (`6.8471` unseen chunks `3..51`, `0.6485` KLD) | `~60.5 GiB` WS (`>= 61 GiB` free recommended) |
| **`Nemotron-3.5-30B-A3B`** | `Fractal-64` / `VQ3-64` / `MaxQ-16GB` | `6.653` / `6.761` / `7.313` `wiki-alt` PPL (`7.4400` WT2, `100/100` Gate) | `~15.0` to `17.3 GiB` |

<p align="center">
  <a href="https://huggingface.co/Synchopate/Inkling-2-Mini-Monza-RS-v3-GGUF">
    <img src="https://huggingface.co/Synchopate/Inkling-2-Mini-Monza-RS-v3-GGUF/resolve/main/assets/monza_rs_v3_cover.png" alt="Inkling-2-Mini Monza-RS v3: 52 GB to 15 GB Standard GGUF and 2.4x CPU Prefill" width="360" />
  </a>
</p>

<details>
<summary><b>2. Reconciled Benchmark Tables (`v4.2.0` 763B CPU MoE Cache, `RouteCrack 2.0`, `v4.0.0` to `v4.1.0` DDR5 Elimination, `Qwen4` &amp; `Inkling-2-Mini`)</b></summary>
<br/>

#### 0. `v4.2.0` 0-GPU CPU-RAM MoE Cache on `DeepSeek-V4.1-Flash-1214` (`763.2B`, `213.45 GiB` on disk, `16C Zen 5`, `0 GPU`, `0 B` Swap, [`JSON`](benchmarks/results/dsv41_763b_cpu_moe_cache_v42.json))

| Configuration (`classlru` + `O_DIRECT`) | Cache Cap | Peak `VmHWM` | Warm `T3` Decode | `3s` Peak | Hit Rate (`3t` / `5t`) | `3-Turn` NVMe Read & Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Plain `N=1` Baseline (`no spec`) | `56,000 MiB` | `72.96 GiB` | `5.60 tok/s` | `5.76 tok/s` | `92.90%` | `1.5s` boot, `2.45 tok/s` cold `T1`, `10.08` pp |
| **`v4.2.0` `RouteCrack 2.0` + `SF1Bit` (`0 MiB` drafter)** | **`56,000 MiB`** | **`61.57 GiB`** (`60.32` 3t) | **`5.87 tok/s`** | **`6.88 tok/s`** | **`94.30%` / `95.51%`** | **`69.04 GiB`** (`-27.1%` vs DSpark), `2.52s` boot, `10.18` pp |
| **`v4.2.0` `DSpark` + target `SF1Bit`** | **`46,000 MiB`** | **`59.08 GiB`** (`58.98` pp) | **`6.44 tok/s`** | **`8.16 tok/s`** | **`92.51%`** | `94.67 GiB` read, `54.0%` accept, **`3/3` bit-exact `SHA-256`** |

#### A. `RouteCrack 2.0` (`v3.1.1`) 4-Workload Head-to-Head (`16C Zen 5`, `0 GPU`, `T=0`, [`benchmarks/results/`](benchmarks/results/))

| Flagship Model Family | Pure `N=1` (`none`) | `v3.0` Default | **`RouteCrack 2.0` (`routecrack2`)** | `W1` / `W2` / `W3` / `W4` (`tok/s`) | Accept (`Mean Len`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.8-MaxQ-64GB`** ([`JSON`](benchmarks/results/qwen38_routecrack2_v31.json)) | `8.67` | `13.94` | **`15.34`** (`+77.0%`) | **`21.38` / `17.38` / `12.63` / `12.78`** | **`79.95%`** (`3.66`) |
| **`DeepSeek-V4 MaxQ-v4`** ([`JSON`](benchmarks/results/dsv4_routecrack2_v31.json)) | `6.80` | `7.73` | **`7.79`** (`+14.5%`) | **`12.31` / `7.55` / `6.74` / `6.49`** | **`85.92%`** (`2.97`) |
| **`Nemotron-3.5-30B (MXFP4 ref)`** ([`JSON`](benchmarks/results/nemotron_routecrack2_v31.json)) | `22.60` | `27.13` | **`28.20`** (`+24.8%`) | **`42.18` / `28.83` / `22.97` / `24.72`** | **`78.59%`** (`3.35`) |

Cold-cache `n=3` Cgroup v2 (`Swap=0`, parent host `drop_caches=3`): `Qwen3.8-MaxQ-64GB` (`60G` cap, `pgsteal=0`) **`8.78 ± 0.02` `N=1`** vs **`15.64 ± 0.05 agg / 22.00 W1`** (`48.35 GiB`); `Qwen3.8-MaxQ-32GB` (`28.5G` cap, `pgsteal=0`) **`10.00 ± 0.01` `N=1`** vs **`14.58 ± 0.32 agg / 15.31 W1`** (`28.26 GiB`); `Nemotron MaxQ-16GB` (`15G` cap) **`22.64 ± 0.03` `N=1`** (`0.22 GiB` refault; `RC2` `26.28 ± 0.19` page-cache reclaim); `DeepSeek-V4 MaxQ-v4` (`60G` cap) **`7.68 ± 0.01` `N=1`** / **`8.88 ± 0.25` `RC2`** via parent host page-cache reclaim (`>= 61 GiB` free needed on bare metal).

#### B. `v4.1.0` `SF1Bit-OCB` / `SLIM_TRUNK` & `v4.0.0` Physical Weight Elimination ([`v410 JSON`](benchmarks/results/v410_l3_ocb_slim_trunk.json) · [`v400 JSON`](benchmarks/results/v400_ddr5_weight_elimination.json))

| Workload / Model | Arm / Configuration | Verified Metrics | Notes |
| :--- | :--- | :--- | :--- |
| **`GLM-5.3-Flash 194.2B`** | `v4.1.0` `MODCHIP_SLIM_TRUNK=0` (Default) | **`9.01 tok/s`** `5p` / **`9.88 tok/s`** `wTG` | `-68.9%` `MAJFLT`, `0 B` swap |
| **`GLM-5.3-Flash 194.2B`** | `v4.1.0` `MODCHIP_SLIM_TRUNK=1` (Opt-in `IQ4_NL`) | **`12.09 tok/s`** `2w` / **`208.06 s`** wall | Lossy `-9.1%` wall (`1,727` vs `1,780` tok) |
| **`GLM-5.3-Flash 194.2B`** | `v4.1.0` `MODCHIP_SLIM_TRUNK=2` (Opt-in `Q5_K`) | **`9.98 tok/s`** `wTG` / **`12.83 tok/s`** `W2` | `77.6%` MTP acc, `7/7 PASS` |
| **`GLM-5.3-Flash 194.2B`** | `v4.0.0` `Smart-L3` `n_max=8` | **`9.41 tok/s`** `wTG` / **`11.43 tok/s`** `2w` | `-10.0s` wall vs `v3.5.0` `n_max=5` |
| **`Nemotron-24B REAP96`** | `v4.0.0` Untouched vs `Slim-V4` + `--sparse-relu2 full` + `SF1Bit` | **`25.47 tok/s`** (`+46.0%` orig) / **`33.73 tok/s`** (`+93.3%` `Slim-V4`) | Stock baseline `17.45 tok/s`, `0 B` swap |
| **`Qwen4-35B-A3B Q8-Smart`** | `v4.0.0` `Smart-L3` `n_max=8` | **`25.95 tok/s`** `wTG` / **`33.77 tok/s`** `2w` | `56/56 PASS`, `0.08%` drift |

#### C. `Qwen4-35B-A3B` (`v3.3.0` to `v3.5.0`) & `Inkling-2-Mini Monza-RS v3` (`v3.2.1` to `v3.2.2`)

- **`Qwen4-35B-A3B` ([`v3.3 JSON`](benchmarks/results/qwen4_35b_modchip_v33.json) · [`v3.4 JSON`](benchmarks/results/qwen4_35b_modchip_v34.json) · [`v3.5 JSON`](benchmarks/results/qwen4_glm53_sf1bit_v35.json)):** Zero-config `hc_* -> Q8_0` + `dsv4_hc_pre/post` lifts `pp512` from **`186.78`** to **`239.10 tok/s`** (`+28.0%`) and MMLU-300 to **`84.67%`**; `SealKV k2v2 + RC2` hits **`24.75 tok/s`** on `10,477`-tok NIAH (`PASS`), while `engram-MXFP4` hits **`85.67%`** MMLU-300 (`6.1176` WT2 PPL). Native `--loop-adapter` (`T=3`, `8,488` prompt tokens) runs at **`15.28 tok/s`** in **`11.74 GiB`** RSS, `--mtp-vocab-trim 65536` reaches **`17.90 tok/s`** (`+8.0%`), and `--sf1bit-lmhead both` drives `MaxQ-16GB` to **`44.02 tok/s`** (`+49.0%`; **`46.74 tok/s`** 5-probe `SealKV k4v2`; **`38.01 tok/s`** portable `AVX2` with `0 %zmm`), `Q8-Smart` to **`23.29 tok/s`**, and `GLM-5.3 194B` to **`8.07 tok/s`**.
- **`Inkling-2-Mini Monza-RS v3` ([`Fuse JSON`](benchmarks/results/inkling2_monza_v3_fuse_zen5_v321.json) · [`LoopCD JSON`](benchmarks/results/inkling2_monza_v3_loopcd_v322.json)):** Same-binary AVX-512 fusion + 16x8 VNNI GEMM lifts `pp512 / tg128` from **`92.98` / `10.40`** to **`227.43` / `13.29 tok/s`** (`13.87` at `-t 8` pinned); opt-in Apple `LoopCD` (`MODCHIP_LOOPCD_MODE=adaptive`) lifts 563 blind MC tasks from **`68.21%`** to **`71.58%`** (`p=0.0271`, vs **`62.88%`** negative-omega placebo `p=1.17e-5`) and the 60-task generation gate from **`91.67%`** to **`93.33%`** (`+1/-0` zero regressions), plus `93.0%` vs `78.0%` on `Italian Enterprise 200` (`4K` budget) and `79.7%` vs `74.9%` on `IFEval Strict 541`.

</details>

<details>
<summary><b>3. Historical `v3.0` Baseline &amp; `/dev/shm` Hybrid State Restore (`19 to 38.5 ms`)</b></summary>
<br/>

On `16` Zen 5 cores (`RC_TABLES_DIR=/nonexistent`, `--repack` ON): `Qwen3.8 MaxQ-64GB` `v3.0 draft-mtp` reaches `71.97 pp512 / 12.66 tg128` (`93.00%` accept, `45.08 GiB`), and `MaxQ-32GB` reaches `74.55 pp512 / 11.45 tg128` (`26.91 GiB`). Saving and restoring a 512-token `Qwen3.8` hybrid state (`233.14 MiB`) from `/dev/shm` completes in **`38.49 ms` avg (`19 ms` with `--ctx-checkpoints 0`)** vs `6.18s` cold prefill. Both modes are superseded by `RouteCrack 2.0` (`--spec-type routecrack2`) above.

</details>

---

<a id="what-is-new"></a>
## What Is New

### `v4.2.0` (`llama.cpp @ 0e66caddc` / `b13449`)
- **0-GPU CPU-RAM MoE Cache (`--moe-cache-cpu-mib`, `O_DIRECT`, `classlru`):** Runs disk-backed frontier MoE models much larger than host RAM inside a bounded 2 MiB-aligned anonymous slot bank (`MADV_HUGEPAGE`, `O_DIRECT` avoiding page-cache double buffering, `classlru` default eviction with `tinylfu`/`lru` overrides, prefill bypass with per-layer `MADV_DONTNEED` page release, and selective dense `CPU_REPACK` via `no_moe_repack`). On `DeepSeek-V4.1-Flash-1214` (`763.2B`, `213.45 GiB` on disk), runs inside `< 64 GiB` RAM (`59.08` to `61.57 GiB` `VmHWM`, `0 B` swap) at **`5.87 tok/s`** warm (`6.88` peak, `95.51%` hit rate, `-27.1%` NVMe I/O) with zero-RAM `RouteCrack 2.0`, and up to **`6.44 tok/s`** warm (**`8.16 tok/s`** 3s peak, `3/3` bit-exact `SHA-256` parity) with `DSpark + target SF1Bit`.
- **Natively Baked `SF1Bit` EOS/EOM Pinning, `96 MiB` Auto-OCB & Exact `DFlash`/`DSpark` Draft Head:** Merges Stage-2 pinning of `token_eos()`, `token_eot()`, `token_eom()`, `is_eog()`, and control tokens directly into [`patches/llama-modchip-v4.2.0.patch`](patches/llama-modchip-v4.2.0.patch) (no separate additive patch needed), raises the auto-OCB threshold to `96 MiB` so sub-96 MiB sign tables stay full-width without OCB approximation, and bypasses SF1Bit screening on masked-diffusion `DFlash`/`DSpark` draft heads while accelerating the target LM head.
- **Rebased Upstream `b13449` + Multi-Node RPC Cluster & Full `v4.1.1` Security Parity:** Rebases onto `ggml-org/llama.cpp @ 0e66caddc` (`b13449`, preserving `GGML_TYPE_PTQ1_0 = 143` alongside zero-collision `44`/`45`, `165/165` `test-llama-archs` PASS, `GLIBC <= 2.30`), ships the rebased multi-node RPC cluster patch ([`patches/modchip-rpc-cluster.patch`](patches/modchip-rpc-cluster.patch), `./modchip cluster`, [guide](docs/MULTI_NODE_CLUSTER.md)), and carries forward all `v4.1.1` gateway, launcher, and installer security hardening.

### `v4.1.1` (`c95c3a6d`, PRs #77 to #83)
- Enforces fail-closed non-loopback SSE gateway API keys, sanitizes GGUF metadata and generated launchers, pins the curl installer to commit SHAs, adds a CI check for `trust_remote_code=False`, guards `flake.lock`, and publishes `SECURITY.md` and `CONTRIBUTING.md`.

### `v4.1.0` Portable Engine & Core Stack (`v3.0` to `v4.1.0`)
1. **L3-Resident `SF1Bit-OCB` & Page-Cache Release (`v4.1.0`):** `SF1Bit-OCB` keeps large-vocabulary bitplanes in `18.9 MiB` of L3 cache, `MODCHIP_REPACK_RELEASE_MMAP=1` drops major disk faults by `68.9%`, fused AVX-512 `KDA` passes `98/98` checks, and `MODCHIP_SLIM_TRUNK=1|2` adds opt-in trunk slimming.
2. **Physical DDR5 Weight Elimination (`--sparse-relu2`, `Smart-L3`, `v4.0.1`):** 1-bit `W_up` screening plus column-major `W_down^T` sparse AXPY skips inactive ReLU MoE weights while freeing `6.00 GiB` of original mmap pages via `madvise(MADV_DONTNEED)`.
3. **Stockfish 2-Stage 1-Bit LM Head (`--sf1bit-lmhead`, `v3.5.0`):** Screens large vocabularies with XNOR+POPCNT and re-scores top-256/512 candidates in original precision.
4. **Native `Qwen4-35B-A3B`, `SealKV`, `--loop-adapter`, & `--ple` Engrams (`v3.3.0` to `v3.4.0`):** Adds AVX-512 Hyper-Connection kernels, auto `hc_*` `Q8_0` repacking, native `SealKV` on sparse attention, pure-CPU `--loop-adapter` (`B2+` pullback), and drop-in `--ple` engram shards.
5. **`Inkling-2-Mini` Panel GEMM, Fusion & Opt-In `LoopCD` (`v3.2.1` to `v3.2.5`):** Adds `16x8` AVX-512 and `8x4` AVX2/AVX-VNNI panel GEMMs, fused `Inkling-2` graph ops, and opt-in contrastive loop decoding (`LoopCD`).
6. **Quantized Split-KV & Native HARP-Cache v2 (`v3.2.0`):** Unlocks multi-thread Split-KV decode for `Q8_0/Q4_0` caches and adds an in-engine chained FNV-64 Radix cache with `/dev/shm` slot restore.
7. **`RouteCrack 2.0`, Zero-Collision ABI (`44`/`45`), & Zero-Copy `--repack` (`v3.0` to `v3.1.1`):** Preserves upstream `ggml` enums `41..43` untouched alongside `FRACTAL_64` (`44`) and `VQ3_64` (`45`), removes 3D MoE heap duplication, and drives speculation with an `832 B` L1 Micro-Arbiter.

---

## Supported Chips and Processor-Specific Optimizations

Microarchitectural tuning flags are documented in **[`docs/HARDWARE_OPTIMIZATIONS.md`](docs/HARDWARE_OPTIMIZATIONS.md)**:

| Processor / Platform | Verified Hardware | Active Optimizations | Guide / Ref |
| :--- | :--- | :--- | :---: |
| **AMD Zen 5 (`Desktop / Mobile / Server`)** | `Ryzen 9 9955HX`, `9950X`, `9800X3D`, `EPYC 9005` | AVX-512 (`VPDPBUSD`, `VPERMI2B`, `8-zmm` GDN), zero-copy `--repack`, `2MB` THP, `Smart-L3` NTA | [`HARDWARE_OPTIMIZATIONS.md`](docs/HARDWARE_OPTIMIZATIONS.md) |
| **AMD Multi-CCD (`Threadripper / EPYC`)** | `Threadripper PRO 7985WX` (`64C/128T`, `256 MB` L3) | Sysfs L3 CCD topology (`4C/CCD` stride `-t 32`, `111.6 tok/s`) | [Issue #1](https://github.com/synchopate/llama-modchip/issues/1) |
| **AMD 3D V-Cache + Radeon Vulkan Hybrid** | `7945HX3D` + `RX 9070 XT 16GB` (`RADV`) | `-ngl 99 --n-cpu-moe N`, Vulkan `SSM_SCAN` + `MXFP4` (`80.8 tok/s` at 256K) | [`FAQ.md`](FAQ.md) |
| **Windows 10/11 (`MinGW / MSVC + CUDA`)** | `9800X3D` (`1M` ctx), `i9-9900K/14900K` + RTX | Unified `windows/build_patched_engine.ps1` + `--n-cpu-moe` VRAM solver | [`docs/WINDOWS_PORT.md`](docs/WINDOWS_PORT.md) |
| **Apple Silicon (`M1 to M5`)** | `M5 Max`, `M4 Max/Pro`, `M3 Max`, `M1 Max` | Metal + NEON `SDOT` (`249.76` / `236.30 tok/s` `RC2` M4 Max `Nemotron`; `27.0` legacy `Fractal` M5 Max) | [`apple-silicon/README.md`](apple-silicon/README.md) |
| **ARM64 Cloud & Fedora Mini-PC** | `Graviton3 m7g.2xl`, `Ryzen 7 8745HS` (`GEEKOM A8`) | ARMv8.4-A `SDOT` (`44.97 tok/s`), Fedora CPU/Vulkan launcher | [`fedora/README.md`](fedora/README.md) |

Readiness check (2s, zero model download): `curl -sL https://raw.githubusercontent.com/synchopate/llama-modchip/v4.2.0/scripts/check_cpu_readiness.py | python3`

---

## Community CPU and Hybrid Leaderboard

Run **`./modchip bench`** (or **`windows\BENCHMARK_PC.bat`**) and **[Submit Your Scorecard](https://github.com/synchopate/llama-modchip/issues/new?template=cpu_benchmark_submission.yml)**:

| Hardware Platform (`CPU / SoC / Hybrid`) | Cores / Cache | Memory | Prefill (`tok/s`) | Decode Base | Decode Speculative | Contributor |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`DeepSeek-V4.1-Flash-1214` (`763.2B`, `v4.2.0`)** | `16C` (`AVX-512`) | `59.08` to `61.57 GiB` (`0 B` swap, NVMe `O_DIRECT`) | **`10.00 to 10.18`** (`653p`) | **`5.60 tok/s`** (`N=1`) | **`5.87 RC2 / 6.44 DSpark`** (`8.16` peak) | `@synchopate` |
| **Threadripper PRO 5955WX (`Qwen3.8 176.5B`)** | `16C/32T` (`AVX2`) | `126 GB` 8-Ch DDR4 (`0 GPU`) | **`67.64`** (`-t 15`) | **`21.88 tok/s`** | **`24.33 tok/s`** (`82.2%` `RC2`) | `@jbeckman1974` ([#75](https://github.com/synchopate/llama-modchip/issues/75)) |
| **Dual Xeon E5-2690 v4 (`Qwen3.8 176.5B`)** | `28C/56T` (`AVX2`, `-t 27`) | `126 GB` DDR4 (`46.66 GiB` RSS) | **`43.68`** (`-t 27`) | **`9.57 tok/s`** (`2432 ms`) | **`11.16 tok/s`** (`79.7%` `RC2`) | `@clarkshaeffer` ([#74](https://github.com/synchopate/llama-modchip/issues/74)) |
| **`Qwen3.8-MaxQ-64GB` on Zen 5 (`v3.1.1`)** | `16C` (`AVX-512`) | `60 GiB` cold cg (`48.35 GiB`, `pgsteal=0`) | **`72.0 to 100.1`** | **`8.78 ± 0.02 tok/s`** (`N=1`) | **`15.64 ± 0.05 agg / 22.00 W1`** (`15.34 / 21.38` uncapped) | `@synchopate` |
| **`Qwen3.8-MaxQ-32GB` on Zen 5 (`v3.1.1`)** | `16C` (`AVX-512`) | `28.5 GiB` cold cg (`28.26 GiB`, `pgsteal=0`) | **`101.3 to 112.9`** | **`10.00 ± 0.01 tok/s`** (`N=1`) | **`14.58 ± 0.32 agg / 15.31 W1`** | `@synchopate` |
| **`Inkling-2-Mini Monza-RS v3` (Zen 5)** | `16C` (`AVX-512`) | `14.34 GiB` GGUF (`0 GPU`) | **`227.43`** (`pp512`) | **`13.29 tok/s`** (`-t 16`) | **`13.87 tok/s`** (`-t 8` pinned) | `@synchopate` |
| **Apple M4 Max (`64 GB` Metal · `Nemotron Q4_0`)** | `16C + 40C Metal` | `64 GB` Unified | `23 ms TTFT` (~`451 pp`) | **`249.76 tok/s`** (`Stage 1`) | **`236.30 tok/s`** (`RC2`, `90.3%` acc) | `@jbeckman1974` ([#8](https://github.com/synchopate/llama-modchip/issues/8)) |
| **Threadripper PRO 7985WX (`Zen 4`)** | `64C/128T` (`8 CCDs`) | `256 GB` 8-Ch DDR5 (`0 GPU`) | **`386.00`** (`-t 32`) | **`73.84 to 80.14 tok/s`** | **`111.62 tok/s`** warm | `@aifartist` ([#1](https://github.com/synchopate/llama-modchip/issues/1#issuecomment-6595559921)) |
| **Threadripper 9960X (`Zen 5`, `VQ3-64`)** | `24C/48T` (`4 CCDs`) | `128 GB` 4-Ch DDR5 (`0 GPU`) | **`450.36`** (`-t 24`) | **`49.25 tok/s`** | **`54.43 tok/s`** | `@pedrosousabarreto` ([#40](https://github.com/synchopate/llama-modchip/issues/40#issuecomment-6916491282)) |
| **Ryzen 9 7945HX3D + RX 9070 XT (`Hybrid`)** | `16C` + `16 GB` Vulkan | `94 GB` DDR5 + `16 GB` VRAM | **`563.00`** (`256K`) | **`75.10 tok/s`** (`MXFP4`) | **`80.80 tok/s`** (`256K`) | Community ([`FAQ.md`](FAQ.md)) |
| **Ryzen 9 9955HX (`Zen 5` · `Nemotron 30B`)** | `16C/32T` (`64 MB` L3) | `74 GiB` (`0 GPU`) | **`241.0`** (`306.8` peak) | **`24.18 to 26.08 tok/s`** | **`28.20 agg / 42.18 W1`** / **`48.39 to 60.40`** (`M=7`) | `@synchopate` |
| **Apple M3 / M4 / M1 Max (`Metal`)** | `NEON + Metal` | `Unified` | **`860.13`** (`M4 Max`) | **`57.65 to 78.60 tok/s`** | **`71.31 to 78.60+ tok/s`** | `@austindixson` ([#24](https://github.com/synchopate/llama-modchip/pull/24)), `@khairullinr` ([#16](https://github.com/synchopate/llama-modchip/issues/16)) |
| **Apple M5 Max (`DSV4` legacy `Fractal`)** | `18C + 40C Metal` | `64 GB` LPDDR5X | **`169.40`** | **`27.00 tok/s`** (`tg128`) | **`20.70 to 23.60 tok/s`** | `@notactuallytreyanastasio` ([`dsv4-m5max.md`](apple-silicon/results/dsv4-m5max.md)) |
| **Apple M4 Pro (`14C+20C`)** | `24 GB` Unified | `0 Swap` (`128K`) | **`256.0 to 549.0`** | **`47.0 to 48.0 tok/s`** | **`49.0+ tok/s`** | `@jarorosFork` ([`apple-silicon/`](apple-silicon/README.md)) |
| **AWS Graviton3 `m7g.2xlarge`** | `8 vCPU` (`SVE-256`) | `31 GB` DDR5 (`0 GPU`) | **`101.67`** (`-t 8`) | **`41.05 tok/s`** | **`44.97 tok/s`** | `@gerchik` ([#2](https://github.com/synchopate/llama-modchip/issues/2)) |
| **EPYC 7402P / Ryzen 9950X3D / 9950X / 7950X** | `16–24C` (`AVX2/AVX-512`) | `62–128 GB` RAM (`0 GPU`) | **`58.4 to 158.73`** | **`7.93 to 27.29 tok/s`** | **`10.12 to 31.22 tok/s`** | `#6`, `#33`, `#5`, `#44/#45` |
| **Dual Xeon E5-2690 v4 / 5600X / 5700X / 125H / 5700U** | `6–28C` | `15–128 GB` RAM (`0 GPU`) | **`21.1 to 101.93`** | **`7.6 to 19.85 tok/s`** | **`10.4 to 21.58 tok/s`** | `#37`, `#17`, `#23`, `#18`, `#50` |
| **`DSV4-Flash 284B` (`9955HX` / `9800X3D` `1M`)** | `8–16C` (`Zen 5`) | `74 GiB` / `64 GB` DDR5 | **`21.3 to 44.36`** | **`6.80 tok/s`** (`N=1`) | **`7.79 agg / 12.31 W1`** | `@synchopate`, `@MR1KRAKEN` ([PR #27](https://github.com/synchopate/llama-modchip/pull/27)) |
| **`[Open]` Turin / Granite Rapids / Graviton4** | `16–192C` | `8–12 Ch` | Open Slot | `Qwen3.8` / `DS-V4 284B` | `RouteCrack 2.0` | **[Submit Run](https://github.com/synchopate/llama-modchip/issues/new?template=cpu_benchmark_submission.yml)** |

<details>
<summary><b>Repository Structure &amp; Source Compilation</b></summary>
<br/>

```text
llama-modchip/
├── modchip                                    # Unified CLI (setup | download-bin [--all-tools] | cluster | start | chat | bench | eval | web | claude | stop)
├── install.sh                                 # Zero-to-Running Installer (pinned HF SHAs, git integrity check)
├── release_manifest.json                      # Canonical Manifest (v4.2.0 artifacts, ABI 41..45 & 143, SHA-256s, benchmark links)
├── README.md / ARCHITECTURE.md / FAQ.md       # Overview, Systems Architecture & Engineering FAQ
├── RELEASE_NOTES.md                           # v4.2.0 & Historical Release Notes
├── llama.cpp/                                 # Engine source: llama.cpp b13500 (f35cbcac1) + llama-modchip v4.2.0 (multi-node RPC cluster included) + this fork, plain files
├── patches/                                   # The same tree as layers (scripts/fork_patches.py check|export)
│   ├── llama-modchip-v4.2.0.patch             # llama-modchip v4.2.0 onto llama.cpp @ 0e66caddc (b13449), byte-identical
│   ├── modchip-rpc-cluster.patch              # llama-modchip multi-node RPC patch, byte-identical
│   ├── fork/                                  # series, 0000 upstream b13449 -> b13500, 0001..0005 this fork's changes by area
│   └── archive/                               # Archived v3.0 to v4.1.0 & superseded additive patches
├── scripts/                                   # Builders (build_zen5_llama.sh builds the in-repo llama.cpp/, pins the b13129 UI), preflight checks, GGUF profiler, modchip_cluster.py, chat & readiness
├── speculative/                               # RouteCrack 2.0, L1 Micro-Arbiter, HARP Radix, & 3-ISA ASan/UBSan tests
├── gateway/sse_gateway.py                     # Fail-closed SSE Proxy + HARP-Cache + Dark-Mode Web HUD (:8787)
├── kv_cache/                                  # HARP-Cache & Entropy-Adaptive KV Compression + unit tests
├── apple-silicon/ | windows/ | fedora/        # Platform builders & launchers
├── paper/                                     # Technical paper PDF, LaTeX source, figures, & arXiv tarball
├── benchmarks/                                # Quality Gate reports, evaluators & raw JSON logs
└── docs/                                      # BENCHMARK_METHODOLOGY.md, MULTI_NODE_CLUSTER.md, model & hardware guides
```

The engine source is the plain-file [`llama.cpp/`](llama.cpp/) tree (`ggml-org/llama.cpp @ f35cbcac1` / `b13500` with llama-modchip v4.2.0 merged in, the multi-node RPC cluster code included; built as it is, no patch applied). [`patches/fork/`](patches/fork/README.md) keeps the same tree as layers (llama-modchip's patches byte-identical, the upstream bump, this fork's changes by area), checked by `scripts/fork_patches.py check`. Manual source compilation on Linux or macOS (binaries in `workspace/llama.cpp/build/bin`):
```bash
./scripts/build_zen5_llama.sh ./workspace/llama.cpp
```
On Windows (MinGW-w64 + CMake + Ninja, binaries in `windows/bin-modchip`):
```powershell
.\windows\build_patched_engine.ps1
```

</details>

---

## Ecosystem, Community & Acknowledgments

- **Ecosystem Integrations:** [`Andyyyy64/whichllm`](https://github.com/Andyyyy64/whichllm) ([#308](https://github.com/Andyyyy64/whichllm/pull/308)) and [`aiko-sudo/LoGPT`](https://github.com/aiko-sudo/LoGPT).
- **Community Coverage:** HN discussion ([50411961](https://news.ycombinator.com/item?id=50411961)), video explainers by [Alex Hitt](https://www.youtube.com/watch?v=xYkTbpmQkfA), [AgenticEngineering](https://www.youtube.com/watch?v=UElMOYuJN50), and [Weights Unlocked](https://www.youtube.com/shorts/p-niaZ33UUs), and articles on [ExplainX](https://explainx.ai/blog/llama-modchip-64gb-cpu-deepseek-fractal-gguf-inference-guide-2026), [Tech Bytes](https://techbytes.app/posts/llama-modchip-284b-deepseek-on-64gb-ram-no-gpu/), and [`dr-data/aigc-weekly`](https://github.com/dr-data/aigc-weekly/issues/20).
- **Models, Research & Contributors:** Baidu (`baidu/Unlimited-SVG`), Thinking Machines Lab (`thinkingmachines/Inkling-2-Mini`), Qwen Team (`Qwen/Qwen3.8-Flash-Next`), DeepSeek AI (`deepseek-ai/DeepSeek-V4-Flash-0731`), NVIDIA (`NVIDIA-Nemotron-3.5-30B-A3B`), `ggml-org/llama.cpp`, `@antirez`, `AtomicChat/dsv4-eval-artifacts`, `@sliderforthewin`, `@HanaLLM`, `@abdelkareemkobo`, and contributors `@notactuallytreyanastasio`, `@austindixson`, `@PStarH`, `@MR1KRAKEN`, `@jarorosFork`, `@pedrosousabarreto`, `@aifartist`, `@kevinblo`, `@khairullinr`, `@jbeckman1974`, `@Joesepf`, `@xma`, `@clarkshaeffer`, `@MarlinMr`, `@aldonation-gif`, `@gerchik`, `@AdamKlob`, `@nadams`, `@zolxcore`, `@arch-btw`, `@alexander-jung`, `@germanpsycho`, `@armadillu`, `@mkesper`, `@JamesStallings`, `@ELO-I`, `@Mammux`, and `@lawsochi`.

---

<div align="center">

**[Benchmark Methodology (`docs/BENCHMARK_METHODOLOGY.md`)](docs/BENCHMARK_METHODOLOGY.md)** · **[Release Notes (`RELEASE_NOTES.md`)](RELEASE_NOTES.md)** · **[Architecture (`ARCHITECTURE.md`)](ARCHITECTURE.md)** · **[Hardware Matrix (`docs/HARDWARE_OPTIMIZATIONS.md`)](docs/HARDWARE_OPTIMIZATIONS.md)** · **[FAQ (`FAQ.md`)](FAQ.md)**

</div>
