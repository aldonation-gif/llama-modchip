# Multi-Node CPU/Hybrid Cluster Guide (`./modchip cluster`)

Pool RAM across **2 or more ordinary machines** over standard **1 Gbps Ethernet** (or encrypted SSH tunnels) to run large Mixture-of-Experts GGUF models (`176.5B` Qwen3.8, `284B` DeepSeek-V4, `30B` Nemotron, `FRACTAL_64` / `VQ3_64` custom types `44/45`) that do not fit in a single PC's memory.

---

## 1. Architecture & Why Pipeline Split + Coordinator Pinning Wins on 1 Gbps Office LAN

When pooling RAM across heterogeneous consumer PCs (e.g., `64 GB + 32 GB`, `32 GB + 32 GB`, or `32 GB + 32 GB + 16 GB`) over a real Gigabit LAN (`~940 Mbps` TCP payload, `0.3–0.5 ms` switch RTT):

1. **Layer/Pipeline Split (`-sm layer`, default) with Anchored Coordinator Pinning:**
   - The coordinator holds `token_embd.weight`, `output_norm.weight`, `output.weight`, any trailing NextN/MTP layers (`blk.<trunk_layers>..blk.<total_layers-1>` from GGUF `<arch>.nextn_predict_layers`, e.g., `blk.48` on 49L Qwen3.8 or `blk.61` on 62L DeepSeek+MTP), plus its proportional share of transformer trunk layers.
   - Each worker holds its RAM-proportional share of remaining trunk layers (supports **2–16** workers and **asymmetric RAM** without offline re-bundling!).
   - **Critical bandwidth fix (`-ot '^output\.weight$=CPU' -ot '^output_norm\.weight$=CPU'`):** Vanilla `llama.cpp` RPC with `-ngl` offloads `output.weight` to the last worker, forcing **~512–970 KiB of raw `F32` logits** back over Ethernet on *every token* (and **4–6 MiB/pass** under multi-token speculation — stalling 1 Gbps links!). Pinning the LM head and MTP head locally cuts return wire traffic dramatically (**~167x** on small-`d_model` 0.5B models and **~10x–60x** on giant MoEs with `d_model = 4096–7168`, down to `3.5–28 KiB` per hidden state) while keeping **`SF1Bit-OCB`** and **`RouteCrack 2.0` MTP** local on the coordinator CPU.
   - **`RouteCrack 2.0` Speculative RTT Amortization:** Verifying 4–6 draft tokens in a single batched forward pass pays the stage-boundary network RTT **once for 4–6 tokens**, reducing effective network overhead on 1 Gbps Ethernet to `< 0.3 ms/token` (`< 1%` of a `60–140 ms` giant-MoE forward pass).
   - **Native `FRACTAL_64` (`44`) & `VQ3_64` (`45`) Speed on Workers:** Both custom `llama-modchip` quantization formats dispatch through direct AVX-512 / AVX2 / NEON `ggml-cpu` SIMD kernels without requiring `CPU_REPACK` (`tensor->extra`), so workers run them at full native speed.

2. **Optional 2-Node Tensor Parallelism (`-sm tensor`):**
   - Supported on compatible architectures (e.g., Qwen/Llama dense & MoE; **not** Mamba-2/SSM hybrids like `nemotron_h_moe`).
   - Uses direct host-CPU `poll()`-driven full-duplex pairwise AllReduce with startup wire-mode negotiation (`MODCHIP_RPC_ALLREDUCE_WIRE=auto|f32|bf16|q8` set on workers via `./modchip cluster worker --allreduce-wire ...`; mismatched or hybrid CPU+GPU worker pairs negotiate safely back to `f32`/`auto` without deadlocking):
     - `auto` (default): exact `F32` decode (`bf16` for large prefill `ne >= 32768`).
     - `f32`: always exact `F32`.
     - `bf16`: symmetric `BF16` wire (`2.0x` less wire bytes, bit-identical across both ranks).
     - `q8`: overflow-safe symmetric `66 B / 64 floats` (`3.88x` less wire bytes, Carillon-inspired 1 Gbps LAN wire format, bit-identical across both ranks).
   - **Topology note:** `-sm tensor` requires direct worker-to-worker TCP AllReduce sockets (`port + 1000`), so it requires direct LAN (`--workers` + `--token-file`) or WireGuard/Tailscale — it is **not** compatible with coordinator-only `--ssh-workers` tunnels (`cluster start` fails fast if both are combined).
   - Best only when both machines have equal RAM, compatible architecture, and very low RTT (`< 0.15 ms`) or high single-node compute (`> 100 ms/tok`). On real office Gigabit switches (`0.35–0.5 ms` RTT), `-sm layer` + Coordinator Pinning + `RouteCrack 2.0` is strictly lower-latency and works on every model and heterogeneous cluster topology.

### Comparison vs Specialized Ring Engines (e.g. `carillon`)

| Dimension | `llama-modchip` Multi-Node Cluster (`-sm layer` / `-sm tensor`) | `carillon` (Rust TP Ring) |
|---|---|---|
| **Supported Models** | Any GGUF (`Qwen3.8`, `DeepSeek-V4`, `GLM-5.3`, `Nemotron`, `Qwen4`, `FRACTAL_64`, `VQ3_64`) | Hardcoded `Qwen3.6-35B-A3B` (custom offline bundles) |
| **Cluster Topology** | Any node count (`2, 3, 4, ...`), heterogeneous RAM (`64 + 32 + 16 GB`) | Power-of-two homogeneous rings (`2, 4, 8, 16`) only |
| **Single-User Speedup** | Pools RAM with `< 1%` LAN overhead (`-sm layer`) + `RouteCrack 2.0` speedup | Scales aggregate bandwidth across `N` equal nodes on low-RTT (`< 50 us`) fabrics |
| **Offline Repackaging** | Zero — reads standard GGUF directly (worker `-c` caches tensors on disk after 1st load) | Requires `70–91 GB` offline bundle conversion |
| **Security** | Fail-closed: SSH tunnel (encrypted) or mutual HMAC-SHA256 challenge-response + `GGML_OP_CUSTOM` remote execution blocked | Per-link `AES-128-GCM` UDP + Ed25519 manifest seals |

---

## 2. Security Hardening (`patches/modchip-rpc-cluster.patch`)

Upstream `llama.cpp` RPC is unauthenticated and unsafe on any network. `llama-modchip`'s hardened RPC patch enforces **fail-closed** security in C++ (`ggml/src/ggml-rpc/rpc-auth.h`, `ggml-rpc.cpp`, `tools/rpc/rpc-server.cpp`, `common/arg.cpp`):

1. **Fail-Closed Non-Loopback Bind Gate:** Both `ggml-rpc-server` and client `--rpc` **refuse** non-loopback endpoints (`0.0.0.0`, LAN IPs, hostnames) unless a `>= 32`-character pre-shared key is loaded from a `chmod 0600` regular file (`--auth-token-file` / `MODCHIP_RPC_TOKEN_FILE`) or `MODCHIP_RPC_TOKEN`. Symlinks, FIFOs (`O_NONBLOCK` + `fstat`), oversized files (`> 4096 B`), and group/world-readable token files (`mode & 0077 != 0`) are rejected, and in-memory token buffers are wiped via RAII `secure_zero`.
2. **Domain-Separated Mutual HMAC-SHA256 Challenge-Response (`MODCHIP_RPC_AUTH_V1`):** Fresh 256-bit OS CSPRNG nonces from both client and server on every RPC connection (`modchip-rpc-v1:rpc:*`) and peer-to-peer `comm_init` socket (`modchip-rpc-v1:comm:*`), verified in constant time under a monotonic 5-second total Slowloris deadline. The PSK never travels in plaintext.
3. **Eliminates Upstream `GGML_OP_CUSTOM` Remote Function-Pointer Execution:** Never leaks host function pointers over the wire; `rpc_server::supports_op()` safely returns `0` for `GGML_OP_CUSTOM` / `GGML_OP_MAP_CUSTOM1/2/3` without dropping the connection (so local CPU custom ops like SealKV / Sparse-Up / Inkling-2 stay cleanly on the coordinator), while `rpc_server::graph_compute()` and all execution paths hard-reject custom ops.
4. **No Silent Local Fallback & Signal Resilience:** If `--rpc` fails to connect or authenticate, `llama-server` / `llama-cli` aborts cleanly rather than silently loading a giant model onto the coordinator alone. `ggml-rpc-server` ignores `SIGPIPE` and uses `MSG_NOSIGNAL`/`SO_NOSIGPIPE` so abrupt disconnects never terminate the worker daemon.
5. **Threat Model & Transport Confidentiality (Read Carefully):**
   - **Mode A (`--ssh-workers`, Recommended):** Full transport **encryption + authentication + integrity** via OpenSSH; workers bind strictly `127.0.0.1`.
   - **Mode B (`--workers` + `--token-file`):** Provides strong **connection admission authentication** on a **trusted switched LAN** (preventing unauthorized hosts from connecting or executing tensors). Post-handshake TCP RPC frames are **plaintext** (unencrypted and unauthenticated per-frame). On untrusted/shared Wi-Fi or routed networks, use **Mode A (SSH tunnels)** or run Mode B inside **WireGuard / Tailscale** for full per-packet encryption.

---

## 3. Quickstart

### Step 1: Build with RPC Support on Coordinator & Workers

```bash
GGML_RPC=ON bash scripts/build_zen5_llama.sh workspace/llama.cpp
mkdir -p workspace/bin
cp -f workspace/llama.cpp/build/bin/llama-server workspace/bin/llama-server-nemotron
cp -f workspace/llama.cpp/build/bin/ggml-rpc-server workspace/bin/ggml-rpc-server
```

### Mode A (Recommended — Encrypted + Authenticated via Managed SSH Tunnels)

On **each worker PC** (binds strictly to `127.0.0.1` — zero LAN ports exposed!):

```bash
./modchip cluster worker --port 50052
```

On the **coordinator PC**:

```bash
# 1. Inspect RAM split & 1 Gbps LAN latency budget
./modchip cluster plan \
  --model workspace/models/qwen38-maxq-64gb/Qwen3.8-Flash-Next-MaxQ-64GB-00001-of-00002.gguf \
  --workers worker1.lan:50052=32 --offline

# 2. Launch cluster over encrypted SSH tunnels (+ local SSE Gateway on 127.0.0.1:8787)
./modchip cluster start \
  --model workspace/models/qwen38-maxq-64gb/Qwen3.8-Flash-Next-MaxQ-64GB-00001-of-00002.gguf \
  --ssh-workers alice@worker1.lan:50052

# 3. Chat, Web UI, or Claude Code as usual!
./modchip chat
./modchip cluster status
./modchip cluster stop
```

### Mode B (Direct Trusted LAN — Mutual HMAC-SHA256 Admission Auth)

> **Security Note:** Mode B authenticates connection admission over a trusted switched LAN (post-handshake TCP RPC frames are plaintext). For full transport encryption on untrusted networks, use Mode A above or run Mode B over WireGuard / Tailscale.

Generate a 256-bit PSK (`chmod 0600`) and copy it securely (`scp -p`) to every worker:

```bash
./modchip cluster keygen
ssh alice@worker1.lan 'mkdir -p ~/llama-modchip/workspace/run/cluster && chmod 700 ~/llama-modchip/workspace/run/cluster'
scp -p workspace/run/cluster/rpc.token alice@worker1.lan:~/llama-modchip/workspace/run/cluster/rpc.token
```

On the **worker PC** (replace `198.51.100.10` with your worker's LAN IP):

```bash
./modchip cluster worker --host 198.51.100.10 --port 50052 \
  --token-file workspace/run/cluster/rpc.token
```

On the **coordinator PC**:

```bash
# Verify auth, RAM, and real LAN RTT
./modchip cluster doctor --workers 198.51.100.10:50052 \
  --token-file workspace/run/cluster/rpc.token

# Launch cluster
./modchip cluster start \
  --model workspace/models/qwen38-maxq-64gb/Qwen3.8-Flash-Next-MaxQ-64GB-00001-of-00002.gguf \
  --workers 198.51.100.10:50052 \
  --token-file workspace/run/cluster/rpc.token
```

> **Tip:** Workers enable local tensor disk caching (`-c`) by default. The first model load streams worker weights over Gigabit Ethernet (~118 MB/s); subsequent restarts hit the worker's local disk cache in seconds.
