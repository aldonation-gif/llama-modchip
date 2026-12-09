# RouteCrack 2.0 + Stockfish-PVS: Unified 3-Method Speculative Decoding & L1 Micro-Arbiter

*Navigation: [Back to Overview (`README.md`)](../README.md) · [Technical Paper (`ARCHITECTURE.md`)](../ARCHITECTURE.md) · [Technical FAQ (`FAQ.md`)](../FAQ.md)*

---

## 0. `RouteCrack 2.0` (`--spec-type routecrack2`) — Unification of All Three Speculative Families

Starting in **`llama-modchip v3.1.0`**, **`RouteCrack 2.0`** ([`speculative/cpp/rc_routecrack2.h`](cpp/rc_routecrack2.h) + [`speculative/cpp/rc_arbiter_l1.h`](cpp/rc_arbiter_l1.h)) unites **all three** orthogonal speculative mechanisms under a single `832 B` (`13` cache lines) L1d-resident `10 -> 16 -> 1` ClippedReLU micro-network (**`RouteCrack 2.0 L1 Micro-Arbiter`**, `< 250 ns/step` on AVX-512 / AVX2 / ARM64 NEON):

1. **Method 1 — Native `NextN MTP` Neural Anchor (or `RCPredictor` 6-Engine Ensemble on Non-MTP Models)**:
   - On MTP-equipped models (`Qwen3.8-Flash-Next` `blk.48`), runs 1 single-token MTP decode at `d = 0` (`p_top1`, `p_margin`, `top4_mass`) instead of blind multi-step `lm_head` chaining, with an optional confidence-gated neural stem probe (`d = 1..2`) only when symbolic suffix continuation is absent and `p_surv` exceeds `stem_probe_q0_min`.
   - On non-MTP models (`NVIDIA-Nemotron-3.5-30B-A3B` and `DeepSeek-V4-Flash-0731` `284B`), runs `RC2PredictorHub` (`8-level FNV-64 Cascade + 300 Hot Rules + 11,382 Macro Chains` when `n_vocab == 131072`, plus prompt-warmed `Online RCTrie v2 + Multi-Order PPM + Skipgram` across arbitrary vocabulary sizes up to `248K`).
2. **Method 2 — `O(1)` Indexed Two-Zone `40K` Suffix Copy (`16K` Hot Zone + `24K` Prefix Zone)**:
   - Replaces linear backward context scans with an `O(1)`-undoable 3-gram hash-chain index (`head_all` + `head_prefix`, `< 100 ns` at `64K` context). Supports **Draftless Fast-Path Bypass** (skipping the `d = 0` MTP `lm_head` pass completely on strong `k >= 6` Hot / `k >= 7` Prefix matches) and **Post-Anchor Suffix Extension** (`[..., id_last, t_0] -> [t_1 .. t_4]`), resolving `> 90%` of suffix collisions.
3. **Method 3 — `Stockfish-PVS` Multi-Order Zobrist TT (`tt6/tt5/tt4/tt3`) + 28-Bit Tagged Mode Refutation**:
   - Tracks live target-model verifications and refutations via 64-bit Zobrist keys (`tt6`, `tt5`, `tt4`, `tt3`) plus a collision-free 2KB 28-bit tagged token-mode refutation table (`tok_refute_table`), immediately halting raw `\n` suffix copies inside JSON string tool arguments while promoting verified MTP / Cascade Top-4 alternatives.
4. **Hardware-Calibrated `RouteCrack 2.0 L1 Micro-Arbiter` (`rc_arbiter_l1.h`, `832 B` per profile)**:
   - Evaluates 10 step features (`mtp_p1`, `mtp_margin`, `suffix_match_len`, `suffix_hit_count`, `zone_is_hot`, `sf_tt_wins`, `sf_tt_history`, `depth_d`, `recent_accept_ema`, `is_structural_tok`) inside `rc2_l1::predict_accept_prob()` and appends token `d` iff marginal expected `tokens / ms` strictly improves under three automatic hardware profiles:
     - `kRC2DefaultArbiter`: Native `NextN MTP` models (`Qwen3.8-Flash-Next` `64GB` & `32GB`)
     - `kRC2DraftlessArbiter`: Fast/medium non-MTP Mamba-2+MoE models (`NVIDIA-Nemotron-3.5-30B-A3B` `16GB`)
     - `kRC2HeavyMoEDraftlessArbiter`: Bandwidth-bound `> 35 GiB` 256-expert MoE models (`DeepSeek-V4-Flash-0731` `284B`)

### Verified `v3.1.1` Head-to-Head Results Across All 3 Flagship Families (16C Zen 5, `0 GPU`, `T = 0`)

Raw JSON transcripts: [`qwen38_routecrack2_v31.json`](../benchmarks/results/qwen38_routecrack2_v31.json), [`dsv4_routecrack2_v31.json`](../benchmarks/results/dsv4_routecrack2_v31.json), [`nemotron_routecrack2_v31.json`](../benchmarks/results/nemotron_routecrack2_v31.json).

| Model Family | Pure `N=1` (`none`) | `v3.0` Default | **`RouteCrack 2.0` (`v3.1.1`)** | `W1` / `W2` / `W3` / `W4` (`tok/s`) | Accept (`Mean Len`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.8-Flash-Next-MaxQ-64GB`** (`176.5B`, MTP) | `8.67 t/s` (`8.50/8.68/8.68/8.68`) | `13.94 t/s` (`draft-mtp`: `16.61/16.84/13.24/10.76`) | **`15.34 tok/s`** (`+77.0%` vs `N=1`, `+10.1%` vs `v3.0`) | **`21.38` / `17.38` / `12.63` / `12.78`** | **`79.95%`** (`3.66`) |
| **`DeepSeek-V4-Flash MaxQ-v4`** (`284.3B`, Heavy-MoE) | `6.80 t/s` (`6.48/6.70/6.90/7.01`) | `7.73 t/s` (`ngram-map-k`: `11.90/7.39/6.74/6.55`) | **`7.79 tok/s`** (`+14.5%` vs `N=1`, `+0.84%` vs `v3.0`) | **`12.31` / `7.55` / `6.74` / `6.49`** | **`85.92%`** (`2.97`) |
| **`Nemotron-3.5-30B (Fractal-MXFP4)`** (`30B`, Mamba-2) | `22.60 t/s` (`22.20/22.57/22.69/22.61`) | `27.13 t/s` (`ngram-map-k`: `42.54/26.08/22.65/23.80`) | **`28.20 tok/s`** (`+24.8%` vs `N=1`, `+3.96%` vs `v3.0`) | **`42.18` / `28.83` / `22.97` / `24.72`** | **`78.59%`** (`3.35`) |

---

## 1. Cost Model of Speculative Decoding on CPU Sparse MoE + Hybrid Mamba-2

Standard speculative decoding literature assumes GPU tensor cores where verifying a batch of $D$ drafted tokens costs nearly the same wall-clock time as generating $1$ token ($T_{\text{batch}}(D) \approx T_1$). On a CPU running a Sparse MoE + Hybrid Mamba-2 model (`Nemotron-3.5-30B-A3B`), two hardware constraints change the cost equation:

1. **Marginal MoE Expert Routing Cost ($+0.30 \times T_1$ per drafted token)**:
   Even though 1 token activates `4–6` routed experts + `1` double-width shared expert per MoE layer (`~1.4–1.8 GB`), a batch of $D$ distinct drafted tokens does not always route to the exact same experts in every layer. Across 16 Zen 5 physical cores, verifying a batch of $D$ drafted tokens costs empirically:
   $$T_{\text{batch}}(D) \approx T_1 \cdot (1 + 0.30 \cdot D)$$
2. **Mamba-2 Recurrent State Rollback Penalty (`slot.spec_ckpt`)**:
   Unlike Transformer GQA KV caches (where rejecting a drafted token is a zero-copy `n_past` pointer decrement), Mamba-2's recurrent state tensor (`~18.4 MB` across 23 Mamba-2 SSM layers) must be restored from `slot.spec_ckpt` (`~0.28 ms` `memcpy`) and replayed (`slot.spec_is_replay = true`) whenever any drafted token is rejected (`n_rollback > 0`).

Therefore, the **Net Wall-Clock Speedup (`WallGain`)** and **Mamba-2 State Efficiency (`MambaGain`)** over a sequence of tokens follow:
$$\text{WallGain} = A - 0.30 \cdot D = 0.70 \cdot A - 0.30 \cdot W_{\text{wasted}}$$
$$\text{MambaGain} = A - 0.50 \cdot N_{\text{rollbacks}}$$
where $D$ is total drafted tokens, $A$ is accepted tokens, and $W_{\text{wasted}} = D - A$ is rejected (wasted) draft tokens.

> [!IMPORTANT]
> **Why Unconditional Horizon Extension ($M=5 \to M=7$) Degrades Speed Without Search Pruning:**
> If a drafter extends every N-gram match to $D=7$ tokens and the target model rejects token $2$, the CPU still pays the MoE expert routing cost for tokens $3, 4, 5, 6, 7$ ($5 \times 0.30 \cdot T_1 = 1.50 \cdot T_1$ wasted) plus a Mamba-2 state rollback.
> Extending the horizon to **$M=7$ (`batch = 8` tokens)** only when `Stockfish-PVS` + `RouteCrack` confirm a Singular Extension yields **98.2%–98.7% marginal acceptance**, lifting live burst throughput from **`45.4 tok/s` to `60.40 tok/s` (`mean len = 6.90`)** with **zero additional wasted tokens**.

---

## 2. `Stockfish-PVS` Architecture (`speculative/cpp/rc_stockfish.h` + `ngram-map.cpp`)

Instead of treating speculative drafting as a static lookup table, **`StockfishDrafter`** ([`speculative/cpp/rc_stockfish.h`](cpp/rc_stockfish.h)) + [`speculative/cpp/ngram-map.cpp`](cpp/ngram-map.cpp) combine **Zobrist Transposition Tables + History Gravity + 1-Ply Quiescence Lookahead**:
- The **Context State** is hashed via **64-bit SplitMix64 Zobrist Keys** (`zhash`) across 5-gram, 4-gram, and 3-gram suffixes.
- **Move Generation** is provided by the Two-Zone In-Context Matcher (`16K Hot + 24K Prefix`) and the 6-engine `RouteCrack` statistical cascade ([`speculative/cpp/rc_predictor.h`](cpp/rc_predictor.h)).
- **Search Verification Feedback (`StockfishDrafter::observe`)**: On every subsequent `llama-server` forward pass, `StockfishDrafter` compares the sequence of tokens it drafted (`last_draft[0..d]`) against the actual tokens committed by the target model (`inp` delta):
  - Every **accepted token** (`actual == drafted`) increments `wins` in the multi-horizon Zobrist Transposition Tables (`tt5`, `tt4`, `tt3`) and boosts `history` via the **Stockfish History Gravity formula (`h += bonus - h * |bonus| / 512`)**.
  - Any **rejected token** (`actual != drafted`) records `drafted` as `refuted_move`, promotes `actual` as `best_move` in `tt5/tt4/tt3`, and penalizes the refuted entry (`-128` to `-224`).

### L2 Cache Footprint (Zero L3 Cache Pollution)
| `StockfishDrafter` Component (`rc_stockfish.h`) | Entries | Size in RAM / Cache | Role in Speculative Search |
| :--- | :---: | :---: | :--- |
| **5-Gram Zobrist Transposition Table (`tt5`)** | $4,096 \times 16\text{B}$ | **`64 KB`** | Exact 5-gram verification history (`key32`, `best_move`, `refuted_move`, `history`, `wins`, `total`) |
| **4-Gram Zobrist Transposition Table (`tt4`)** | $4,096 \times 16\text{B}$ | **`64 KB`** | 4-gram verification & Top-4 cascade disambiguation |
| **3-Gram Zobrist Refutation Table (`tt3`)** | $4,096 \times 16\text{B}$ | **`64 KB`** | Immediate 3-gram refutation guard on single-hit in-context matches |
| **Total `StockfishDrafter` Working Set** | $3 \times 4,096$ | **`192 KB` (`< 19%` of Core 0's 1 MB L2)** | **100% L2-resident (`< 3 µs/step`), zero L3 cache eviction** |

---

## 3. Four `RouteCrack` Techniques Enabled by `Stockfish-PVS v2 (M=7)`

Across 121 experiments on 5 models (`Nemotron-3.5-30B-A3B`, `Qwen3-30B-A3B`, `Qwen2.5-Coder-32B`, `DeepSeek-V2-Lite`, `GPT-2`), we evaluated **96 distinct draftless prediction techniques** (summarized in Section 5). Several high-recall techniques could not previously be enabled in production because static predictors made correlated errors or lacked an online refutation filter.

Integrating `StockfishDrafter` enabled **4 techniques** in [`speculative/cpp/ngram-map.cpp`](cpp/ngram-map.cpp):

### 1. Technique #1: Online Session Context Trie v2 Rescue (Fixing `k=1` Cascade Shadowing)
- **Problem**: In `query_rc_nolock()`, the 8-level FNV-64 Hash Cascade (`hc_top4_k10..k1.bin`) was queried first in an `if (casc_tok >= 0)` block, while the Online Session Trie (`rc_trie_v2.h`) sat in the `else if (trie_tok >= 0)` branch. Because `hc_top4_k1.bin` covers **99.9%** of vocabulary contexts, `casc_tok >= 0` was true **99.9% of the time**—even when the cascade fell back to `k=1..3` with low certainty (`out_cert < 84`) that subsequently failed the certainty gate, making the Online Session Trie unreachable.
- **Resolution (`query_rc_nolock()` in [`cpp/ngram-map.cpp`](cpp/ngram-map.cpp))**: Whenever the static cascade fails to reach the `d=0` certainty gate (`out_cert < 84`), `ngram-map.cpp` checks whether the Online Session Trie has a deep repeated match (`trie_depth >= 4 && trie_obs >= 4 && trie_conf >= 0.92`) that is either confirmed by the Stockfish Zobrist TT (`tt5`/`tt4`) or backed by `trie_depth >= 6 && trie_obs >= 5 && t_agree >= 3`, and is not refuted by `tt5`, `tt4`, or `tt3`.
- **Measured Precision (`77,456` Nemotron tokens)**: Rescues **`832` tokens** that previously produced zero draft at **`92.19%` accuracy (`767 / 832` accepted)**.

### 2. Technique #2: Top-4 Hash Cascade Disambiguation via Orthogonal Zobrist TT
- **Problem**: All 8 offline cascade tables (`hc_top4_k10..k1.bin`, `26.7 MB`) store **4 ranked candidates (`ent.pred[0..3]`, `ent.conf[0..3]`)** per bucket. Across held-out corpora, Top-1 accuracy is `48.4%` while Top-4 accuracy is **`64.5%` (`+16.1%` gap)**. Promoting `ent.pred[1..3]` using PPM or Trie alone yielded `+0.0%` net gain because static predictors trained on the same token distribution make correlated errors.
- **Resolution (`query_rc_nolock()` Top-4 scan in [`cpp/ngram-map.cpp`](cpp/ngram-map.cpp))**: `StockfishDrafter`'s Zobrist Transposition Table (`tt5`, `tt4`) is populated solely by target-model verifications in the active conversation. When `ent.pred[0]` has been refuted in the current context (`tt5->refuted_move == pred[0]` or `tt4->refuted_move == pred[0]`) or has `casc_conf < 80`, `ngram-map.cpp` scans `ent.pred[1..3]` (`conf >= 20`): if a secondary candidate is both the verified `best_move` in `tt5`/`tt4` (`tt5 wins >= 3` or `tt4 wins >= 4`) and supported by Online Session Trie + PPM, it is promoted to primary candidate.

### 3. Techniques #5 & #89: `RCMacroCodebook` Multi-Token Chains (`macro_codebook.bin`)
- **Problem**: [`speculative/cpp/rc_build_tables.cpp`](cpp/rc_build_tables.cpp) extracts **11,382 multi-token Nemotron sequences** into `macro_codebook.bin`. Firing a multi-token macro without per-step refutation tracking risked multi-token Mamba-2 rollbacks.
- **Resolution (`active_macro` latching in [`cpp/ngram-map.cpp`](cpp/ngram-map.cpp))**: During Stage 2 drafting, when `pred.macro` matches at `k ∈ {6, 5}` and its opening token matches the verified `d=0` move, `active_macro` is latched across subsequent plies as long as `tt5/tt4/tt3` has no refutation on each ply.
- **Measured Precision (`77,456` Nemotron tokens)**: Conditional accuracy along the 4-token macro chain is **`91.81%` (`c1`: `852/928`) $\to$ `95.54%` (`c2`: `814/852`) $\to$ `96.44%` (`c3`: `785/814`)**.

### 4. Techniques #17 & #73: Singular Horizon Extension ($M=5 \to M=7$) & `true_consensus_hits` Fix
- **Problem**: Two bugs in `eval_match()` (`ngram-map.cpp`) previously prevented extending the in-context draft horizon beyond `M=5`:
  1. Secondary suffix occurrences incremented `hits++` even when `k + 1 < best_k` without checking continuation agreement.
  2. Secondary matches with `k >= best_k && agree > 0` overwrote `consensus_len = agree` instead of taking `std::min(consensus_len, agree)`.
- **Resolution (`eval_match()` in [`cpp/ngram-map.cpp`](cpp/ngram-map.cpp))**:
  1. Separated `true_consensus_hits` (incremented only when at least 2 distinct context occurrences agree on continuation tokens) and computed `consensus_len = std::min(consensus_len, agree)` up to `7` tokens (`--spec-ngram-simple-size-m 7`, `batch = 8` tokens).
  2. Normal matches keep `base_m` (`1..5` tokens); when `(best_k >= 7 && true_consensus_hits >= 2)` or `best_k >= 10`, Singular Horizon Extension extends up to `max_m = 6..7` tokens provided each extended token $i \ge \text{base\_m}$ is confirmed by `RouteCrack` (`rc_agree >= req_agree`) or `tt5`/`tt4` and unrefuted.
- **Measured Precision (`77,456` Nemotron tokens)**: On steps `6` and `7` gated by `true_consensus_hits >= 2` + Stockfish TT, marginal token acceptance is **`98.18% – 98.74%`**.

---

## 4. Verification Benchmarks: Held-Out `77,456`-Token Ablation & Live Production Telemetry

### A. Combined Two-Zone + `RouteCrack` Held-Out Ablation (`speculative/cpp/test_synergy.cpp`, `77,456` Nemotron-3.5 Tokens)

| Speculative Configuration (Combined Two-Zone + `RouteCrack`) | Drafted ($D$) | Accepted ($A$) | Wasted ($W$) | Draft Accept % | 0-Rollback Steps | Mamba-2 Rollbacks | **`WallGain` ($A - 0.3D$)** | **`MambaGain` ($A - 0.5\text{RB}$)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. `RouteCrack Baseline` (`M=5`, No Stockfish)** | `12,007` | `9,453` | `2,554` | `78.73%` | `77.20%` | `1,695` | `5,850.9` | `8,605.5` |
| **1. `Stockfish-PVS v1` (`M=5`, Pruning Only)** | `11,956` | `9,471` *(+18)* | `2,485` | `79.22%` | `77.69%` | `1,650` *(-45)* | `5,884.2` *(+33.3)* | `8,646.0` *(+40.5)* |
| **2. `Stockfish-PVS v2 (Sweet Spot, M=7)`** | **`12,230`** | **`9,676` (`+223`)** | **`2,554` (`+0`)** | **`79.12%` (`+0.39%`)** | **`77.59%`** | **`1,663` (`-32`)** | **`6,007.0` (`+156.1`)** | **`8,844.5` (`+239.0`)** |

### B. Live Production Telemetry on `AMD Ryzen 9 9955HX` (`22.2K -> 27.7K` Context, 40 Tools Loaded)

| Live Workload (`llama-server` + `sse_gateway.py`) | Pure $N=1$ CPU (No Spec) | `RouteCrack + Stockfish v1` (`M=5`) | **`RouteCrack + Stockfish-PVS v2` (`M=7` Sweet Spot)** | Verified Gain |
| :--- | :---: | :---: | :---: | :--- |
| **Slot 0 Snapshot Restore (`/dev/shm`)** | `130.8 s` *(cold)* | `40.8 ms` (`22,237` tok) | **`39.3 ms`** (`22,237` tok) | **`0.04 s` warm restore** |
| **Stage 1A — Warm TTFT + `<tool_call>` `Read`** *(50 tok)* | `17.50 tok/s` | `30.84 tok/s` (`mean len = 4.00`, `2.60 s`) | **`34.52 tok/s`** (`83.3%` acc, **`mean len = 4.18`**, **`2.45 s`** tot) | **`+3.68 tok/s` (`-150 ms`)** |
| **Stage 1B — In-Context Code Refactoring** *(500 tok)* | `17.26 tok/s` | `40.91 tok/s` avg / `45.43 tok/s` peak (`mean len = 5.47`) | **`48.39 tok/s` avg / `60.40 tok/s` peak (`tg_3s`)** (`401/416` = **`96.4%` acc**, **`mean len = 6.90`**, `10.33 s`) | **`+7.48 tok/s` avg / `+14.97 tok/s` peak** |
| **Stage 2A — Thread-Safe Class Refactoring** *(400 tok)* | `17.35 tok/s` | — | **`28.61 tok/s` avg / `48.47 tok/s` peak (`tg_3s`)** (`223/259` = **`86.1%` acc**, **`mean len = 4.66`**) | **`1.65x` avg / `2.79x` peak** |
| **Stage 2B — Multi-Turn 8.7K-Token Live Session** *(4,096 tok/turn)* | `17.20 tok/s` | — | **`20.68 tok/s` avg / `39.28 tok/s` peak** (`1,055 / 1,552` = **`68.0%` acc**, `mean len = 2.68` at `27.7K` ctx) | **`1,055` accepted draft tokens in 1 turn** |
| **Stage 3 — Technical Security Audit (Italian Prose)** *(350 tok)* | `17.40 tok/s` | `18.65 tok/s` (`80.6%` acc, `mean len = 2.32`) | **`18.76 tok/s` avg / `20.78 tok/s` peak** (`34/40` = **`85.00%` acc**, **`mean len = 2.48`**) | **`+17.6%` higher acceptance vs pre-SF (`67.4% -> 85.0%`)** |

---

## 5. Master Catalog of the 96+ Studied `RouteCrack` Techniques (Summary Matrix)

Condensed taxonomy of the 96+ techniques evaluated during the `RouteCrack` research program across 5 LLM families (`Nemotron-3.5-30B-A3B`, `Qwen3-30B-A3B`, `Qwen2.5-Coder-32B`, `DeepSeek-V2-Lite`, `GPT-2`):

| ID Range | Category | Key Techniques Investigated | Production Status |
| :--- | :--- | :--- | :--- |
| **`#1 – #10`** | **Core Statistical & Online Context Engines** | `#1` Online Session Context Trie v2 (`rc_trie_v2.h`), `#2` 8-Level FNV-64 Top-4 Hash Cascade (`k=10..1`), `#3` Multi-Order PPM (`k=2..6`), `#4` Non-Adjacent Skipgram `(t-3, t-1)->t`, `#5` `RCMacroCodebook` (`11,382` 4-token chains), `#6` 300 Deterministic Hot-Token Rules, `#7` Suffix Array Match, `#8` Cache Word Repeat, `#9` Recency Boost, `#10` Chat-Template Structural Anchor | **Active in [`rc_predictor.h`](cpp/rc_predictor.h) & [`ngram-map.cpp`](cpp/ngram-map.cpp)** *(with `#1`, `#2`, `#5` gated by `Stockfish-PVS v2`)* |
| **`#11 – #22`** | **Two-Zone In-Context & Horizon Control** | `#11` 16K Hot-Zone + 24K Prefix-Zone Scanner, `#17` Multi-Occurrence Consensus (`true_consensus_hits`), `#19` Adaptive Certainty Gate (`84/92/96`), `#21` Live per-UID SHM (`/dev/shm/llama_modchip_<uid>.bin`) Gate Tuning | **Active in [`ngram-map.cpp`](cpp/ngram-map.cpp)** |
| **`#23 – #38`** | **Cryptanalysis & Stream-Cipher Predictors** | `#24` Berlekamp-Massey LFSR over Token IDs (`0.0%`), `#25` Differential Token XOR (`0.1%`), `#26` High-Order Markov Chain (`k=10`), `#29` Kasiski Repetition Distance, `#31` Index of Coincidence Entropy Switch, `#35` Homophonic Frequency Unigram | `#26`, `#29`, `#31` merged into Cascade + EAKV Entropy Classifier; `#24–#25` ineffective (token IDs have no algebraic ring structure) |
| **`#39 – #54`** | **Linear & Hot-Logit Hidden-State Probes** | `#39` Hidden-State Ridge Probe (`84.7%` on top-48 hot tokens), `#42` Zero-Overhead Hot-Logit Linear Probe (`RCLogitProbe`), `#45` Online Self-Learning Centroid + Mini-SGD Probe (`RCOnlineProbe`, `<1 µs`), `#49` Bilinear Context-Logit Interaction | **Implemented in [`rc_predictor.h`](cpp/rc_predictor.h) & [`speculative/tools/`](tools/)** |
| **`#55 – #70`** | **MoE Routing & Expert-Gate Analysis** | `#55` Inter-Layer Router Correlation (`MI = 0.08`), `#58` Norm-Preserving Dynamic MoE Top-K Pruning (`LLAMA_MOE_TOP_K=4`, `6->4` / `8->4` with `expert_weights_norm=True`), `#62` Shared-Expert L3 Residency Protection (`_MM_HINT_NTA`), `#65` Static Top-4 Disambiguator | **`#58` & `#62` Active in [`patches/llama-modchip-v4.0.1.patch`](../patches/llama-modchip-v4.0.1.patch); `#65` resolved via Stockfish TT (`#2`)** |
| **`#71 – #84`** | **Speculative Tree & BFS Verification** | `#73` Singular Horizon Extension ($M=5 \to M=7$), `#75` Multi-Branch BFS Speculative Tree (`rc_engine.cpp`), `#79` Confidence-Calibrated Early Stopping, `#82` Mamba-2 Zero-Rollback Gate (`n_rollback == 0`) | **Active in [`ngram-map.cpp`](cpp/ngram-map.cpp) & [`rc_engine.cpp`](cpp/rc_engine.cpp)** |
| **`#85 – #96+`** | **Search & Transposition Tables (`Stockfish-PVS v2`)** | `#89` Macro Codebook 4-Ply Latching, `#91` 64-Bit Zobrist Multi-Horizon Transposition Tables (`tt5/tt4/tt3` = `192 KB`), `#92` Refutation Move Filter (`refuted_move`), `#93` Countermove Table & `#94` Continuation History *(evaluated; folded into `tt5/tt4/tt3` `best_move + history` to stay inside `192 KB` L2)*, `#95` 1-Ply Quiescence Lookahead, `#96` Orthogonal Session TT Top-4 Promotion | **`#89, #91, #92, #95, #96` Active in [`rc_stockfish.h`](cpp/rc_stockfish.h) & [`ngram-map.cpp`](cpp/ngram-map.cpp)** |
