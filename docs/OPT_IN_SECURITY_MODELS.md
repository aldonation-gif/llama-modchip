# Opt-In Security Research Models

> [!CAUTION]
> **Responsible-Use Notice:** The optional checkpoints listed on this page remove or relax upstream refusal behavior for authorized security research, binary reverse engineering, defensive red-teaming, CTF exercises, and vulnerability auditing. They cannot be relied upon for content moderation. `./install.sh` requires explicit `[y/N]` confirmation (or `--accept-abliterated` in non-interactive `--yes` mode) before downloading any `*-ablit` preset. Do not expose unmoderated endpoints to untrusted networks without external access control and safety filtering.

For standard safety-aligned defaults, see the main [README](../README.md#presets).

## Opt-In Checkpoints

| Opt-In Preset / Source | Checkpoint & Verified Scope | Disk Size | Delta vs. Aligned Reference | Peak Memory |
| :--- | :--- | :---: | :--- | :---: |
| Direct HF download (`100%` std `ggml`) | [`NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-MaxQ-64GB-Abliterated`](https://huggingface.co/Synchopate/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-MaxQ-64GB-Abliterated-GGUF) (120B total, 12B active, vision + MTP; `8/8` `Reasoning-8` at `medium_effort=true`; `9.8` to `13.4` tok/s, `14.7` peak on Zen 5 with `llama-modchip v4.2.0` baked EOS/EOM pinning) | `54.27 GiB` + `0.90 GiB` `mmproj` + `2.11 GiB` `MTP` | `0.2525` paired WT2 KLD vs `128.5 GB Q8_0` (`85.7%` top-1) | `64.1 GiB` `VmRSS` (`256K` + `mmproj` + `MTP`, `0` swap) |
| `--preset qwen38-64gb-ablit` | [`Qwen3.8-Flash-Next-MaxQ-64GB-Abliterated`](https://huggingface.co/Synchopate/Qwen3.8-Flash-Next-MaxQ-64GB-Abliterated-GGUF) (`100%` standard `ggml <= 42`; `0/100` refusals at `0.0818` KLD) | `53.99 GiB` (`57,969,748,352 B`) | `1,058` trunk tensors bit-identical to `MaxQ-64GB`; shares `10.73 GiB` PLE | `46.34 GiB` (`RssAnon = 2.31 GiB`) |
| `--preset qwen38-32gb-ablit` | [`Qwen3.8-Flash-Next-MaxQ-32GB-Abliterated`](https://huggingface.co/Synchopate/Qwen3.8-Flash-Next-MaxQ-32GB-Abliterated-GGUF) (requires `llama-modchip v4.2.0` / `v3.1.1+` loader for `ffn_down_exps.bias`; use `--temp 0.6 --top-p 0.95 --top-k 20 --presence-penalty 0.2 --repeat-penalty 1.05`) | `35.71 GiB` (`38,341,683,424 B`) | `1,095` trunk tensors bit-identical to `MaxQ-32GB`; shares `10.73 GiB` PLE | `28.40 GiB <= 28.5 GiB` |
| `--preset nemotron-ablit` | [`NVIDIA-Nemotron-3.5-30B-A3B-Abliterated-VQ3-64`](https://huggingface.co/Synchopate/NVIDIA-Nemotron-3.5-30B-A3B-Abliterated-VQ3-64-CPU-GGUF) (requires `llama-modchip v4.2.0` / `v3.1.1+` for `types 44/45`) | `13.30 GiB` (`14,282,559,488 B`) | `0.0308 nats` KLD vs `VQ3-64` | `14.3` to `16.0 GiB` |

## Pinned SHA-256 Checksums

```text
# 64 GB Tier (Multimodal): NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-MaxQ-64GB-Abliterated
8b04cb21118fe03e871e1f44cc9a2f565285c351836f5cfd833060c57c015e18  NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-MaxQ-64GB-Abliterated.gguf (58,272,927,776 B)
5687736375f1056b25441f07293ad043107fe8418ed62795da8cae1e61f0aa88  mmproj-NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q8_0.gguf (966,925,568 B)
a4d0dcda6a81636e796f1acb58bbd1fa2d56502be48debc4dea3953c95c9b0a7  mtp-NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_0.gguf (2,270,017,280 B)

# 64 GB & 32 GB Tiers: Qwen3.8-Flash-Next-MaxQ-Abliterated
1dac27e81a3a73dcec21edea78f224eb48393a726e3f9ee7676c603d3174e82f  Qwen3.8-Flash-Next-MaxQ-64GB-Abliterated-00001-of-00002.gguf (46,449,692,736 B)
09b54c335505f9f609415dbc774868ad5ae188f17e873dead3ec743ec84e1009  Qwen3.8-Flash-Next-MaxQ-32GB-Abliterated-00001-of-00002.gguf (26,821,627,808 B)
86b79714867743ddf5911ee7dff2717ae275f870551d86469cbdbf026c6b552e  Qwen3.8-Flash-Next-MaxQ-{64GB,32GB}-Abliterated-00002-of-00002.gguf (11,520,055,616 B)

# 16 GB Tier: NVIDIA-Nemotron-3.5-30B-A3B-Abliterated-VQ3-64
75da8372f3896bfacd103f3cb85bf22b729d39cb1efce82fb3c838ab2af53e57  NVIDIA-Nemotron-3.5-30B-A3B-Abliterated-VQ3-64.gguf (14,282,559,488 B)
```
