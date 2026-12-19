#!/usr/bin/env python3
"""
llama_modchip.py — Hardware & GGUF Auto-Profiler for CPU LLM Inference
======================================================================
Inspects any GGUF model header + Linux CPU/Cache/RAM topology in <5ms,
computes safety-locked microarchitectural profiles, writes live
runtime overrides to per-UID shared memory (/dev/shm/llama_modchip_<uid>.bin),
and provides an interactive Curses TUI or CLI launcher.

Supported Modes:
  1. Single-model dashboard & live SHM writer:
       python3 scripts/llama_modchip.py --model /path/to/model.gguf [--apply-shm] [--print-cmd]
  2. Multi-model comparative audit across multiple GGUF architectures:
       python3 scripts/llama_modchip.py --audit model1.gguf model2.gguf ...
  3. Interactive Curses TUI (toggle settings live in per-UID SHM):
       python3 scripts/llama_modchip.py --model /path/to/model.gguf --tui
"""

import argparse
import curses
import glob
import json
import math
import os
import platform
import re
import shlex
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
from _cpu_topology import (  # noqa: E402
    discover_l3_domains,
    drop_l3less_cores,
    enumerate_online_physical_cores,
    format_cpu_list,
    parse_cpu_list,
)

_EUID = getattr(os, "geteuid", getattr(os, "getuid", lambda: 0))()
SHM_PATH = f"/dev/shm/llama_modchip_{_EUID}.bin"
SHM_MAGIC = 0x4D4F4443  # "MODC"
SHM_VERSION = 1


def _detect_workspace_dir() -> str:
    env_ws = os.environ.get("WORKSPACE_DIR", "").strip()
    if env_ws:
        return env_ws
    repo_root = os.path.dirname(_SCRIPTS_DIR)
    ws_marker = os.path.join(repo_root, ".modchip_workspace")
    if os.path.isfile(ws_marker):
        try:
            with open(ws_marker, "r", encoding="utf-8") as f:
                saved = f.readline().strip()
                if saved:
                    return saved
        except OSError:
            pass
    return os.path.join(repo_root, "workspace")


def get_shm_paths(primary_path: str = SHM_PATH) -> List[str]:
    paths: List[str] = []
    custom = os.environ.get("MODCHIP_SHM_PATH", "").strip()
    if custom:
        paths.append(custom)
    xdg = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if xdg and os.path.isdir(xdg) and os.access(xdg, os.W_OK):
        p = os.path.join(xdg, "llama_modchip.bin")
        if p not in paths:
            paths.append(p)
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        if primary_path not in paths:
            paths.append(primary_path)
    if not paths:
        # Fallback for macOS / minimal containers without /dev/shm or XDG_RUNTIME_DIR
        ws_run = os.path.join(_detect_workspace_dir(), "run", f"modchip-{_EUID}")
        try:
            os.makedirs(ws_run, mode=0o700, exist_ok=True)
            os.chmod(ws_run, 0o700)
        except OSError:
            pass
        paths.append(os.path.join(ws_run, "llama_modchip.bin"))
    return paths

# GGUF value type IDs
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12


def _read_gguf_val(f, vtype: int) -> Any:
    if vtype == GGUF_TYPE_UINT8:
        return struct.unpack("<B", f.read(1))[0]
    if vtype == GGUF_TYPE_INT8:
        return struct.unpack("<b", f.read(1))[0]
    if vtype == GGUF_TYPE_UINT16:
        return struct.unpack("<H", f.read(2))[0]
    if vtype == GGUF_TYPE_INT16:
        return struct.unpack("<h", f.read(2))[0]
    if vtype == GGUF_TYPE_UINT32:
        return struct.unpack("<I", f.read(4))[0]
    if vtype == GGUF_TYPE_INT32:
        return struct.unpack("<i", f.read(4))[0]
    if vtype == GGUF_TYPE_FLOAT32:
        return round(struct.unpack("<f", f.read(4))[0], 6)
    if vtype == GGUF_TYPE_BOOL:
        return struct.unpack("<?", f.read(1))[0]
    if vtype == GGUF_TYPE_STRING:
        slen = struct.unpack("<Q", f.read(8))[0]
        raw = f.read(slen)
        return raw.decode("utf-8", errors="replace") if slen <= 512 else f"<str:{slen}B>"
    if vtype == GGUF_TYPE_UINT64:
        return struct.unpack("<Q", f.read(8))[0]
    if vtype == GGUF_TYPE_INT64:
        return struct.unpack("<q", f.read(8))[0]
    if vtype == GGUF_TYPE_FLOAT64:
        return round(struct.unpack("<d", f.read(8))[0], 6)
    if vtype == GGUF_TYPE_ARRAY:
        atype, alen = struct.unpack("<IQ", f.read(12))
        if alen > 256:
            # Skip large tokenizer arrays rapidly when possible
            fixed_sizes = {
                0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4,
                6: 4, 7: 1, 10: 8, 11: 8, 12: 8,
            }
            if atype in fixed_sizes:
                f.seek(alen * fixed_sizes[atype], os.SEEK_CUR)
            else:
                for _ in range(alen):
                    _read_gguf_val(f, atype)
            return f"<array:type={atype},len={alen}>"
        return [_read_gguf_val(f, atype) for _ in range(alen)]
    raise ValueError(f"Unknown GGUF value type: {vtype}")


@dataclass
class GGUFModelInfo:
    path: str
    filename: str
    file_size_gib: float
    arch: str
    name: str
    block_count: int
    context_length: int
    embedding_length: int
    head_count: int
    attn_layers: int
    ssm_layers: int
    total_kv_heads: int
    key_length: int
    value_length: int
    kv_bytes_per_tok_fp16: int
    kv_bytes_per_tok_q8q4: int
    expert_count: int
    expert_used_count: int
    expert_shared_count: int
    expert_ffn_length: int
    expert_shared_ffn_length: int
    expert_weights_norm: bool
    expert_weights_scale: float
    effective_expert_units: int
    has_mtp: bool = False
    ple_dim: int = 0
    nextn_layers: int = 0

    @property
    def is_hybrid_ssm(self) -> bool:
        return self.ssm_layers > 0

    @property
    def is_moe(self) -> bool:
        return self.expert_count > 1 and self.expert_used_count > 0

    @property
    def is_qwen38_32gb(self) -> bool:
        low = self.filename.lower()
        return self.arch == "qwen4exp" and ("32gb" in low or self.file_size_gib < 45.0)

    @property
    def arch_summary(self) -> str:
        if self.arch == "qwen4exp":
            mtp_tag = "+MTP" if self.has_mtp else ""
            ple_tag = f"+PLE(d={self.ple_dim})" if self.ple_dim > 0 else ""
            kind = f"Hybrid GDN+GQA ({self.ssm_layers} GDN + {self.attn_layers} GQA{mtp_tag}{ple_tag})"
        elif self.is_hybrid_ssm:
            kind = f"Hybrid SSM+GQA ({self.ssm_layers} SSM + {self.attn_layers} GQA)"
        else:
            kind = f"Pure GQA ({self.attn_layers}L)"
        if self.is_moe:
            shared_str = f"+{self.expert_shared_count}s" if self.expert_shared_count else ""
            return f"{kind} | MoE {self.expert_used_count}{shared_str}/{self.expert_count}"
        return f"{kind} | Dense"


def _scalar_or_mean_pos_int(raw: Any, default: int = 0) -> int:
    if isinstance(raw, list):
        pos = [int(x) for x in raw if isinstance(x, (int, float)) and int(x) > 0]
        return int(round(sum(pos) / len(pos))) if pos else default
    if isinstance(raw, (int, float)):
        return int(raw)
    return default


def _scalar_or_max_pos_int(raw: Any, default: int = 0) -> int:
    if isinstance(raw, list):
        pos = [int(x) for x in raw if isinstance(x, (int, float)) and int(x) > 0]
        return max(pos) if pos else default
    if isinstance(raw, (int, float)) and int(raw) > 0:
        return int(raw)
    return default


def inspect_gguf(path: str) -> GGUFModelInfo:
    file_size = os.path.getsize(path)
    m_shard = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", path)
    if m_shard:
        prefix = path[: m_shard.start()]
        total_shards = int(m_shard.group(2))
        shard_paths = [f"{prefix}-{i:05d}-of-{total_shards:05d}.gguf" for i in range(1, total_shards + 1)]
        if all(os.path.isfile(sp) for sp in shard_paths):
            file_size = sum(os.path.getsize(sp) for sp in shard_paths)
    meta: Dict[str, Any] = {}
    has_blk48_mtp_tensor = False
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path} is not a valid GGUF file (magic={magic!r})")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        for _ in range(n_kv):
            klen = struct.unpack("<Q", f.read(8))[0]
            key = f.read(klen).decode("utf-8", errors="replace")
            vtype = struct.unpack("<I", f.read(4))[0]
            val = _read_gguf_val(f, vtype)
            if not key.startswith("tokenizer."):
                meta[key] = val
        # Quickly scan tensor names in Shard 1 for built-in NextN MTP layer (e.g. blk.48.nextn.*)
        if meta.get("general.architecture") == "qwen4exp" and n_tensors <= 4096:
            try:
                for _ in range(n_tensors):
                    tlen = struct.unpack("<Q", f.read(8))[0]
                    tname = f.read(tlen).decode("utf-8", errors="replace")
                    if ".nextn." in tname or tname.startswith("blk.48."):
                        has_blk48_mtp_tensor = True
                    ndims = struct.unpack("<I", f.read(4))[0]
                    f.seek(8 * ndims + 4 + 8, os.SEEK_CUR)
            except Exception:
                pass

    arch = str(meta.get("general.architecture", "unknown"))
    # GGUF metadata is untrusted input (third-party model files): the arch
    # string flows into generated shell scripts, so reject anything that is
    # not a plain architecture identifier before it can reach a shell.
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", arch):
        raise ValueError(f"Refusing GGUF with unsafe general.architecture: {arch!r}")
    name = str(meta.get("general.name", os.path.basename(path)))
    block_count = _scalar_or_mean_pos_int(meta.get(f"{arch}.block_count", 0), 0)
    nextn_layers = _scalar_or_mean_pos_int(meta.get(f"{arch}.nextn_predict_layers", 0), 0)
    if nextn_layers <= 0 and (has_blk48_mtp_tensor or (arch == "qwen4exp" and block_count >= 49)):
        nextn_layers = 1
    has_mtp = bool(nextn_layers > 0)
    trunk_blocks = (block_count - nextn_layers) if (has_mtp and block_count > nextn_layers) else block_count
    ple_dim = _scalar_or_mean_pos_int(meta.get(f"{arch}.embedding_length_per_layer_input", 0), 0)

    context_length = _scalar_or_mean_pos_int(meta.get(f"{arch}.context_length", 4096), 4096)
    embedding_length = _scalar_or_mean_pos_int(meta.get(f"{arch}.embedding_length", 4096), 4096)
    head_count = _scalar_or_max_pos_int(meta.get(f"{arch}.attention.head_count", 32), 32)

    kv_heads_raw = meta.get(f"{arch}.attention.head_count_kv", head_count)
    rec_raw = meta.get(f"{arch}.attention.recurrent_layers")
    fa_interval = _scalar_or_mean_pos_int(meta.get(f"{arch}.full_attention_interval", 0), 0)

    if isinstance(rec_raw, list) and len(rec_raw) > 0:
        rec_slice = rec_raw[:trunk_blocks] if trunk_blocks > 0 else rec_raw
        ssm_layers = sum(1 for x in rec_slice if bool(x))
        attn_layers = max(0, len(rec_slice) - ssm_layers)
        if isinstance(kv_heads_raw, list):
            kv_slice = kv_heads_raw[: len(rec_slice)]
            total_kv_heads = sum(
                int(kv_slice[i])
                for i in range(len(kv_slice))
                if not bool(rec_slice[i]) and int(kv_slice[i]) > 0
            )
        else:
            total_kv_heads = attn_layers * int(kv_heads_raw)
        has_ssm = ssm_layers > 0 or any(k.startswith(f"{arch}.ssm.") for k in meta.keys()) or arch == "qwen4exp"
    elif isinstance(kv_heads_raw, list):
        kv_slice = kv_heads_raw[:trunk_blocks] if trunk_blocks > 0 else kv_heads_raw
        attn_layers = sum(1 for x in kv_slice if int(x) > 0)
        total_kv_heads = sum(int(x) for x in kv_slice if int(x) > 0)
        has_ssm = any(k.startswith(f"{arch}.ssm.") for k in meta.keys()) or arch == "qwen4exp"
        ssm_layers = max(0, trunk_blocks - attn_layers) if has_ssm else 0
    elif fa_interval > 1 and trunk_blocks > 0:
        attn_layers = trunk_blocks // fa_interval
        ssm_layers = max(0, trunk_blocks - attn_layers)
        total_kv_heads = attn_layers * int(kv_heads_raw)
        has_ssm = ssm_layers > 0
    else:
        attn_layers = trunk_blocks
        total_kv_heads = trunk_blocks * int(kv_heads_raw)
        has_ssm = any(k.startswith(f"{arch}.ssm.") for k in meta.keys()) or arch == "qwen4exp"
        ssm_layers = max(0, trunk_blocks - attn_layers) if has_ssm else 0

    default_head_dim = embedding_length // max(head_count, 1)
    key_length = _scalar_or_max_pos_int(meta.get(f"{arch}.attention.key_length", default_head_dim), default_head_dim)
    value_length = _scalar_or_max_pos_int(meta.get(f"{arch}.attention.value_length", default_head_dim), default_head_dim)

    # Bytes per token across all attention layers:
    if arch == "deepseek4":
        kv_lora = _scalar_or_mean_pos_int(meta.get(f"{arch}.attention.kv_lora_rank", 512), 512)
        qk_rope = _scalar_or_mean_pos_int(meta.get(f"{arch}.attention.key_length_mla", 64), 64)
        mla_dim = kv_lora + qk_rope
        kv_bytes_fp16 = 2 * mla_dim * attn_layers
        # DeepSeek-V4 MLA requires matching K/V cache types (Q8_0/Q8_0 default: ~1.0625 B/elem)
        kv_bytes_q8q4 = int(round(1.0625 * mla_dim * attn_layers))
    elif arch == "qwen4exp":
        kv_bytes_fp16 = 2 * (key_length + value_length) * total_kv_heads
        # Qwen3.8 GQA uses symmetric Q8_0/Q8_0 KV cache (~1.0625 B/elem)
        kv_bytes_q8q4 = int(round(1.0625 * (key_length + value_length) * total_kv_heads))
    elif arch.startswith("inkling2") or arch == "deepseek2-ocr":
        # Inkling-2 and Unlimited-SVG (deepseek2-ocr) retain native F16 KV cache (exact coordinates / avoid Q4_0 V-cache drift)
        kv_bytes_fp16 = 2 * (key_length + value_length) * total_kv_heads
        kv_bytes_q8q4 = kv_bytes_fp16
    else:
        # FP16: 2 bytes * (K_dim + V_dim) * total_kv_heads
        kv_bytes_fp16 = 2 * (key_length + value_length) * total_kv_heads
        # Asymmetric Q8_0 (K: ~1.0625 B/elem) + Q4_0 (V: ~0.5625 B/elem)
        kv_bytes_q8q4 = int(round((1.0625 * key_length + 0.5625 * value_length) * total_kv_heads))

    expert_count = _scalar_or_mean_pos_int(meta.get(f"{arch}.expert_count", 0), 0)
    expert_used_count = _scalar_or_mean_pos_int(meta.get(f"{arch}.expert_used_count", 0), 0)
    expert_shared_count = _scalar_or_mean_pos_int(meta.get(f"{arch}.expert_shared_count", 0), 0)
    expert_ffn_nominal = _scalar_or_mean_pos_int(meta.get(f"{arch}.expert_feed_forward_length", 0), 0)
    expert_ffn_list = meta.get(f"{arch}.expert_feed_forward_lengths")
    if isinstance(expert_ffn_list, list) and len(expert_ffn_list) > 0:
        expert_ffn = _scalar_or_mean_pos_int(expert_ffn_list, expert_ffn_nominal)
    else:
        expert_ffn = expert_ffn_nominal
    expert_shared_ffn = _scalar_or_mean_pos_int(meta.get(f"{arch}.expert_shared_feed_forward_length", 0), 0)
    # llama.cpp hardcodes norm_w = true in build_moe_ffn() for several MoE architectures
    # (e.g., src/models/qwen3moe.cpp:144, qwen35moe.cpp:514, qwen4exp.cpp, granite.cpp:277, kimi-linear.cpp:508, mellum.cpp:186)
    # even when the GGUF converter omits the {arch}.expert_weights_norm metadata key.
    LLAMACPP_HARDCODED_NORM_W_ARCHS = {
        "qwen3moe", "qwen35moe", "qwen4exp", "inkling2", "inkling2_loop",
        "granite", "granitemoe", "kimi-linear", "mellum", "deepseek2",
    }
    expert_weights_norm = bool(
        meta.get(f"{arch}.expert_weights_norm", arch in LLAMACPP_HARDCODED_NORM_W_ARCHS)
    )
    expert_weights_scale = float(meta.get(f"{arch}.expert_weights_scale", 1.0))

    shared_equiv = 0
    if expert_shared_count > 0 and expert_ffn > 0 and expert_shared_ffn > 0:
        shared_equiv = max(1, int(round(expert_shared_ffn / expert_ffn)))
    effective_units = expert_used_count + shared_equiv

    return GGUFModelInfo(
        path=path,
        filename=os.path.basename(path),
        file_size_gib=round(file_size / (1024 ** 3), 2),
        arch=arch,
        name=name,
        block_count=block_count,
        context_length=context_length,
        embedding_length=embedding_length,
        head_count=head_count,
        attn_layers=attn_layers,
        ssm_layers=ssm_layers,
        total_kv_heads=total_kv_heads,
        key_length=key_length,
        value_length=value_length,
        kv_bytes_per_tok_fp16=kv_bytes_fp16,
        kv_bytes_per_tok_q8q4=kv_bytes_q8q4,
        expert_count=expert_count,
        expert_used_count=expert_used_count,
        expert_shared_count=expert_shared_count,
        expert_ffn_length=expert_ffn,
        expert_shared_ffn_length=expert_shared_ffn,
        expert_weights_norm=expert_weights_norm,
        expert_weights_scale=expert_weights_scale,
        effective_expert_units=effective_units,
        has_mtp=has_mtp,
        ple_dim=ple_dim,
        nextn_layers=nextn_layers,
    )


@dataclass
class HardwareInfo:
    cpu_model: str
    isa_flags: List[str]
    has_avx512_vnni: bool
    has_avx2: bool
    num_ccds: int
    l3_per_ccd_mb: float
    total_l3_bytes: int
    physical_core_cpus: List[int]
    ram_total_gib: float
    thp_mode: str
    ram_total_gib_raw: float = 0.0

    @property
    def decode_threads(self) -> int:
        n_phys = max(1, len(self.physical_core_cpus))
        # Multi-CCD / Threadripper / EPYC Guard:
        # On >2 CCDs (e.g. 64-core 8-CCD Threadripper PRO 7985WX), running 64 decode threads across 8 CCDs
        # incurs 100+ cross-CCD OpenMP barrier synchronizations per token over the I/O die.
        # Capping decode threads to 4 cores/CCD (32 threads on 8 CCDs = 80.14 tok/s vs 73.84 tok/s at 64T)
        # saturates 8-channel DDR5 while halving cross-CCD barrier latency.
        if self.num_ccds > 2 and n_phys > 24:
            return min(max(1, n_phys - 1), max(16, self.num_ccds * 4))
        # Non-convoy default (v3.0): leave 1 logical/physical core free for HTTP/OS threads
        # paired with --poll 0 --poll-batch 0 (+25.9% prefill / +31.3% decode vs oversubscribed -t N).
        return max(1, n_phys - 1) if n_phys > 1 else 1

    @property
    def batch_threads(self) -> int:
        # Match batch_threads to decode_threads so speculative decoding micro-batches (n_tokens > 1)
        # do not spawn (n_phys - decode_threads) extra spinning threads across CCDs.
        return self.decode_threads

    @property
    def taskset_mask(self) -> str:
        env_mask = os.environ.get("TASKSET_MASK", "").strip()
        if env_mask:
            return env_mask
        n_phys = len(self.physical_core_cpus)
        t_dec = self.decode_threads
        if self.num_ccds > 2 and n_phys > t_dec and self.num_ccds > 0:
            cores_per_ccd = max(1, n_phys // self.num_ccds)
            keep_per_ccd = max(1, t_dec // self.num_ccds)
            selected: List[int] = []
            for ccd_idx in range(self.num_ccds):
                start = ccd_idx * cores_per_ccd
                selected.extend(self.physical_core_cpus[start : start + keep_per_ccd])
            if len(selected) == t_dec:
                return format_cpu_list(selected) or "0"
        return format_cpu_list(self.physical_core_cpus) or "0"

    @property
    def omp_proc_bind(self) -> str:
        return "close"


def probe_hardware() -> HardwareInfo:
    cpu_model = "Generic Linux CPU"
    flags_set = set()
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name") and cpu_model == "Generic Linux CPU":
                    cpu_model = line.split(":", 1)[1].strip()
                elif line.startswith("flags"):
                    for fl in line.split(":", 1)[1].strip().split():
                        flags_set.add(fl)
    except OSError:
        pass

    has_avx512_vnni = "avx512_vnni" in flags_set
    has_avx2 = "avx2" in flags_set
    isa_list = []
    for k in ("avx512f", "avx512_vnni", "avx512vbmi", "avx512_bf16", "avx2", "fma"):
        if k in flags_set:
            isa_list.append(k.upper())

    # Discover L3 cache domains (CCDs) and physical cores
    l3_domains = discover_l3_domains()

    if not l3_domains:
        num_ccds = 1
        l3_per_ccd_mb = 32.0
        total_l3_bytes = 32 * 1024 * 1024
    else:
        num_ccds = len(l3_domains)
        total_l3_bytes = sum(l3_domains.values())
        l3_per_ccd_mb = round((total_l3_bytes / num_ccds) / (1024 * 1024), 1)

    # Physical core selection (1 thread per online physical core, excluding minority L3-less LP-E cores)
    env_mask = os.environ.get("TASKSET_MASK", "").strip()
    if env_mask:
        parsed_mask = sorted(parse_cpu_list(env_mask))
        phys_cpus = parsed_mask if parsed_mask else enumerate_online_physical_cores()
    else:
        phys_cpus = enumerate_online_physical_cores()
        phys_cpus, _ = drop_l3less_cores(
            phys_cpus, log=lambda msg: sys.stderr.write(msg + "\n")
        )

    ram_total_gib = 64.0
    ram_total_gib_raw = 64.0
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    ram_total_gib_raw = kb / (1024 * 1024)
                    ram_total_gib = round(ram_total_gib_raw, 1)
                    break
        if ram_total_gib > 65536.0:
            numa_kb = 0
            for npath in glob.glob("/sys/devices/system/node/node*/meminfo"):
                try:
                    with open(npath, "r") as nf:
                        for nline in nf:
                            if "MemTotal:" in nline:
                                numa_kb += int(nline.split()[-2])
                except OSError:
                    pass
            if 0 < numa_kb < (65536 * 1024 * 1024):
                ram_total_gib_raw = numa_kb / (1024 * 1024)
                ram_total_gib = round(ram_total_gib_raw, 1)
            else:
                st = os.statvfs("/dev/shm")
                shm_gib = (st.f_blocks * st.f_frsize) / (1024.0 ** 3)
                if shm_gib > 0.5:
                    ram_total_gib_raw = shm_gib if shm_gib >= 24.0 else shm_gib * 2.0
                    ram_total_gib = round(ram_total_gib_raw, 1)
    except OSError:
        pass

    thp_mode = "unknown"
    try:
        with open("/sys/kernel/mm/transparent_hugepage/enabled", "r") as f:
            txt = f.read().strip()
            m = re.search(r"\[(\w+)\]", txt)
            thp_mode = m.group(1) if m else txt
    except OSError:
        pass

    return HardwareInfo(
        cpu_model=cpu_model,
        isa_flags=isa_list,
        has_avx512_vnni=has_avx512_vnni,
        has_avx2=has_avx2,
        num_ccds=num_ccds,
        l3_per_ccd_mb=l3_per_ccd_mb,
        total_l3_bytes=total_l3_bytes,
        physical_core_cpus=phys_cpus,
        ram_total_gib=ram_total_gib,
        thp_mode=thp_mode,
        ram_total_gib_raw=ram_total_gib_raw,
    )


@dataclass
class HackItem:
    id: int
    key: str
    title: str
    tier: str          # "UNIVERSAL", "AUTO-ADAPTIVE", "ARCH-CONDITIONAL"
    safety: str        # "SAFE", "ADAPTIVE", "INTERLEAVED", "LOCKED", "EXPERIMENTAL"
    enabled: bool
    value_str: str
    reason: str


@dataclass
class ModchipProfile:
    hw: HardwareInfo
    model: GGUFModelInfo
    l3_window: int
    attn_window: int
    attn_sinks: int
    swa_stride: int
    disable_chunking: int
    rc_enabled: int
    rc_cert_d0: int
    rc_cert_d1: int
    rc_cert_d2: int
    moe_top_k: int
    use_repack: bool
    use_eakv: bool
    hacks: List[HackItem] = field(default_factory=list)


def _build_hacks_list(
    hw: HardwareInfo,
    model: GGUFModelInfo,
    l3_window: int,
    attn_window: int,
    attn_sinks: int,
    swa_stride: int,
    disable_chunking: int,
    rc_enabled: int,
    moe_top_k: int,
    use_repack: bool,
    use_eakv: bool,
) -> List[HackItem]:
    kv_bpt = max(model.kv_bytes_per_tok_q8q4, 256)

    # Sliding Window Attention status
    if model.arch == "deepseek4":
        swa_safety = "LOCKED"
        swa_enabled = False
        swa_val = f"LOCKED (Native MLA Compressed KV on all {model.attn_layers} layers)"
        swa_reason = "DeepSeek-V4 MLA uses latent KV + Lightning Indexer; SWA windowing is locked off."
    elif model.is_hybrid_ssm:
        ssm_kind = "GDN" if model.arch == "qwen4exp" else "Mamba-2"
        attn_kind = "GQA"
        swa_enabled = attn_window > 0
        if not swa_enabled:
            swa_safety = "SAFE"
            swa_val = f"OFF — WIN=0 (Full Exact Global Attention on all {model.attn_layers} {attn_kind} layers; [SPACE] -> WIN=4096)"
            swa_reason = (
                f"Hybrid {ssm_kind} ({model.ssm_layers} {ssm_kind} + {model.attn_layers} {attn_kind}): "
                f"exact global attention; toggle ON for WIN=4096 L3-resident SWA."
            )
        else:
            swa_safety = "APPROXIMATE"
            swa_val = f"ON — WIN={attn_window}, SINKS={attn_sinks}, STRIDE=1 (All {model.attn_layers} {attn_kind} layers)"
            swa_reason = (
                f"Approximate beyond {attn_window}t window: {model.ssm_layers} {ssm_kind} layers hold global state, "
                f"while {model.attn_layers} {attn_kind} layers attend to {attn_sinks} sinks + last {attn_window} tokens."
            )
    else:
        global_layers = model.attn_layers // max(swa_stride, 1)
        swa_layers = model.attn_layers - global_layers
        swa_enabled = attn_window > 0
        if not swa_enabled:
            swa_safety = "SAFE"
            swa_val = f"OFF — WIN=0 (Full Exact Global Attention on all {model.attn_layers} GQA layers; [SPACE] -> WIN=4096)"
            swa_reason = (
                f"Pure GQA ({model.attn_layers}L): exact global attention; "
                f"if toggled ON, Safety Lock enforces 3:1 Interleaved SWA ({global_layers} global layers)."
            )
        else:
            swa_safety = "INTERLEAVED"
            swa_val = f"ON — WIN={attn_window}, SINKS={attn_sinks}, STRIDE={swa_stride} ({swa_layers} SWA + {global_layers} Global)"
            swa_reason = (
                f"SAFETY LOCK: Pure GQA ({model.attn_layers}L) has no SSM state. "
                f"Full SWA blocked to prevent >4K amnesia; running 3:1 Interleaved SWA."
            )

    # RouteCrack status
    if model.is_hybrid_ssm:
        ssm_rc_label = "GDN" if model.arch == "qwen4exp" else "Mamba-2"
        rc_mode = "Strict Zero-Rollback (84/92/96)"
        rc_reason = f"{ssm_rc_label} state rollback costs ~4.3ms + cold MoE DRAM fetches -> requires >=85.9% precision."
    elif model.is_moe:
        rc_mode = "CPU-MoE High-Precision (80/90/95)"
        rc_reason = "Each rejected draft token fetches cold MoE experts from DDR5 -> low gates (60/70/80) hurt tok/s!"
    else:
        rc_mode = "Dense GQA Balanced (78/88/94)"
        rc_reason = "Dense weights already streamed per batch; zero KV rollback cost."

    rc_active = bool(rc_enabled)
    rc_val = f"ON — {rc_mode}" if rc_active else f"OFF (Draftless RouteCrack paused; [SPACE] to re-enable {rc_mode})"

    # MoE Top-K Pruning status
    if model.arch == "deepseek4":
        moe_safety = "LOCKED"
        moe_val = f"LOCKED (Native Top-{model.expert_used_count} MLA/MoE Routing Preserved)"
        moe_reason = "DeepSeek-V4 uses 3 hash-routed + 40 learned Top-6 layers; keep Top-6 unpruned."
        moe_enabled = False
    elif model.is_moe and model.expert_used_count >= 6:
        pruned_k = 8 if model.arch == "qwen4exp" else 4
        pruned_overhead_pct = int(round(((model.expert_used_count / pruned_k) - 1.0) * 100))
        if 0 < moe_top_k < model.expert_used_count:
            saved_pct = int(round((1.0 - (moe_top_k / model.expert_used_count)) * 100))
            moe_enabled = True
            if model.expert_weights_norm:
                moe_safety = "TRADE-OFF"
                moe_val = (
                    f"ON — Top-K: {model.expert_used_count} -> {moe_top_k} "
                    f"({model.effective_expert_units} -> {moe_top_k + (model.effective_expert_units - model.expert_used_count)} eff. units, "
                    f"-{saved_pct}% routed DRAM, norm=True)"
                )
                moe_reason = (
                    f"Speed/Quality Trade-off: expert_weights_norm=True renormalizes top-{moe_top_k} experts; "
                    f"toggle OFF (or LLAMA_MOE_TOP_K={model.expert_used_count}) for native Top-{model.expert_used_count} recall."
                )
            else:
                moe_safety = "EXPERIMENTAL"
                moe_val = f"ON — Top-K: {model.expert_used_count} -> {moe_top_k} (-{saved_pct}% routed MoE DRAM, norm=False)"
                moe_reason = "Cuts routed expert traffic, check output variance as expert_weights_norm=False."
        else:
            moe_enabled = False
            moe_safety = "SAFE"
            moe_val = (
                f"OFF — Native Unpruned Top-{model.expert_used_count}/{model.expert_used_count} Active "
                f"(Full Symbol Recall; [SPACE] -> Top-{pruned_k})"
            )
            moe_reason = (
                f"All {model.expert_used_count} routed experts active per token (best C/systems API recall; "
                f"+{pruned_overhead_pct}% routed MoE DRAM vs Top-{pruned_k})."
            )
    else:
        moe_safety = "LOCKED"
        moe_val = "LOCKED (Dense Model — 0 MoE Experts)"
        moe_reason = "Model has no routed MoE experts; Top-K pruning not applicable."
        moe_enabled = False

    l3_enabled = 0 < l3_window < 262144
    l3_val = (
        f"ON — LLAMA_KV_L3_WINDOW={l3_window} ({round(l3_window * kv_bpt / (1024*1024), 2)} MiB / {int(hw.total_l3_bytes/(1024*1024))} MiB L3)"
        if l3_enabled
        else "OFF — Full KV cached in L3 (NTA bypass disabled; [SPACE] to re-enable L3 window)"
    )

    chunk_off = bool(disable_chunking)
    ccd_state = "Unchunked KV ON" if chunk_off else "Chunked KV Fallback"

    return [
        HackItem(
            1, "thp_arena", "2MB Transparent HugePages (MADV_HUGEPAGE Arena+MMap)",
            "BOOT", "SAFE", True,
            f"BOOT (Host THP={hw.thp_mode}, 2MB Pages)",
            "Applied at model load: eliminates 4KB L2-STLB misses across model weights (+24% decode)."
        ),
        HackItem(
            2, "ccd_pinning", "1:1 Physical Core Pinning + Single-Pass KV Scan",
            "BOOT", "SAFE", chunk_off,
            (
                f"BOOT ({ccd_state}: -t {hw.decode_threads} decode / -tb {hw.batch_threads} prefill, {hw.num_ccds} CCDs)"
                if hw.decode_threads != hw.batch_threads
                else f"BOOT ({ccd_state}: {hw.batch_threads} phys cores {hw.taskset_mask[:30]}, {hw.num_ccds} CCDs)"
            ),
            (
                f"Multi-CCD Guard ({hw.num_ccds} CCDs): caps decode to {hw.decode_threads} threads ({hw.omp_proc_bind}) at startup."
                if hw.decode_threads != hw.batch_threads
                else "Applied at server launch: pins 1 thread/physical core and static Dual-CCD KV partitioning."
            )
        ),
        HackItem(
            3, "vnni_repack", "ISA-Adaptive In-Memory Weight Tile Repacking (--repack)",
            "BOOT", "SAFE" if use_repack else "LOCKED", use_repack,
            "BOOT (AVX-512 VNNI q4_0_8x8 / AVX2 q4_0_4x8)" if use_repack else "LOCKED (CPU lacks AVX2)",
            "Applied at model load: repacks GGUF tensors into interleaved SIMD register tiles (+19% GEMV)."
        ),
        HackItem(
            4, "harp_cache", "Zero-Prefill Agentic Prefix Cache (HARP /dev/shm)",
            "BOOT", "SAFE", True,
            "BOOT (--slot-save-path + SSE Gateway prefix reuse)",
            "Applied at server startup: restores cached agentic tool prefixes with minimal prefill."
        ),
        HackItem(
            5, "l3_isolation", "Bidirectional L3 Cache Isolation (_MM_HINT_NTA)",
            "LIVE-SHM", "ADAPTIVE", l3_enabled,
            l3_val,
            f"Auto-sized from {kv_bpt} B/tok so hot KV occupies <=25% L3; older tokens bypass L3 via _MM_HINT_NTA."
        ),
        HackItem(
            6, "routecrack", "RouteCrack 2.0 Speculative Engine (832B L1 Micro-Arbiter)",
            "LIVE-SHM", "ADAPTIVE", rc_active,
            rc_val,
            rc_reason
        ),
        HackItem(
            7, "eakv_quant",
            (
                "Symmetric MLA KV Quantization (-ctk q8_0 -ctv q8_0)"
                if model.arch == "deepseek4"
                else (
                    "Symmetric GQA KV Quantization (-ctk q8_0 -ctv q8_0)"
                    if model.arch == "qwen4exp"
                    else (
                        "Native FP16 KV Cache (-ctk f16 -ctv f16)"
                        if model.arch.startswith("inkling2")
                        else "Asymmetric KV Quantization (-ctk q8_0 -ctv q4_0)"
                    )
                )
            ),
            "BOOT", "SAFE", use_eakv,
            (
                f"BOOT ({model.kv_bytes_per_tok_fp16} B/tok FP16 -> {model.kv_bytes_per_tok_q8q4} B/tok Q8_0 MLA, -46.9%)"
                if model.arch == "deepseek4"
                else (
                    f"BOOT ({model.kv_bytes_per_tok_fp16} B/tok FP16 -> {model.kv_bytes_per_tok_q8q4} B/tok Q8_0 GQA, -46.9%)"
                    if model.arch == "qwen4exp"
                    else (
                        f"BOOT ({model.kv_bytes_per_tok_fp16} B/tok F16)"
                        if model.arch.startswith("inkling2")
                        else f"BOOT ({model.kv_bytes_per_tok_fp16} B/tok FP16 -> {model.kv_bytes_per_tok_q8q4} B/tok Q8/Q4, -62.5%)"
                    )
                )
            ),
            (
                "Applied at server startup: DeepSeek-V4 MLA requires matching K/V cache types (Q8_0/Q8_0)."
                if model.arch == "deepseek4"
                else (
                    "Applied at server startup: Qwen3.8 GQA full-attention uses symmetric Q8_0/Q8_0 KV cache."
                    if model.arch == "qwen4exp"
                    else (
                        "Applied at server startup: Inkling-2 uses native F16 KV cache (avoiding Q4_0 V-cache drift)."
                        if model.arch.startswith("inkling2")
                        else "Applied at server startup: Keys in Q8_0, Values in Q4_0."
                    )
                )
            ),
        ),
        HackItem(
            8, "hybrid_swa", "Architecture-Aware Sliding Window Attention + 16 Sinks",
            "LIVE-SHM", swa_safety, swa_enabled,
            swa_val,
            swa_reason
        ),
        HackItem(
            9, "moe_pruning", "Norm-Preserving Dynamic MoE Top-K Expert Pruning",
            "BOOT", moe_safety, moe_enabled,
            moe_val,
            moe_reason
        ),
    ]


def refresh_profile_hacks(prof: ModchipProfile) -> None:
    prof.hacks = _build_hacks_list(
        hw=prof.hw,
        model=prof.model,
        l3_window=prof.l3_window,
        attn_window=prof.attn_window,
        attn_sinks=prof.attn_sinks,
        swa_stride=prof.swa_stride,
        disable_chunking=prof.disable_chunking,
        rc_enabled=prof.rc_enabled,
        moe_top_k=prof.moe_top_k,
        use_repack=prof.use_repack,
        use_eakv=prof.use_eakv,
    )


def compute_modchip_profile(hw: HardwareInfo, model: GGUFModelInfo, swa_override: int = 0) -> ModchipProfile:
    # 1. Dynamic L3 KV Window sizing: target 25% of L3 cache capacity
    kv_bpt = max(model.kv_bytes_per_tok_q8q4, 256)
    l3_budget_bytes = int(hw.total_l3_bytes * 0.25)
    raw_l3_tokens = l3_budget_bytes // kv_bpt
    if model.is_hybrid_ssm:
        l3_window = min(2048, max(512, (raw_l3_tokens // 64) * 64))
    else:
        l3_window = min(4096, max(256, (raw_l3_tokens // 64) * 64))

    # 2. Sliding Window Attention (SWA) + Attention Sinks + Safety Lock
    attn_sinks = 16
    if model.arch == "deepseek4":
        attn_window = 0
        swa_stride = 1
    elif model.is_hybrid_ssm:
        attn_window = swa_override if swa_override > 0 else 0
        swa_stride = 1
    else:
        attn_window = swa_override if swa_override > 0 else 0
        swa_stride = 4

    # 3. RouteCrack Confidence Gate
    rc_enabled = 1
    if model.is_hybrid_ssm:
        rc_cert_d0, rc_cert_d1, rc_cert_d2 = 84, 92, 96
    elif model.is_moe:
        rc_cert_d0, rc_cert_d1, rc_cert_d2 = 80, 90, 95
    else:
        rc_cert_d0, rc_cert_d1, rc_cert_d2 = 78, 88, 94

    # 4. Norm-Preserving Dynamic MoE Top-K Pruning (LLAMA_MOE_TOP_K)
    # Default to unpruned native Top-K (moe_top_k = 0) across all architectures;
    # users can opt into Top-4 speed mode via LLAMA_MOE_TOP_K=4 or [SPACE] in --tui.
    moe_top_k = 0

    disable_chunking = 1
    use_repack = hw.has_avx512_vnni or hw.has_avx2
    use_eakv = True

    # Honor explicit user environment variable overrides BEFORE building hack descriptions
    def _env_int(name: str, default: int) -> int:
        val = os.environ.get(name)
        if val is not None and val.strip() != "":
            try:
                return int(val.strip())
            except ValueError:
                pass
        return default

    l3_window = _env_int("LLAMA_KV_L3_WINDOW", l3_window)
    if model.arch != "deepseek4":
        attn_window = _env_int("LLAMA_ATTN_WINDOW", attn_window)
    attn_sinks = _env_int("LLAMA_ATTN_SINKS", attn_sinks)
    swa_stride = _env_int("LLAMA_SWA_STRIDE", swa_stride)
    disable_chunking = _env_int(
        "LLAMA_DISABLE_CHUNKING",
        _env_int("LLAMA_KV_DISABLE_CHUNKING", disable_chunking),
    )
    if os.environ.get("LLAMA_RC_DISABLE", "").strip() in ("1", "true", "TRUE"):
        rc_enabled = 0
    else:
        rc_enabled = _env_int("LLAMA_RC_ENABLED", rc_enabled)
    if model.arch != "deepseek4":
        moe_top_k = _env_int("LLAMA_MOE_TOP_K", moe_top_k)

    hacks = _build_hacks_list(
        hw=hw,
        model=model,
        l3_window=l3_window,
        attn_window=attn_window,
        attn_sinks=attn_sinks,
        swa_stride=swa_stride,
        disable_chunking=disable_chunking,
        rc_enabled=rc_enabled,
        moe_top_k=moe_top_k,
        use_repack=use_repack,
        use_eakv=use_eakv,
    )

    return ModchipProfile(
        hw=hw,
        model=model,
        l3_window=l3_window,
        attn_window=attn_window,
        attn_sinks=attn_sinks,
        swa_stride=swa_stride,
        disable_chunking=disable_chunking,
        rc_enabled=rc_enabled,
        rc_cert_d0=rc_cert_d0,
        rc_cert_d1=rc_cert_d1,
        rc_cert_d2=rc_cert_d2,
        moe_top_k=moe_top_k,
        use_repack=use_repack,
        use_eakv=use_eakv,
        hacks=hacks,
    )


def read_modchip_shm(shm_path: str = SHM_PATH) -> Optional[Dict[str, int]]:
    """Reads an existing live Modchip SHM block owned by the current user, if present."""
    uid = _EUID
    fmt = "<IIiiiiiiiiii"
    expected_sz = struct.calcsize(fmt)
    for target in get_shm_paths(shm_path):
        if not os.path.exists(target):
            continue
        fd = -1
        try:
            fd = os.open(target, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            st = os.fstat(fd)
            if (
                not stat.S_ISREG(st.st_mode)
                or st.st_uid != uid
                or (st.st_mode & 0o022) != 0
                or st.st_size != expected_sz
            ):
                continue
            raw = os.read(fd, expected_sz)
            if len(raw) != expected_sz:
                continue
            vals = struct.unpack(fmt, raw)
            if vals[0] != SHM_MAGIC or vals[1] != SHM_VERSION:
                continue
            return {
                "path": target,
                "l3_window": vals[2],
                "attn_window": vals[3],
                "attn_sinks": vals[4],
                "swa_stride": vals[5],
                "disable_chunking": vals[6],
                "rc_enabled": vals[7],
                "rc_cert_d0": vals[8],
                "rc_cert_d1": vals[9],
                "rc_cert_d2": vals[10],
                "moe_top_k": vals[11],
            }
        except OSError:
            continue
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
    return None


def sync_profile_from_live_shm(prof: ModchipProfile, live: Dict[str, Any], swa_override: int = 0) -> None:
    """Syncs live SHM fields into `prof` unless explicitly overridden in the current shell environment."""
    if not os.environ.get("LLAMA_KV_L3_WINDOW", "").strip():
        prof.l3_window = int(live["l3_window"])
    if prof.model.arch != "deepseek4" and swa_override <= 0 and not os.environ.get("LLAMA_ATTN_WINDOW", "").strip():
        prof.attn_window = int(live["attn_window"])
    if not os.environ.get("LLAMA_ATTN_SINKS", "").strip():
        prof.attn_sinks = int(live["attn_sinks"])
    if not os.environ.get("LLAMA_SWA_STRIDE", "").strip():
        prof.swa_stride = int(live["swa_stride"])
    if not (os.environ.get("LLAMA_DISABLE_CHUNKING", "").strip() or os.environ.get("LLAMA_KV_DISABLE_CHUNKING", "").strip()):
        prof.disable_chunking = int(live["disable_chunking"])
    if not (os.environ.get("LLAMA_RC_DISABLE", "").strip() or os.environ.get("LLAMA_RC_ENABLED", "").strip()):
        prof.rc_enabled = int(live["rc_enabled"])
    if prof.model.arch != "deepseek4" and not os.environ.get("LLAMA_MOE_TOP_K", "").strip():
        prof.moe_top_k = int(live["moe_top_k"])
    refresh_profile_hacks(prof)


def write_modchip_shm(prof: ModchipProfile, shm_path: str = SHM_PATH) -> List[str]:
    """
    Packs the live-tunable Modchip parameters (mode 0600) into XDG_RUNTIME_DIR and /dev/shm.
    Writes in-place (`pwrite` on the existing regular file inode) so a running `llama-server`
    holding `mmap(MAP_SHARED)` sees live TUI updates immediately without inode replacement.
    Returns list of paths successfully written.
    """
    payload = struct.pack(
        "<IIiiiiiiiiii",
        SHM_MAGIC,
        SHM_VERSION,
        prof.l3_window,
        prof.attn_window,
        prof.attn_sinks,
        prof.swa_stride,
        prof.disable_chunking,
        prof.rc_enabled,
        prof.rc_cert_d0,
        prof.rc_cert_d1,
        prof.rc_cert_d2,
        prof.moe_top_k,
    )
    written: List[str] = []
    open_flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    uid = _EUID

    for target in get_shm_paths(shm_path):
        parent = os.path.dirname(target) or "/dev/shm"
        if not os.path.isdir(parent) or not os.access(parent, os.W_OK):
            continue
        fd = -1
        try:
            fd = os.open(target, open_flags, 0o600)
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_uid != uid:
                continue
            os.fchmod(fd, 0o600)
            if st.st_size != len(payload):
                os.ftruncate(fd, len(payload))
            if hasattr(os, "pwrite"):
                os.pwrite(fd, payload, 0)
            else:
                os.lseek(fd, 0, os.SEEK_SET)
                os.write(fd, payload)
            written.append(target)
        except OSError:
            continue
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
    return written


def _detect_default_server_bin() -> str:
    ws_dir = _detect_workspace_dir()
    candidates = [
        os.path.join(ws_dir, "bin", "llama-server-nemotron"),
        os.path.join(ws_dir, "llama.cpp", "build", "bin", "llama-server"),
        "./workspace/bin/llama-server-nemotron",
        "./workspace/llama.cpp/build/bin/llama-server",
        "./build/bin/llama-server",
        "./build_zen5/bin/llama-server",
        "/usr/local/bin/llama-server",
    ]
    for c in candidates:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return shutil.which("llama-server") or os.path.join(ws_dir, "bin", "llama-server-nemotron")


def _get_avail_ram_gib(total_gib: float) -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return total_gib


def _has_large_shm() -> bool:
    if not os.path.isdir("/dev/shm") or not os.access("/dev/shm", os.W_OK):
        return False
    try:
        st = os.statvfs("/dev/shm")
        return (st.f_bavail * st.f_frsize) >= (1024 ** 3)
    except OSError:
        return False


def build_launch_command(
    prof: ModchipProfile,
    server_bin: Optional[str] = None,
    port: int = 8789,
) -> str:
    resolved_bin = server_bin or _detect_default_server_bin()
    ws_dir = _detect_workspace_dir()
    env_parts = [
        f"LLAMA_ATTN_WINDOW={prof.attn_window}",
        f"LLAMA_ATTN_SINKS={prof.attn_sinks}",
        f"LLAMA_SWA_STRIDE={prof.swa_stride}",
        f"LLAMA_KV_L3_WINDOW={prof.l3_window}",
        f"LLAMA_KV_DISABLE_CHUNKING={prof.disable_chunking}",
        f"LLAMA_RC_ENABLED={prof.rc_enabled}",
        f"LLAMA_RC_CERT_D0={prof.rc_cert_d0}",
        f"LLAMA_RC_CERT_D1={prof.rc_cert_d1}",
        f"LLAMA_RC_CERT_D2={prof.rc_cert_d2}",
    ]
    if prof.model.arch != "nemotron_h_moe":
        env_parts.insert(0, "RC_TABLES_DIR=/nonexistent")
    else:
        env_parts.insert(0, f"RC_TABLES_DIR={shlex.quote(os.path.join(ws_dir, 'routecrack'))}")
    if prof.model.arch == "deepseek4":
        xdg = os.environ.get("XDG_RUNTIME_DIR", "").strip()
        priv_base = xdg if (xdg and os.path.isdir(xdg) and os.access(xdg, os.W_OK)) else os.path.join(ws_dir, "run")
        priv_run = os.path.join(priv_base, f"modchip-{_EUID}")
        dsv4_cfg = os.environ.get("DSV4_MOE_CFG_PATH", "").strip() or os.path.join(priv_run, "dsv4_moe_cfg.bin")
        try:
            os.makedirs(priv_run, mode=0o700, exist_ok=True)
            os.chmod(priv_run, 0o700)
            if not os.path.exists(dsv4_cfg):
                fd = os.open(dsv4_cfg, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                try:
                    os.write(fd, struct.pack("<8i", 6, 6, 0, 3, 43, 1, 0, 0))
                finally:
                    os.close(fd)
        except OSError:
            pass
        env_parts.insert(0, f"DSV4_MOE_CFG_PATH={shlex.quote(dsv4_cfg)}")
    elif prof.moe_top_k > 0:
        env_parts.insert(0, f"LLAMA_MOE_TOP_K={prof.moe_top_k}")
    env_parts.append(f"OMP_PROC_BIND={prof.hw.omp_proc_bind}")
    env_parts.append("OMP_PLACES=cores")

    t_dec = prof.hw.decode_threads
    t_bat = prof.hw.batch_threads
    ctx_target = min(prof.model.context_length, 262144) if prof.model.context_length > 0 else 262144
    ubatch = 2048
    reasoning_budget = 0
    slot_save_dir = "/dev/shm" if _has_large_shm() else os.path.join(ws_dir, "cache")

    if prof.model.arch == "qwen4exp":
        if prof.hw.ram_total_gib < 96.0:
            ctx_target = min(ctx_target, 32768)
        ubatch = 512 if (prof.model.is_qwen38_32gb or prof.hw.ram_total_gib < 48.0) else 2048
    elif prof.model.arch == "deepseek4" and prof.hw.ram_total_gib < 80.0:
        avail_gib = _get_avail_ram_gib(prof.hw.ram_total_gib)
        if avail_gib < 64.0 or prof.hw.ram_total_gib <= 68.0:
            ctx_target = min(ctx_target, 32768)
            ubatch = 512
            slot_save_dir = os.path.join(ws_dir, "cache")
    elif prof.model.arch.startswith("inkling2"):
        reasoning_budget = -1
        ubatch = 512
        ram_gib = int(prof.hw.ram_total_gib_raw or prof.hw.ram_total_gib)
        if ram_gib <= 18:
            ctx_target = min(ctx_target, 16384)
            slot_save_dir = os.path.join(ws_dir, "cache")
        elif ram_gib >= 48:
            ctx_target = min(ctx_target, 65536)
        else:
            ctx_target = min(ctx_target, 32768)
    elif prof.model.arch == "deepseek2-ocr":
        ctx_target = min(ctx_target, 32768)
        ubatch = 2048
        if prof.hw.ram_total_gib <= 12.0:
            slot_save_dir = os.path.join(ws_dir, "cache")
    elif prof.hw.ram_total_gib <= 18.0:
        ctx_target = min(ctx_target, 32768)
        ubatch = 512
        slot_save_dir = os.path.join(ws_dir, "cache")

    load_mode = "mmap" if (platform.system() == "Darwin" or prof.model.arch == "qwen4exp") else "none"
    fa_mode = "on" if (prof.model.arch in ("qwen4exp", "deepseek2-ocr") or prof.model.arch.startswith("inkling2")) else "auto"
    cmd_parts = [" ".join(env_parts)]
    if shutil.which("taskset") and prof.hw.taskset_mask:
        cmd_parts.append(f"taskset -c {prof.hw.taskset_mask}")
    cmd_parts.extend([
        shlex.quote(resolved_bin),
        f"--model {shlex.quote(prof.model.path)}",
        f"--host 127.0.0.1 --port {port} --no-webui --offline",
        f"-c {ctx_target} -np 1",
        f"-t {t_dec} -tb {t_bat} --poll 0 --poll-batch 0",
        f"-cb -ub {ubatch} -b 2048 --flash-attn {fa_mode} --load-mode {load_mode}",
    ])
    if prof.use_eakv:
        if prof.model.arch.startswith("inkling2") or prof.model.arch == "deepseek2-ocr":
            ctk, ctv = "f16", "f16"
        else:
            ctk = "q8_0"
            ctv = "q8_0" if prof.model.arch in ("deepseek4", "qwen4exp") else "q4_0"
        cmd_parts.append(f"--cache-type-k {ctk} --cache-type-v {ctv}")
    if prof.use_repack:
        cmd_parts.append("--repack")
    cmd_parts.append(f"--cache-reuse 256 --slot-save-path {shlex.quote(slot_save_dir)}")
    if prof.model.arch == "qwen4exp":
        q_ckpts = 0 if (prof.model.is_qwen38_32gb or prof.hw.ram_total_gib < 48.0) else 1
        cmd_parts.append(f"--jinja --ctx-checkpoints {q_ckpts}")
        mmproj_cand = os.path.join(
            os.path.dirname(os.path.abspath(prof.model.path)),
            "mmproj-Qwen3.8-Flash-Next-BF16.gguf",
        )
        if os.path.isfile(mmproj_cand):
            cmd_parts.append(f"--mmproj {shlex.quote(mmproj_cand)}")
        if prof.model.is_qwen38_32gb:
            cmd_parts.append("--temp 0.6 --top-p 0.95 --top-k 20 --presence-penalty 0.2 --repeat-penalty 1.05")
    elif prof.model.arch == "deepseek2-ocr":
        cmd_parts.append("--jinja")
        model_dir = os.path.dirname(os.path.abspath(prof.model.path))
        for mm_name in ("mmproj-Unlimited-SVG-F16.gguf", "mmproj-Unlimited-SVG-BF16.gguf"):
            mmproj_cand = os.path.join(model_dir, mm_name)
            if os.path.isfile(mmproj_cand):
                cmd_parts.append(f"--mmproj {shlex.quote(mmproj_cand)}")
                break
    elif prof.model.arch.startswith("inkling2"):
        cmd_parts.append("--jinja --no-reasoning-preserve --ctx-checkpoints 64 --checkpoint-min-step 128")
        cmd_parts.append("--temp 0.6 --top-p 0.95 --top-k 50 --repeat-penalty 1.03 --repeat-last-n 64 --dry-multiplier 0.4 --dry-base 1.75 --dry-allowed-length 10")
    elif prof.model.is_hybrid_ssm or prof.model.arch == "deepseek4":
        cmd_parts.append("--ctx-checkpoints 64 --checkpoint-min-step 128")
    if prof.rc_enabled:
        cmd_parts.append("--spec-type routecrack2")
    elif prof.model.arch == "qwen4exp":
        cmd_parts.append("--spec-type none")
    if prof.model.arch != "deepseek2-ocr":
        cmd_parts.append(f"--reasoning-format deepseek --reasoning-budget {reasoning_budget}")
    return " \\\n  ".join(cmd_parts)


BADGE_MAP = {
    "SAFE": "🟢 [SAFE / ON]       ",
    "ADAPTIVE": "🔵 [AUTO-ADAPTIVE]   ",
    "TRADE-OFF": "🔵 [NORM-PRESERVING] ",
    "APPROXIMATE": "🟡 [APPROX / OPT-IN] ",
    "INTERLEAVED": "🟡 [SAFETY-LOCK 3:1] ",
    "EXPERIMENTAL": "🟠 [EXP / PRUNED]    ",
    "LOCKED": "⚪ [LOCKED / N/A]    ",
}


def print_profile_report(prof: ModchipProfile) -> None:
    m = prof.model
    hw = prof.hw
    print("┌" + "─" * 98 + "┐")
    print(f"│ {'llama-modchip v4.2.0 - CPU GGUF Hardware & Topology Profiler':<96} │")
    print("├" + "─" * 98 + "┤")
    print(f"│ [HARDWARE] CPU: {hw.cpu_model[:44]:<44} | CCDs: {hw.num_ccds}x{hw.l3_per_ccd_mb:.0f}MB L3 | RAM: {hw.ram_total_gib:.0f} GiB │")
    print(f"│ [ISA/THP]  Flags: {', '.join(hw.isa_flags):<42} | THP: {hw.thp_mode:<10} | Cores: {len(hw.physical_core_cpus):<6} │")
    print(f"│ [MODEL]    File: {m.filename:<43} | Size: {m.file_size_gib:>6.2f} GiB | Arch: {m.arch:<10} │")
    print(f"│ [TOPOLOGY] {m.arch_summary:<50} | KV/tok: {m.kv_bytes_per_tok_fp16:>5}B (FP16) -> {m.kv_bytes_per_tok_q8q4:>5}B │")
    print("├" + "─" * 98 + "┤")
    for h in prof.hacks:
        badge = BADGE_MAP.get(h.safety, "[ON]") if h.enabled else "⚪ [DISABLED]        "
        print(f"│ {h.id}. {badge} {h.title:<71} │")
        print(f"│    ├─ Config : {h.value_str:<82} │")
        print(f"│    └─ Reason : {h.reason[:82]:<82} │")
    print("└" + "─" * 98 + "┘")


def print_multi_model_audit(profiles: List[ModchipProfile]) -> None:
    print("\n" + "=" * 116)
    print(" MULTI-MODEL LLAMA-MODCHIP COMPATIBILITY MATRIX (LIVE GGUF + HARDWARE AUDIT)")
    print("=" * 116)
    header = (
        f"{'Model GGUF':<36} | {'Arch & Layers':<22} | {'KV/tok (Q8/Q4)':<14} | "
        f"{'L3 Win':<7} | {'SWA Policy':<18} | {'MoE Top-K Pruning':<20}"
    )
    print(header)
    print("-" * 116)
    for p in profiles:
        m = p.model
        arch_col = f"{m.arch} ({m.ssm_layers}S+{m.attn_layers}A)"
        kv_col = f"{m.kv_bytes_per_tok_q8q4 / 1024:.2f} KB/tok"
        l3_col = f"{p.l3_window}t"
        swa_col = "Full SWA (1:1)" if p.swa_stride == 1 else f"Interleaved (3:1)"
        if p.moe_top_k > 0:
            norm_tag = "norm=T" if m.expert_weights_norm else "norm=F"
            moe_col = f"{m.expert_used_count}->{p.moe_top_k} ({norm_tag})"
        else:
            moe_col = "LOCKED (Dense)"
        print(
            f"{m.filename[:36]:<36} | {arch_col:<22} | {kv_col:<14} | "
            f"{l3_col:<7} | {swa_col:<18} | {moe_col:<20}"
        )
    print("=" * 116 + "\n")


def _detect_default_port() -> int:
    env_p = os.environ.get("SERVER_PORT", "").strip()
    if env_p:
        try:
            return int(env_p)
        except ValueError:
            pass
    ws_dir = _detect_workspace_dir()
    repo_root = os.path.dirname(_SCRIPTS_DIR)
    for pf in (
        os.path.join(ws_dir, "run", "server_port"),
        os.path.join(repo_root, "workspace", "run", "server_port"),
        "./workspace/run/server_port",
    ):
        if os.path.isfile(pf):
            try:
                with open(pf, "r", encoding="utf-8") as f:
                    return int(f.read().strip())
            except (OSError, ValueError):
                pass
    return 8789


def _poll_live_telemetry(port: int = 8789) -> str:
    """Reads live HugePages memory, SHM status, and llama-server /slots telemetry."""
    anon_hp_gib = 0.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("AnonHugePages:"):
                    kb = int(line.split()[1])
                    anon_hp_gib = kb / (1024 * 1024)
                    break
        if anon_hp_gib == 0.0 and os.path.exists("/proc/vmstat"):
            with open("/proc/vmstat", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("nr_anon_transparent_hugepages "):
                        pages_2mb = int(line.split()[1])
                        anon_hp_gib = (pages_2mb * 2.0) / 1024.0
                        break
    except Exception:
        pass

    live_shm = read_modchip_shm()
    if live_shm:
        shm_state = f"SYNCED (WIN={live_shm['attn_window']}, TopK={live_shm['moe_top_k'] or 'nat'})"
    else:
        shm_state = "NOT WRITTEN"

    srv_str = f"llama-server(:{port}): OFFLINE"
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/slots")
        with urllib.request.urlopen(req, timeout=0.15) as resp:
            slots = json.loads(resp.read().decode("utf-8", errors="replace"))
            if isinstance(slots, list) and slots:
                s0 = slots[0]
                is_proc = bool(s0.get("is_processing", False))
                state_lbl = "GENERATING" if is_proc else "IDLE"
                nt = (s0.get("next_token") or [{}])[0] if isinstance(s0.get("next_token"), list) else {}
                n_decoded = nt.get("n_decoded") or s0.get("n_decoded") or 0
                n_past = s0.get("n_past") or nt.get("n_past") or s0.get("n_prompt_tokens", 0)
                n_ctx = s0.get("n_ctx", 262144)
                timings = s0.get("timings", {}) or {}
                tps = timings.get("predicted_per_second", 0.0)
                dec_tag = f" | out={n_decoded}t" if n_decoded else ""
                if tps:
                    srv_str = f"Slot0: {state_lbl} | KV: {n_past}/{n_ctx}{dec_tag} | {tps:.1f} tok/s"
                else:
                    srv_str = f"Slot0: {state_lbl} | KV: {n_past}/{n_ctx}{dec_tag}"
    except Exception:
        pass

    return f"[LIVE] THP: {anon_hp_gib:.2f} GiB | SHM: {shm_state} | {srv_str}"


def _detect_bench_bin(user_bin: Optional[str] = None) -> Optional[str]:
    if user_bin and os.path.isfile(user_bin) and os.access(user_bin, os.X_OK):
        return user_bin
    ws_dir = _detect_workspace_dir()
    candidates = [
        os.path.join(ws_dir, "bin", "llama-bench"),
        os.path.join(ws_dir, "llama.cpp", "build", "bin", "llama-bench"),
        "./workspace/bin/llama-bench",
        "./workspace/llama.cpp/build/bin/llama-bench",
        "./build/bin/llama-bench",
        "./build_zen5/bin/llama-bench",
        "/usr/local/bin/llama-bench",
    ]
    for c in candidates:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return shutil.which("llama-bench")


def _parse_llama_bench_output(output: str) -> Tuple[Optional[float], Optional[float]]:
    pp_tps: Optional[float] = None
    tg_tps: Optional[float] = None
    for line in output.splitlines():
        if "|" not in line:
            continue
        m_pp = re.search(r"\bpp\d+\b.*?\│\s*([\d.]+)\s*±|\bpp\d+\b.*?\|\s*([\d.]+)\s*±", line)
        if m_pp:
            val = m_pp.group(1) or m_pp.group(2)
            pp_tps = float(val)
        m_tg = re.search(r"\btg\d+\b.*?\│\s*([\d.]+)\s*±|\btg\d+\b.*?\|\s*([\d.]+)\s*±", line)
        if m_tg:
            val = m_tg.group(1) or m_tg.group(2)
            tg_tps = float(val)
    return pp_tps, tg_tps


def run_ab_benchmark(prof: ModchipProfile, bench_bin: Optional[str] = None) -> int:
    resolved_bench = _detect_bench_bin(bench_bin)
    if not resolved_bench:
        print(
            "[!] Could not locate 'llama-bench'. Pass --bench-bin /path/to/llama-bench or run ./install.sh first.",
            file=sys.stderr,
        )
        return 1

    m = prof.model
    hw = prof.hw
    n_phys = len(hw.physical_core_cpus)
    n_threads = hw.decode_threads
    native_top_k = m.expert_used_count if m.is_moe else 0

    print("\n" + "=" * 100)
    print(f" RUNNING 1-COMMAND A/B BENCHMARK: Stock Baseline vs. llama-modchip v4.2.0 ({m.filename})")
    print("=" * 100)

    # 1. Baseline (Stock FP16 KV, Native Top-K, No SWA, No SHM override)
    for _shm_candidate in get_shm_paths(SHM_PATH):
        if os.path.exists(_shm_candidate):
            try:
                os.remove(_shm_candidate)
            except OSError:
                pass
    base_env = os.environ.copy()
    if m.arch != "nemotron_h_moe":
        base_env["RC_TABLES_DIR"] = "/nonexistent"
    base_env["LLAMA_ATTN_WINDOW"] = "0"
    base_env["LLAMA_SWA_STRIDE"] = "1"
    if native_top_k > 0 and m.arch != "deepseek4":
        base_env["LLAMA_MOE_TOP_K"] = str(native_top_k)

    pin_prefix = ["taskset", "-c", hw.taskset_mask] if shutil.which("taskset") else []
    base_cmd = pin_prefix + [
        resolved_bench,
        "-m", m.path,
        "-t", str(n_threads),
        "--poll", "0",
        "-p", "512", "-n", "64", "-r", "2",
    ]
    print(f"[*] Run A (Stock Baseline — Top-K={native_top_k or 'Dense'}, FP16 KV, -t {n_threads} --poll 0): running...")
    res_a = subprocess.run(base_cmd, env=base_env, capture_output=True, text=True)
    pp_a, tg_a = _parse_llama_bench_output(res_a.stdout + "\n" + res_a.stderr)

    # 2. Modchip Profile
    write_modchip_shm(prof)
    mod_env = os.environ.copy()
    if m.arch != "nemotron_h_moe":
        mod_env["RC_TABLES_DIR"] = "/nonexistent"
    mod_env["LLAMA_ATTN_WINDOW"] = str(prof.attn_window)
    mod_env["LLAMA_ATTN_SINKS"] = str(prof.attn_sinks)
    mod_env["LLAMA_SWA_STRIDE"] = str(prof.swa_stride)
    mod_env["LLAMA_KV_L3_WINDOW"] = str(prof.l3_window)
    mod_env["LLAMA_KV_DISABLE_CHUNKING"] = str(prof.disable_chunking)
    if prof.moe_top_k > 0 and m.arch != "deepseek4":
        mod_env["LLAMA_MOE_TOP_K"] = str(prof.moe_top_k)

    if m.arch.startswith("inkling2"):
        ctk, ctv = "f16", "f16"
    else:
        ctk = "q8_0"
        ctv = "q8_0" if m.arch in ("deepseek4", "qwen4exp") else "q4_0"
    mod_cmd = pin_prefix + [
        resolved_bench,
        "-m", m.path,
        "-t", str(n_threads),
        "--poll", "0",
        "-ctk", ctk, "-ctv", ctv,
        "-p", "512", "-n", "64", "-r", "2",
    ]
    print(
        f"[*] Run B (llama-modchip — Top-K={prof.moe_top_k or native_top_k or 'Dense'}, "
        f"SWA_STRIDE={prof.swa_stride}, L3_WIN={prof.l3_window}, {ctk.upper()}/{ctv.upper()} KV, -t {n_threads} --poll 0): running..."
    )
    res_b = subprocess.run(mod_cmd, env=mod_env, capture_output=True, text=True)
    pp_b, tg_b = _parse_llama_bench_output(res_b.stdout + "\n" + res_b.stderr)

    if pp_a and tg_a and pp_b and tg_b:
        pp_gain = ((pp_b - pp_a) / pp_a) * 100.0
        tg_gain = ((tg_b - tg_a) / tg_a) * 100.0
        print("\n### Ready-to-Paste Community Benchmark Table (Markdown)\n")
        print(f"- **CPU:** `{hw.cpu_model}` (`{n_phys}` physical cores, `-t {n_threads} --poll 0`, `{hw.num_ccds}x{hw.l3_per_ccd_mb:.0f} MB` L3, THP=`{hw.thp_mode}`)")
        print(f"- **Model:** `{m.filename}` (`{m.arch_summary}`, `{m.file_size_gib:.2f} GiB`)\n")
        print("| Configuration | Prefill (`pp512`) | Decode (`tg64` Base, No Spec) | Active Profile |")
        print("| :--- | :---: | :---: | :--- |")
        print(f"| **Stock Baseline** | `{pp_a:.2f} tok/s` | `{tg_a:.2f} tok/s` | `Top-K={native_top_k or 'Dense'}`, `FP16 KV`, `No SWA` |")
        print(
            f"| **`llama-modchip v4.2.0`** | **`{pp_b:.2f} tok/s` (`{pp_gain:+.1f}%`)** | "
            f"**`{tg_b:.2f} tok/s` (`{tg_gain:+.1f}%`)** | "
            f"`Top-K={prof.moe_top_k or native_top_k or 'Dense'}`, `SWA_STRIDE={prof.swa_stride}`, `L3_WIN={prof.l3_window}`, `{ctk.upper()}/{ctv.upper()}` |"
        )
        print()
    else:
        print("\n[!] Raw llama-bench output (Run A):\n" + res_a.stdout)
        print("\n[!] Raw llama-bench output (Run B):\n" + res_b.stdout)
    return 0


def run_tui(prof: ModchipProfile, port: int = 8789) -> None:
    kv_bpt = max(prof.model.kv_bytes_per_tok_q8q4, 256)
    l3_budget_bytes = int(prof.hw.total_l3_bytes * 0.25)
    raw_l3_tokens = l3_budget_bytes // kv_bpt
    default_l3_win = (
        min(2048, max(512, (raw_l3_tokens // 64) * 64))
        if prof.model.is_hybrid_ssm
        else min(4096, max(256, (raw_l3_tokens // 64) * 64))
    )
    if 0 < prof.l3_window < 262144:
        default_l3_win = prof.l3_window
    default_swa_win = prof.attn_window if prof.attn_window > 0 else 4096
    default_pruned_topk = 8 if prof.model.arch == "qwen4exp" else 4

    def _tui_main(stdscr):
        curses.curs_set(0)
        stdscr.timeout(1000)  # Refresh live telemetry every 1000ms
        stdscr.keypad(True)
        idx = 7  # Highlight #8 Sliding Window Attention by default
        status_msg = "[SPACE] toggle LIVE-SHM item (#5,#6,#8) | [A] sync to SHM | [Q] quit ([BOOT] = startup flag)"

        while True:
            stdscr.erase()
            h, w = stdscr.getmaxyx()
            m = prof.model
            hw = prof.hw
            stdscr.addstr(0, 0, f"=== llama-modchip v4.2.0 (Live SHM TUI) == Target: {m.filename} ==="[:w - 1], curses.A_BOLD)
            stdscr.addstr(1, 0, f"CPU: {hw.cpu_model} ({hw.num_ccds}x{hw.l3_per_ccd_mb:.0f}MB L3) | Arch: {m.arch_summary}"[:w - 1])
            stdscr.addstr(2, 0, "-" * min(w - 1, 96))

            for i, item in enumerate(prof.hacks):
                row = 3 + i * 2
                if row + 1 >= h - 4:
                    break
                attr = curses.A_REVERSE if i == idx else curses.A_NORMAL
                if item.safety == "LOCKED":
                    state_str = "[LOCK]"
                elif item.tier == "BOOT":
                    state_str = "[BOOT]"
                else:
                    state_str = "[ON]  " if item.enabled else "[OFF] "
                line1 = f" {state_str} {item.id}. {item.title} ({item.safety}) -> {item.value_str}"
                line2 = f"           {item.reason}"
                stdscr.addstr(row, 0, line1[:w - 1], attr)
                stdscr.addstr(row + 1, 0, line2[:w - 1])

            telemetry_line = _poll_live_telemetry(port)
            stdscr.addstr(h - 3, 0, "-" * min(w - 1, 96))
            stdscr.addstr(h - 2, 0, telemetry_line[:w - 1], curses.A_BOLD)
            stdscr.addstr(h - 1, 0, status_msg[:w - 1])
            stdscr.refresh()

            ch = stdscr.getch()
            if ch == -1:
                continue
            if ch in (ord("q"), ord("Q"), 27):
                break
            elif ch == curses.KEY_UP:
                idx = (idx - 1) % len(prof.hacks)
            elif ch == curses.KEY_DOWN:
                idx = (idx + 1) % len(prof.hacks)
            elif ch == ord(" "):
                sel = prof.hacks[idx]
                if sel.safety == "LOCKED":
                    status_msg = f"SAFETY LOCK: '{sel.title}' cannot be modified on {m.arch}!"
                elif sel.tier == "BOOT":
                    status_msg = f"BOOT-TIME FLAG: '{sel.title}' is set at llama-server launch (live toggles: #5,#6,#8)."
                else:
                    new_on = not sel.enabled
                    if sel.key == "l3_isolation":
                        prof.l3_window = default_l3_win if new_on else 262144
                    elif sel.key == "routecrack":
                        prof.rc_enabled = 1 if new_on else 0
                    elif sel.key == "hybrid_swa":
                        prof.attn_window = default_swa_win if new_on else 0
                    elif sel.key == "moe_pruning":
                        prof.moe_top_k = default_pruned_topk if new_on else m.expert_used_count
                    elif sel.key == "ccd_pinning":
                        prof.disable_chunking = 1 if new_on else 0
                    refresh_profile_hacks(prof)
                    written = write_modchip_shm(prof)
                    target_str = written[0] if written else SHM_PATH
                    status_msg = f"Applied live update: #{sel.id} -> {'ON' if prof.hacks[idx].enabled else 'OFF'} ({target_str})"
            elif ch in (ord("a"), ord("A")):
                written = write_modchip_shm(prof)
                target_str = ", ".join(written) if written else SHM_PATH
                status_msg = f"Synced live configuration to {target_str}."

    curses.wrapper(_tui_main)


def main() -> int:
    parser = argparse.ArgumentParser(description="Hardware & GGUF Auto-Profiler for CPU LLM Inference")
    parser.add_argument("--model", "-m", type=str, help="Path to target GGUF model")
    parser.add_argument("--audit", nargs="+", help="Audit and compare multiple GGUF models")
    parser.add_argument("--apply-shm", action="store_true", help="Write live config struct to per-UID shared memory (/dev/shm/llama_modchip_<uid>.bin)")
    parser.add_argument("--print-cmd", action="store_true", help="Print the optimal llama-server launch command")
    parser.add_argument("--bench", action="store_true", help="Run 1-command A/B benchmark (Stock vs llama-modchip) via llama-bench")
    parser.add_argument("--bench-bin", type=str, default=None, help="Optional path to llama-bench binary for --bench")
    default_port = _detect_default_port()
    parser.add_argument("--port", type=int, default=default_port, help=f"llama-server port for --print-cmd and --tui live telemetry (default: {default_port})")
    parser.add_argument("--swa", type=int, default=0, help="Opt-in approximate Sliding Window Attention size in tokens (default: 0 = full exact attention)")
    parser.add_argument("--json", action="store_true", help="Output profile as JSON")
    parser.add_argument("--tui", action="store_true", help="Launch interactive Curses TUI")
    args = parser.parse_args()

    hw = probe_hardware()

    if args.audit:
        profiles = []
        for path in args.audit:
            info = inspect_gguf(path)
            prof = compute_modchip_profile(hw, info, swa_override=args.swa)
            profiles.append(prof)
            print_profile_report(prof)
            if args.print_cmd:
                print("\n[OPTIMAL LAUNCH COMMAND]")
                print(build_launch_command(prof, port=args.port))
            print()
        print_multi_model_audit(profiles)
        return 0

    if not args.model:
        parser.error("Provide --model /path/to/model.gguf or --audit model1.gguf model2.gguf ...")

    info = inspect_gguf(args.model)
    prof = compute_modchip_profile(hw, info, swa_override=args.swa)

    if args.tui and not args.apply_shm:
        live_shm = read_modchip_shm()
        if live_shm is not None:
            sync_profile_from_live_shm(prof, live_shm, swa_override=args.swa)

    written_shm: List[str] = []
    if args.apply_shm:
        written_shm = write_modchip_shm(prof)
        if not written_shm:
            print("[ERROR] Failed to write Modchip SHM block to any runtime directory.", file=sys.stderr)
            return 1

    if args.tui:
        run_tui(prof, port=args.port)
        return 0

    if args.bench:
        print_profile_report(prof)
        return run_ab_benchmark(prof, bench_bin=args.bench_bin)

    if args.json:
        print(json.dumps({
            "hardware": hw.__dict__,
            "model": info.__dict__,
            "modchip": {
                "l3_window": prof.l3_window,
                "attn_window": prof.attn_window,
                "attn_sinks": prof.attn_sinks,
                "swa_stride": prof.swa_stride,
                "disable_chunking": prof.disable_chunking,
                "rc_enabled": prof.rc_enabled,
                "rc_cert": [prof.rc_cert_d0, prof.rc_cert_d1, prof.rc_cert_d2],
                "moe_top_k": prof.moe_top_k,
            },
        }, indent=2))
        return 0

    print_profile_report(prof)
    if args.apply_shm and written_shm:
        primary_shm = written_shm[0]
        print(f"\n[SHM LIVE HOOK] Wrote {os.path.getsize(primary_shm)} bytes to {', '.join(written_shm)} (magic=0x{SHM_MAGIC:08X})")
    if args.print_cmd:
        print("\n[AUTO-GENERATED LAUNCH COMMAND]")
        print(build_launch_command(prof, port=args.port))
    return 0


if __name__ == "__main__":
    sys.exit(main())
