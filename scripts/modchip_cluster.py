#!/usr/bin/env python3
"""
modchip_cluster.py — Secure Multi-Node CPU/Hybrid Cluster Orchestrator for llama-modchip
========================================================================================
Pools RAM across 2 or more ordinary machines over standard 1 Gbps LAN (or SSH tunnels)
to run large MoE GGUF models (e.g., 176.5B Qwen3.8, 284B DeepSeek-V4, 30B Nemotron)
using llama-modchip's hardened ggml-rpc engine, FRACTAL_64/VQ3-64 SIMD kernels,
SF1Bit-OCB local LM head, and RouteCrack 2.0 speculative RTT amortization.

Security Model (Fail-Closed):
  - Loopback-only by default: ggml-rpc-server binds 127.0.0.1 unless a >=32-char
    HMAC-SHA256 PSK is provided via a chmod 0600 file or MODCHIP_RPC_TOKEN.
  - SSH Tunnel Mode (--ssh-workers): binds workers strictly to 127.0.0.1 and
    forwards encrypted TCP tunnels via OpenSSH (-L 127.0.0.1:<local>:127.0.0.1:<remote>).
  - Direct LAN Mode (--workers): enforces mutual HMAC-SHA256 challenge-response
    authentication (MODCHIP_RPC_AUTH_V1) on both client and server.

Subcommands:
  keygen   Generate a 256-bit (64-hex) PSK with strict 0600 permissions
  worker   Start a hardened ggml-rpc-server worker on this machine
  plan     Inspect GGUF + live/specified worker RAM and compute optimal layer/tensor split
  start    Launch managed SSH tunnels (if any), verify workers, start llama-server + gateway
  doctor   Measure worker RTT, verify HMAC-SHA256 auth + RPC device memory + binary readiness
  status   Show live cluster coordinator, gateway, worker, and SSH tunnel status
  stop     Cleanly stop coordinator, gateway, local worker, and managed SSH tunnels
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import ipaddress
import json
import math
import os
import re
import secrets
import shlex
import shutil
import signal
import socket
import stat
import statistics
import struct
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_SCRIPTS_DIR)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import llama_modchip as mc  # noqa: E402
from _cpu_topology import enumerate_online_physical_cores  # noqa: E402

# Wire constants synchronized with ggml/src/ggml-rpc/rpc-auth.h & ggml-rpc.cpp
RPC_AUTH_MAGIC = b"MRPA"
RPC_AUTH_VERSION = 1
RPC_AUTH_NONCE_SIZE = 32
RPC_AUTH_TAG_SIZE = 32
RPC_MIN_TOKEN_LEN = 32

RPC_CMD_GET_DEVICE_MEMORY = 11
RPC_CMD_HELLO = 14
RPC_CMD_DEVICE_COUNT = 15
RPC_CONN_CAPS_SIZE = 24

# Architectures where upstream llm_arch_supports_sm_tensor() returns false
SM_TENSOR_UNSUPPORTED_ARCHS = frozenset({
    "apertus",
    "clover_moe",
    "zaya1",
    "grok",
    "mpt",
    "bloom",
    "jais",
    "refact",
    "plamo2",
    "minicpm3",
    "gemma3n",
    "mamba",
    "mamba2",
    "jamba",
    "falcon-h1",
    "inkling2",
    "inkling2_loop",
    "olmo2",
    "olmoe",
    "deepseek2",
    "deepseek2-ocr",
    "deepseek32",
    "hy_v4",
    "hy_v4_flash",
    "dots3note",
    "xing4_0",
    "glm-dsa",
    "bitnet",
    "t5",
    "nemotron_h",
    "nemotron_h_moe",
    "granitehybrid",
    "minimax-01",
    "minimax-m2",
    "minimax-m3",
    "mistral4",
    "mistral-large4",
    "mellum",
    "flint",
    "laguna",
    "kimi-linear",
    "bailingmoe3",
    "kimi-k3",
    "kimi-k31",
    "raon1",
    "qwen3tts",
    "limite",
})

_SSH_USER_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_HOST_PLAIN_RE = re.compile(r"^[A-Za-z0-9._-]+$")
MAX_CLUSTER_WORKERS = 16


def _validate_numeric_bounds(args: argparse.Namespace) -> None:
    if hasattr(args, "port") and args.port is not None and not (1 <= args.port <= 65535):
        raise ValueError(f"--port must be in 1..65535 (got {args.port})")
    if hasattr(args, "gateway_port") and args.gateway_port is not None and not (1 <= args.gateway_port <= 65535):
        raise ValueError(f"--gateway-port must be in 1..65535 (got {args.gateway_port})")
    if hasattr(args, "threads") and args.threads is not None and args.threads < 1:
        raise ValueError(f"--threads must be >= 1 (got {args.threads})")
    if hasattr(args, "ctx_size") and args.ctx_size is not None and args.ctx_size < 64:
        raise ValueError(f"--ctx-size must be >= 64 (got {args.ctx_size})")
    if hasattr(args, "headroom_gib") and args.headroom_gib is not None:
        if not math.isfinite(args.headroom_gib) or args.headroom_gib < 0:
            raise ValueError(f"--headroom-gib must be finite and >= 0 (got {args.headroom_gib})")
    if hasattr(args, "coord_ram_gib") and args.coord_ram_gib is not None:
        if not math.isfinite(args.coord_ram_gib) or args.coord_ram_gib <= 0:
            raise ValueError(f"--coord-ram-gib must be finite and > 0 (got {args.coord_ram_gib})")
    if hasattr(args, "lan_mbps") and args.lan_mbps is not None:
        if not math.isfinite(args.lan_mbps) or args.lan_mbps <= 0:
            raise ValueError(f"--lan-mbps must be finite and > 0 (got {args.lan_mbps})")
    if hasattr(args, "lan_rtt_ms") and args.lan_rtt_ms is not None:
        if not math.isfinite(args.lan_rtt_ms) or args.lan_rtt_ms < 0:
            raise ValueError(f"--lan-rtt-ms must be finite and >= 0 (got {args.lan_rtt_ms})")
    if hasattr(args, "startup_timeout") and args.startup_timeout is not None and args.startup_timeout < 1:
        raise ValueError(f"--startup-timeout must be >= 1 (got {args.startup_timeout})")


# ---------------------------------------------------------------------------
# Workspace & Security Helpers (Fail-Closed)
# ---------------------------------------------------------------------------
def detect_workspace_dir() -> Path:
    env_ws = os.environ.get("WORKSPACE_DIR", "").strip()
    if env_ws:
        return Path(env_ws)
    marker = Path(_REPO_ROOT) / ".modchip_workspace"
    if marker.is_file():
        try:
            saved = marker.read_text(encoding="utf-8").splitlines()[0].strip()
            if saved:
                return Path(saved)
        except (OSError, IndexError):
            pass
    return Path(_REPO_ROOT) / "workspace"


def cluster_run_dir() -> Path:
    d = detect_workspace_dir() / "run" / "cluster"
    d.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(d, 0o700)
    except OSError:
        pass
    return d


def default_token_path() -> Path:
    return cluster_run_dir() / "rpc.token"


def is_loopback_host(host: str) -> bool:
    """True strictly for canonical loopback addresses; everything else fails closed."""
    h = (host or "").strip().lower()
    if h in ("localhost", "localhost."):
        return True
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
        if ":" not in h:
            return False
    if ":" in h:
        h = h.split("%", 1)[0]
    try:
        ip = ipaddress.ip_address(h)
    except ValueError:
        return False
    mapped = getattr(ip, "ipv4_mapped", None)
    return ip.is_loopback or (mapped is not None and mapped.is_loopback)


def generate_token_file(out_path: Path, force: bool = False) -> str:
    """Atomically creates/rotates a 256-bit (64-hex) PSK file with strict 0600 permissions."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(32)
    payload = (token + "\n").encode("ascii")
    nofollow = getattr(os, "O_NOFOLLOW", 0)

    if not force:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | nofollow
        try:
            fd = os.open(str(out_path), flags, 0o600)
        except FileExistsError as exc:
            raise ValueError(
                f"Token file already exists at {out_path} (pass --force to rotate it)."
            ) from exc
        except OSError as exc:
            raise ValueError(f"Cannot create token file '{out_path}': {exc}") from exc
        try:
            try:
                os.fchmod(fd, 0o600)
            except (AttributeError, OSError):
                pass
            os.write(fd, payload)
            try:
                os.fsync(fd)
            except OSError:
                pass
        finally:
            os.close(fd)
        return token

    # Atomic replacement for --force: write 0600 temp file in same directory, fsync, then os.replace()
    if out_path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink token path '{out_path}'")
    tmp_path = out_path.parent / f".{out_path.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | nofollow
    try:
        fd = os.open(str(tmp_path), flags, 0o600)
    except OSError as exc:
        raise ValueError(f"Cannot create temporary token file in '{out_path.parent}': {exc}") from exc
    try:
        try:
            os.fchmod(fd, 0o600)
        except (AttributeError, OSError):
            pass
        os.write(fd, payload)
        try:
            os.fsync(fd)
        except OSError:
            pass
    except BaseException:
        os.close(fd)
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise
    os.close(fd)
    try:
        os.replace(str(tmp_path), str(out_path))
    except OSError as exc:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise ValueError(f"Cannot atomically replace token file '{out_path}': {exc}") from exc
    return token


def load_token_file(path: str) -> str:
    """TOCTOU-safe, FIFO-safe read & validation of a chmod 0600 regular token file."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"Cannot open RPC auth token file '{path}' (refusing symlinks/unreadable): {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"RPC auth token file '{path}' must be a regular file")
        if os.name != "nt" and (st.st_mode & 0o077) != 0:
            raise ValueError(
                f"RPC auth token file '{path}' has insecure permissions ({oct(st.st_mode & 0o777)}); "
                "run 'chmod 0600' first"
            )
        if st.st_size <= 0 or st.st_size > 4096:
            raise ValueError(f"RPC auth token file '{path}' has invalid size ({st.st_size} B)")
        chunks = bytearray()
        while len(chunks) <= 4096:
            chunk = os.read(fd, 4097 - len(chunks))
            if not chunk:
                break
            chunks.extend(chunk)
        if len(chunks) == 0 or len(chunks) > 4096:
            raise ValueError(f"RPC auth token file '{path}' exceeds maximum allowed size (4096 B)")
    finally:
        os.close(fd)
    try:
        token = chunks.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise ValueError(f"RPC auth token file '{path}' is not valid UTF-8") from exc
    if len(token) < RPC_MIN_TOKEN_LEN:
        raise ValueError(
            f"RPC auth token in '{path}' is too short ({len(token)} < {RPC_MIN_TOKEN_LEN} chars); "
            "generate one with './modchip cluster keygen'"
        )
    return token


def resolve_auth_token(token_file: Optional[str] = None) -> Tuple[str, Optional[str]]:
    """Returns (token, token_file_path_if_any). Raises ValueError on misconfiguration."""
    if token_file:
        return load_token_file(token_file), str(Path(token_file).resolve())
    env_file = os.environ.get("MODCHIP_RPC_TOKEN_FILE", "").strip()
    if env_file:
        return load_token_file(env_file), str(Path(env_file).resolve())
    env_tok = os.environ.get("MODCHIP_RPC_TOKEN", "").strip()
    if env_tok:
        if len(env_tok) < RPC_MIN_TOKEN_LEN:
            raise ValueError(
                f"MODCHIP_RPC_TOKEN must be at least {RPC_MIN_TOKEN_LEN} characters "
                "(generate one with './modchip cluster keygen')"
            )
        return env_tok, None
    return "", None


def _validate_host_string(host: str, is_ipv6: bool = False) -> str:
    h = host.strip()
    if not h or h.startswith("-"):
        raise ValueError(f"Unsafe or invalid host: '{host}'")
    if is_ipv6:
        base = h.split("%", 1)[0]
        try:
            ip = ipaddress.ip_address(base)
        except ValueError as exc:
            raise ValueError(f"Invalid IPv6 address: '{host}'") from exc
        if ip.version != 6:
            raise ValueError(f"Expected IPv6 address inside brackets: '{host}'")
        return h
    if not _HOST_PLAIN_RE.fullmatch(h):
        raise ValueError(f"Unsafe or invalid host: '{host}'")
    return h


def parse_worker_spec(raw: str) -> Tuple[str, int, Optional[float]]:
    """Parses 'host[:port][=ram_gib]' (supports IPv6 '[::1]:50052=32')."""
    s = raw.strip()
    if not s:
        raise ValueError("Empty worker specification")
    ram_gib: Optional[float] = None
    if "=" in s:
        s, ram_str = s.rsplit("=", 1)
        try:
            ram_gib = float(ram_str)
            if ram_gib <= 0 or not math.isfinite(ram_gib):
                raise ValueError()
        except ValueError as exc:
            raise ValueError(f"Invalid RAM size in worker spec '{raw}': '{ram_str}'") from exc
    is_ipv6 = False
    if s.startswith("["):
        m = re.fullmatch(r"\[([0-9a-fA-F:.%A-Za-z0-9_-]+)\](?::(\d+))?", s)
        if not m:
            raise ValueError(f"Invalid IPv6 worker spec: '{raw}'")
        host = m.group(1)
        port = int(m.group(2)) if m.group(2) else 50052
        is_ipv6 = True
    elif ":" in s:
        host, port_s = s.rsplit(":", 1)
        try:
            port = int(port_s)
        except ValueError as exc:
            raise ValueError(f"Invalid port in worker spec '{raw}'") from exc
    else:
        host = s
        port = 50052
    host = _validate_host_string(host, is_ipv6=is_ipv6)
    if not (1 <= port <= 65535):
        raise ValueError(f"Port out of range (1..65535): {port}")
    return host, port, ram_gib


def parse_ssh_worker_spec(raw: str) -> Tuple[str, int, Optional[float]]:
    """Parses '[user@]host[:remote_rpc_port][=ram_gib]' for managed SSH tunneling."""
    s = raw.strip()
    if not s or s.startswith("-"):
        raise ValueError(f"Invalid SSH worker target: '{raw}'")
    ram_gib: Optional[float] = None
    if "=" in s:
        s, ram_str = s.rsplit("=", 1)
        try:
            ram_gib = float(ram_str)
            if ram_gib <= 0 or not math.isfinite(ram_gib):
                raise ValueError()
        except ValueError as exc:
            raise ValueError(f"Invalid RAM size in SSH worker spec '{raw}'") from exc
    if s.count("@") > 1:
        raise ValueError(f"Unsafe SSH worker target (multiple '@' signs): '{raw}'")
    user = ""
    host_port = s
    if "@" in s:
        user, host_port = s.split("@", 1)
        if not user or user.startswith("-") or not _SSH_USER_RE.fullmatch(user):
            raise ValueError(f"Unsafe SSH username in target '{raw}'")

    remote_port = 50052
    is_ipv6 = False
    if host_port.startswith("["):
        m = re.fullmatch(r"\[([0-9a-fA-F:.%A-Za-z0-9_-]+)\](?::(\d+))?", host_port)
        if not m:
            raise ValueError(f"Invalid IPv6 SSH worker target: '{raw}'")
        host = m.group(1)
        if m.group(2):
            remote_port = int(m.group(2))
        is_ipv6 = True
    elif ":" in host_port:
        host, maybe_port = host_port.rsplit(":", 1)
        if not maybe_port.isdigit():
            raise ValueError(f"Invalid port in SSH worker target '{raw}'")
        remote_port = int(maybe_port)
    else:
        host = host_port

    host = _validate_host_string(host, is_ipv6=is_ipv6)
    if not (1 <= remote_port <= 65535):
        raise ValueError(f"Remote RPC port out of range: {remote_port}")
    # OpenSSH accepts user@host (IPv6 literals without brackets as destination)
    target = f"{user}@{host}" if user else host
    return target, remote_port, ram_gib


def format_endpoint(host: str, port: int) -> str:
    if ":" in host and not host.startswith("["):
        return f"[{host}]:{port}"
    return f"{host}:{port}"


# ---------------------------------------------------------------------------
# Pure-Python MODCHIP_RPC_AUTH_V1 + ggml-rpc Live Worker Probe
# ---------------------------------------------------------------------------
def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError(f"RPC peer closed connection after {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def rpc_auth_client_handshake(sock: socket.socket, token: str) -> None:
    """Performs mutual HMAC-SHA256 challenge-response matching ggml/src/ggml-rpc/rpc-auth.h."""
    if not token:
        return
    challenge = _recv_exact(sock, 5 + RPC_AUTH_NONCE_SIZE)
    if challenge[:4] != RPC_AUTH_MAGIC or challenge[4] != RPC_AUTH_VERSION:
        raise PermissionError(
            "Unexpected RPC auth banner from worker (is ggml-rpc-server started with matching token?)"
        )
    server_nonce = challenge[5:]
    client_nonce = secrets.token_bytes(RPC_AUTH_NONCE_SIZE)
    key = token.encode("utf-8")
    client_tag = hmac.new(key, b"modchip-rpc-v1:rpc:c2s:" + server_nonce + client_nonce, hashlib.sha256).digest()
    sock.sendall(client_nonce + client_tag)

    server_tag = _recv_exact(sock, RPC_AUTH_TAG_SIZE)
    expected_s2c = hmac.new(key, b"modchip-rpc-v1:rpc:s2c:" + client_nonce + server_nonce, hashlib.sha256).digest()
    if not hmac.compare_digest(server_tag, expected_s2c):
        raise PermissionError("Server HMAC-SHA256 tag mismatch (possible MITM or token mismatch)")


def _rpc_send_call(sock: socket.socket, cmd: int, payload: bytes) -> bytes:
    header = struct.pack("<BQ", cmd, len(payload))
    sock.sendall(header + payload)
    (out_size,) = struct.unpack("<Q", _recv_exact(sock, 8))
    if out_size > 16 * 1024 * 1024:
        raise ValueError(f"Refusing oversized RPC response ({out_size} bytes)")
    return _recv_exact(sock, out_size) if out_size > 0 else b""


@dataclass
class WorkerProbeResult:
    endpoint: str
    host: str
    port: int
    reachable: bool
    authenticated: bool
    proto_version: str = ""
    device_count: int = 0
    free_gib: float = 0.0
    total_gib: float = 0.0
    rtt_ms_median: float = 0.0
    rtt_ms_p95: float = 0.0
    error: str = ""


def probe_rpc_worker(host: str, port: int, token: str = "", rtt_samples: int = 1, timeout: float = 3.0) -> WorkerProbeResult:
    """Connects to an RPC worker, runs HMAC-SHA256 auth + HELLO + DEVICE_COUNT + GET_DEVICE_MEMORY."""
    ep = format_endpoint(host, port)
    if not is_loopback_host(host) and not token:
        return WorkerProbeResult(
            endpoint=ep, host=host, port=port, reachable=False, authenticated=False,
            error="Refusing unauthenticated RPC probe to non-loopback host (provide --token-file or MODCHIP_RPC_TOKEN)",
        )
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(timeout)
            if token:
                rpc_auth_client_handshake(sock, token)
            hello_rsp = _rpc_send_call(sock, RPC_CMD_HELLO, b"\x00" * RPC_CONN_CAPS_SIZE)
            if len(hello_rsp) < 4:
                raise ValueError(f"Short HELLO response ({len(hello_rsp)} B)")
            major, minor, patch, _flags = struct.unpack("<BBBB", hello_rsp[:4])
            dev_rsp = _rpc_send_call(sock, RPC_CMD_DEVICE_COUNT, b"")
            (dev_count,) = struct.unpack("<I", dev_rsp[:4])
            total_free = 0
            total_mem = 0
            for dev_id in range(dev_count):
                mem_rsp = _rpc_send_call(sock, RPC_CMD_GET_DEVICE_MEMORY, struct.pack("<I", dev_id))
                free_b, tot_b = struct.unpack("<QQ", mem_rsp[:16])
                total_free += free_b
                total_mem += tot_b

            rtts: List[float] = []
            for _ in range(max(1, rtt_samples)):
                t0 = time.perf_counter()
                _ = _rpc_send_call(sock, RPC_CMD_DEVICE_COUNT, b"")
                rtts.append((time.perf_counter() - t0) * 1000.0)
            rtts.sort()
            p95_idx = min(len(rtts) - 1, int(math.ceil(0.95 * len(rtts))) - 1)
            return WorkerProbeResult(
                endpoint=ep,
                host=host,
                port=port,
                reachable=True,
                authenticated=bool(token),
                proto_version=f"{major}.{minor}.{patch}",
                device_count=dev_count,
                free_gib=total_free / (1024 ** 3),
                total_gib=total_mem / (1024 ** 3),
                rtt_ms_median=statistics.median(rtts),
                rtt_ms_p95=rtts[p95_idx],
            )
    except Exception as exc:
        return WorkerProbeResult(
            endpoint=ep, host=host, port=port, reachable=False, authenticated=False, error=str(exc)
        )


# ---------------------------------------------------------------------------
# Binary Discovery & Host Memory Inspection
# ---------------------------------------------------------------------------
def detect_binary(name: str, explicit: Optional[str] = None) -> Optional[str]:
    if explicit:
        p = Path(explicit)
        if p.is_file() and os.access(str(p), os.X_OK):
            return str(p)
        return None
    ws = detect_workspace_dir()
    candidates = [
        ws / "bin" / name,
        ws / "llama.cpp" / "build" / "bin" / name,
        Path(_REPO_ROOT) / "workspace" / "bin" / name,
        Path(_REPO_ROOT) / "workspace" / "llama.cpp" / "build" / "bin" / name,
    ]
    if name == "llama-server":
        candidates.insert(0, ws / "bin" / "llama-server-nemotron")
    for c in candidates:
        if c.is_file() and os.access(str(c), os.X_OK):
            return str(c)
    return shutil.which(name)


def binary_supports_rpc(server_bin: str) -> bool:
    try:
        res = subprocess.run([server_bin, "--help"], capture_output=True, text=True, timeout=5)
        return "--rpc" in (res.stdout + res.stderr)
    except Exception:
        return False


def local_ram_gib() -> Tuple[float, float]:
    """Returns (available_gib, total_gib) for the local Linux/macOS host."""
    total_b = 0
    avail_b = 0
    if os.path.isfile("/proc/meminfo"):
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        total_b = int(line.split()[1]) * 1024
                    elif line.startswith("MemAvailable:"):
                        avail_b = int(line.split()[1]) * 1024
        except OSError:
            pass
    if total_b == 0 and hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_sz = os.sysconf("SC_PAGE_SIZE")
            total_b = pages * page_sz
            avail_b = int(total_b * 0.8)
        except (ValueError, OSError):
            pass
    if total_b == 0:
        total_b = 16 * (1024 ** 3)
        avail_b = 12 * (1024 ** 3)
    if avail_b == 0:
        avail_b = int(total_b * 0.8)
    return avail_b / (1024 ** 3), total_b / (1024 ** 3)


def optimal_worker_threads() -> int:
    phys = enumerate_online_physical_cores()
    n_phys = len(phys) if phys else (os.cpu_count() or 4)
    if n_phys <= 2:
        return n_phys
    return max(2, n_phys - 1)


# ---------------------------------------------------------------------------
# Heterogeneous RAM-Aware Layer Split & 1 Gbps Network Math Planner
# ---------------------------------------------------------------------------
@dataclass
class WorkerNodeSpec:
    endpoint: str
    ram_gib: float
    source: str = "manual"  # 'live' or 'manual'


@dataclass
class ClusterPlan:
    model_path: str
    model_filename: str
    arch: str
    total_layers: int
    has_mtp: bool
    model_size_gib: float
    kv_est_gib: float
    split_mode: str
    coord_ram_gib: float
    coord_usable_gib: float
    coord_layers: int
    offload_ngl: int
    workers: List[WorkerNodeSpec]
    worker_layers: List[int]
    tensor_split: List[float]
    pinned_overrides: List[str]
    rpc_endpoints: List[str]
    feasible: bool
    shortfall_gib: float
    warnings: List[str] = field(default_factory=list)
    net_math: Dict[str, Any] = field(default_factory=dict)
    nextn_layers: int = 0


def estimate_pinned_head_gib(model: mc.GGUFModelInfo) -> float:
    """Rough upper bound for token_embd + output.weight + optional NextN/MTP layers pinned on coordinator."""
    # Typical Q4/Q8 embedding + head is ~6-10% of model size, capped cleanly
    frac = 0.08 if not model.has_mtp else 0.11
    return max(0.25, min(6.0, model.file_size_gib * frac))


def compute_cluster_plan(
    model: mc.GGUFModelInfo,
    coord_ram_gib: float,
    workers: Sequence[WorkerNodeSpec],
    split_mode: str = "layer",
    ctx_size: int = 8192,
    headroom_gib: float = 4.0,
    lan_mbps: float = 940.0,
    lan_rtt_ms: float = 0.35,
    pin_head_local: bool = True,
) -> ClusterPlan:
    if not workers:
        raise ValueError("At least 1 worker is required for a multi-node cluster plan")
    if len(workers) > MAX_CLUSTER_WORKERS:
        raise ValueError(
            f"Too many RPC workers ({len(workers)} > {MAX_CLUSTER_WORKERS}, matching llama_max_devices())"
        )
    if split_mode not in ("layer", "tensor"):
        raise ValueError(f"Unsupported split_mode '{split_mode}' (choose 'layer' or 'tensor')")

    warnings: List[str] = []
    total_layers = max(1, model.block_count)
    nextn_layers = int(getattr(model, "nextn_layers", 0) or 0)
    if nextn_layers <= 0 and model.has_mtp:
        nextn_layers = 1
    if nextn_layers >= total_layers:
        nextn_layers = max(0, total_layers - 1)
    trunk_layers = total_layers - nextn_layers
    kv_est_gib = (max(model.kv_bytes_per_tok_q8q4, 1024) * ctx_size) / (1024 ** 3)
    pinned_gib = estimate_pinned_head_gib(model) if pin_head_local else 0.0

    # Reserve headroom per node (min(headroom_gib, 22% of node RAM) so small 8-16 GiB test boxes work)
    coord_reserve = min(headroom_gib, coord_ram_gib * 0.22)
    coord_usable = max(0.0, coord_ram_gib - coord_reserve)
    worker_usables = [max(0.0, w.ram_gib - min(headroom_gib, w.ram_gib * 0.22)) for w in workers]

    pinned_overrides: List[str] = []
    if pin_head_local and split_mode == "layer":
        # Anchored regexes: NEVER match blk.N.attn_output.weight!
        pinned_overrides.extend([
            r"^token_embd\.weight$=CPU",
            r"^output_norm\.weight$=CPU",
            r"^output\.weight$=CPU",
        ])
        for il in range(trunk_layers, total_layers):
            pinned_overrides.append(rf"^blk\.{il}\.=CPU")

    if split_mode == "tensor":
        if model.arch in SM_TENSOR_UNSUPPORTED_ARCHS:
            raise ValueError(
                f"Architecture '{model.arch}' does not support --split-mode tensor in llama.cpp "
                "(use --split-mode layer instead)."
            )
        if len(workers) != 2:
            warnings.append(
                f"CPU pairwise AllReduce currently requires exactly 2 RPC workers (got {len(workers)}); "
                "use --split-mode layer for 3+ heterogeneous CPU nodes."
            )
        total_worker_usable = sum(worker_usables)
        needed = model.file_size_gib + kv_est_gib
        feasible = total_worker_usable >= needed
        shortfall = max(0.0, needed - total_worker_usable)
        # Equal tensor split across workers
        tsplit = [round(1.0 / len(workers), 4) for _ in workers]
        worker_layers = [trunk_layers for _ in workers]
        coord_layers = 0
        offload_ngl = total_layers + 1
    else:
        # Layer/pipeline split: Coordinator keeps pinned head + proportional share of trunk layers;
        # Workers hold the remaining trunk layers in proportion to their usable RAM!
        total_usable = coord_usable + sum(worker_usables)
        needed = model.file_size_gib + kv_est_gib
        feasible = total_usable >= needed
        shortfall = max(0.0, needed - total_usable)

        coord_trunk_budget = max(0.0, coord_usable - pinned_gib - kv_est_gib * 0.35)
        worker_trunk_budgets = [max(0.0, u - kv_est_gib * (0.65 / len(workers))) for u in worker_usables]
        sum_worker_budget = sum(worker_trunk_budgets)
        sum_all_budget = coord_trunk_budget + sum_worker_budget

        if sum_all_budget <= 0.0:
            # Fallback proportional to raw RAM when headroom exceeds small-box test memory
            coord_share = coord_ram_gib / (coord_ram_gib + sum(w.ram_gib for w in workers))
            raw_w_shares = [w.ram_gib for w in workers]
        else:
            coord_share = coord_trunk_budget / sum_all_budget
            raw_w_shares = worker_trunk_budgets if sum_worker_budget > 0 else [w.ram_gib for w in workers]

        coord_layers = int(round(trunk_layers * coord_share))
        # Ensure at least 1 layer goes to workers so the cluster actually uses worker RAM
        coord_layers = max(0, min(trunk_layers - 1, coord_layers))
        # Exact llama-model.cpp:1959 formula:
        #   i_gpu_start = max(n_layer_all + 1 - n_gpu_layers, 0)
        # Setting offload_ngl = (total_layers + 1) - coord_layers yields i_gpu_start == coord_layers
        # so layers [0 .. coord_layers-1] stay on coordinator CPU, [coord_layers .. trunk_layers-1]
        # offload to RPC workers, and [trunk_layers .. total_layers-1] + output stay pinned on CPU via -ot.
        offload_ngl = (total_layers + 1) - coord_layers
        remote_trunk_layers = trunk_layers - coord_layers

        tot_ws = sum(raw_w_shares) or float(len(workers))
        tsplit = [round(x / tot_ws, 4) for x in raw_w_shares]
        # Compute integer per-worker trunk layer counts summing to remote_trunk_layers
        worker_layers = [int(math.floor(remote_trunk_layers * s)) for s in tsplit]
        rem = remote_trunk_layers - sum(worker_layers)
        if rem > 0:
            order = sorted(
                range(len(workers)),
                key=lambda i: (remote_trunk_layers * tsplit[i]) - worker_layers[i],
                reverse=True,
            )
            for idx in order[:rem]:
                worker_layers[idx] += 1

    # 1 Gbps Ethernet Network Bandwidth & Latency Math
    d_model = max(256, model.embedding_length)
    vocab_est = 248320 if model.arch in ("qwen4exp", "qwen35moe") else 131072
    bps = (lan_mbps * 1_000_000.0) / 8.0
    hidden_f32_b = d_model * 4
    naive_logits_b = vocab_est * 4

    if split_mode == "layer":
        # Coordinator <-> Worker stages: 1 stage boundary per active worker stage
        n_boundaries = len(workers) if coord_layers > 0 else max(1, len(workers) - 1)
        # Forward send (hidden + residual = 2*d_model) + return (1*d_model)
        pinned_bytes_tok = n_boundaries * (3 * hidden_f32_b)
        naive_bytes_tok = (n_boundaries * 2 * hidden_f32_b) + naive_logits_b
        pinned_net_ms_n1 = n_boundaries * lan_rtt_ms + (pinned_bytes_tok / bps) * 1000.0
        naive_net_ms_n1 = n_boundaries * lan_rtt_ms + (naive_bytes_tok / bps) * 1000.0
        # RouteCrack 2.0 verifies ~4 tokens per forward pass -> amortizes RTT 4x!
        rc2_b = 4
        pinned_net_ms_rc2_per_tok = (n_boundaries * lan_rtt_ms + (pinned_bytes_tok * rc2_b / bps) * 1000.0) / rc2_b
        naive_net_ms_rc2_per_tok = (n_boundaries * lan_rtt_ms + (naive_bytes_tok * rc2_b / bps) * 1000.0) / rc2_b
        net_math = {
            "mode": "pipeline_layer",
            "stage_boundaries": n_boundaries,
            "hidden_f32_bytes": hidden_f32_b,
            "pinned_bytes_per_tok": pinned_bytes_tok,
            "naive_logits_bytes_per_tok": naive_bytes_tok,
            "bandwidth_reduction_x": round(naive_bytes_tok / max(1, pinned_bytes_tok), 1),
            "lan_mbps": lan_mbps,
            "lan_rtt_ms": lan_rtt_ms,
            "pinned_net_ms_per_tok_n1": round(pinned_net_ms_n1, 3),
            "naive_net_ms_per_tok_n1": round(naive_net_ms_n1, 3),
            "pinned_net_ms_per_tok_rc2_b4": round(pinned_net_ms_rc2_per_tok, 3),
            "naive_net_ms_per_tok_rc2_b4": round(naive_net_ms_rc2_per_tok, 3),
        }
    else:
        n_allreduces = trunk_layers * 2
        q8_bytes_row = ((d_model + 63) // 64) * 66
        f32_net_ms_n1 = n_allreduces * (lan_rtt_ms + (hidden_f32_b / bps) * 1000.0)
        q8_net_ms_n1 = n_allreduces * (lan_rtt_ms + (q8_bytes_row / bps) * 1000.0)
        rc2_b = 4
        q8_net_ms_rc2_per_tok = (n_allreduces * (lan_rtt_ms + (q8_bytes_row * rc2_b / bps) * 1000.0)) / rc2_b
        net_math = {
            "mode": "tensor_parallel",
            "allreduces_per_pass": n_allreduces,
            "hidden_f32_bytes": hidden_f32_b,
            "hidden_q8_bytes": q8_bytes_row,
            "lan_mbps": lan_mbps,
            "lan_rtt_ms": lan_rtt_ms,
            "f32_net_ms_per_tok_n1": round(f32_net_ms_n1, 2),
            "q8_net_ms_per_tok_n1": round(q8_net_ms_n1, 2),
            "q8_net_ms_per_tok_rc2_b4": round(q8_net_ms_rc2_per_tok, 2),
        }

    return ClusterPlan(
        model_path=model.path,
        model_filename=model.filename,
        arch=model.arch,
        total_layers=trunk_layers,
        has_mtp=model.has_mtp,
        model_size_gib=round(model.file_size_gib, 2),
        kv_est_gib=round(kv_est_gib, 2),
        split_mode=split_mode,
        coord_ram_gib=round(coord_ram_gib, 2),
        coord_usable_gib=round(coord_usable, 2),
        coord_layers=coord_layers,
        offload_ngl=offload_ngl,
        workers=list(workers),
        worker_layers=worker_layers,
        tensor_split=tsplit,
        pinned_overrides=pinned_overrides,
        rpc_endpoints=[w.endpoint for w in workers],
        feasible=feasible,
        shortfall_gib=round(shortfall, 2),
        warnings=warnings,
        net_math=net_math,
        nextn_layers=nextn_layers,
    )


def build_cluster_server_args(
    plan: ClusterPlan,
    server_bin: str,
    host: str = "127.0.0.1",
    port: int = 8789,
    ctx_size: int = 8192,
    threads: Optional[int] = None,
    routecrack: bool = True,
    sf1bit: Optional[str] = None,
    extra_args: Sequence[str] = (),
) -> List[str]:
    t = threads or optimal_worker_threads()
    cmd: List[str] = [
        server_bin,
        "-m", plan.model_path,
        "--host", host,
        "--port", str(port),
        "-t", str(t),
        "-c", str(ctx_size),
        "-np", "1",
        "--flash-attn", "on",
        "--rpc", ",".join(plan.rpc_endpoints),
        "-ngl", str(plan.offload_ngl),
        "-sm", plan.split_mode,
        "--no-webui",
    ]
    if len(plan.tensor_split) > 1:
        cmd.extend(["--tensor-split", ",".join(f"{x:.4f}" for x in plan.tensor_split)])
    for ov in plan.pinned_overrides:
        cmd.extend(["-ot", ov])
    if routecrack:
        cmd.extend(["--spec-type", "routecrack2"])
    if sf1bit:
        cmd.extend(["--sf1bit-lmhead", sf1bit])
    cmd.extend(extra_args)
    return cmd


def print_plan_report(plan: ClusterPlan, cmd: Optional[Sequence[str]] = None) -> None:
    w_box = 92
    def row(text: str) -> None:
        print(f"| {text[:w_box]:<{w_box}} |")

    border = "+" + "-" * (w_box + 2) + "+"
    print(border)
    row("llama-modchip Multi-Node Cluster Plan")
    print(border)
    row(f"Model       : {plan.model_filename:<48} | Size: {plan.model_size_gib:>6.2f} GiB")
    row(
        f"Architecture: {plan.arch:<24} | Layers: {plan.total_layers:<4} | "
        f"MTP: {'yes' if plan.has_mtp else 'no':<3} | Mode: {plan.split_mode}"
    )
    feas = "YES (0 swap)" if plan.feasible else f"NO (short {plan.shortfall_gib:.2f} GiB)"
    row(f"KV Estimate : {plan.kv_est_gib:>6.2f} GiB              | Feasible: {feas}")
    print(border)
    row(
        f"Coordinator : {plan.coord_ram_gib:>6.1f} GiB RAM ({plan.coord_usable_gib:>5.1f} GiB usable) "
        f"-> {plan.coord_layers:>3} layers + local head/MTP"
    )
    for w, n_l, frac in zip(plan.workers, plan.worker_layers, plan.tensor_split):
        tag = f"{w.endpoint} ({w.source})"
        row(f"Worker      : {tag:<36} | {w.ram_gib:>5.1f} GiB -> {n_l:>3} layers (split={frac:.2f})")
    print(border)
    nm = plan.net_math
    if nm.get("mode") == "pipeline_layer":
        row(
            f"1 Gbps LAN  : {nm['pinned_bytes_per_tok'] / 1024:.1f} KiB/tok (pinned) vs "
            f"{nm['naive_logits_bytes_per_tok'] / 1024:.1f} KiB/tok (naive) -> "
            f"{nm['bandwidth_reduction_x']:.1f}x less wire!"
        )
        row(
            f"Net Latency : {nm['pinned_net_ms_per_tok_n1']:.2f} ms/tok (N=1) -> "
            f"{nm['pinned_net_ms_per_tok_rc2_b4']:.2f} ms/tok (RouteCrack 2.0 B=4) @ {nm['lan_rtt_ms']}ms RTT"
        )
    else:
        row(
            f"1 Gbps TP   : {nm['allreduces_per_pass']} AllReduces/pass | "
            f"F32: {nm['f32_net_ms_per_tok_n1']:.1f} ms | "
            f"Q8: {nm['q8_net_ms_per_tok_n1']:.1f} ms (RC2 B=4: {nm['q8_net_ms_per_tok_rc2_b4']:.1f} ms/tok)"
        )
    print(border)
    for w_msg in plan.warnings:
        print(f"[!] WARNING: {w_msg}")
    if cmd:
        print("\n[LAUNCH COMMAND]")
        print(" \\\n  ".join(shlex.quote(c) for c in cmd))


# ---------------------------------------------------------------------------
# Managed SSH Tunnel Lifecycle
# ---------------------------------------------------------------------------
def _pick_free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _sanitized_env_without_rpc_tokens() -> Dict[str, str]:
    env = os.environ.copy()
    env.pop("MODCHIP_RPC_TOKEN", None)
    env.pop("MODCHIP_RPC_TOKEN_FILE", None)
    return env


def _build_cluster_gateway_env(coord_base_url: str, gateway_port: int) -> Dict[str, str]:
    """Build sanitized gateway env pinning both LLAMA_BACKEND_URL and UPSTREAM_BASE to coordinator."""
    gw_env = _sanitized_env_without_rpc_tokens()
    gw_env["GATEWAY_HOST"] = "127.0.0.1"
    gw_env["GATEWAY_PORT"] = str(gateway_port)
    gw_env["UPSTREAM_BASE"] = coord_base_url
    gw_env["LLAMA_BACKEND_URL"] = coord_base_url
    return gw_env


def _read_proc_start_ticks(pid: int) -> Optional[int]:
    """Reads Linux /proc/<pid>/stat field 22 (starttime in clock ticks) to prevent PID-reuse kills."""
    stat_path = f"/proc/{pid}/stat"
    try:
        raw = Path(stat_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    rparen = raw.rfind(")")
    if rparen < 0:
        return None
    fields = raw[rparen + 2 :].split()
    # Field 3 is index 0 after ')'; field 22 (starttime) is index 19
    if len(fields) <= 19:
        return None
    try:
        return int(fields[19])
    except ValueError:
        return None


def _read_proc_cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        return raw.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def _write_pid_record(pid_file: Path, pid: int, exe_hint: str) -> Dict[str, Any]:
    rec: Dict[str, Any] = {
        "pid": int(pid),
        "exe_hint": exe_hint,
        "start_ticks": _read_proc_start_ticks(pid),
    }
    pid_file.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    return rec


def _read_pid_record(pid_file: Path) -> Optional[Dict[str, Any]]:
    if not pid_file.is_file():
        return None
    raw = pid_file.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return None
    if raw.startswith("{"):
        try:
            data = json.loads(raw)
            if isinstance(data, dict) and isinstance(data.get("pid"), int):
                return data
        except (ValueError, TypeError):
            return None
        return None
    try:
        return {"pid": int(raw), "exe_hint": "", "start_ticks": None}
    except ValueError:
        return None


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _pid_matches_record(rec: Optional[Dict[str, Any]]) -> bool:
    if not rec:
        return False
    pid = int(rec.get("pid", 0))
    if not _pid_alive(pid):
        return False
    expected_ticks = rec.get("start_ticks")
    if expected_ticks is not None:
        cur_ticks = _read_proc_start_ticks(pid)
        if cur_ticks is not None and cur_ticks != expected_ticks:
            return False
    exe_hint = str(rec.get("exe_hint") or "").strip()
    if exe_hint:
        cmdline = _read_proc_cmdline(pid)
        if cmdline and exe_hint not in cmdline:
            return False
    return True


def _stop_pid(pid: int, label: str, start_ticks: Optional[int] = None, exe_hint: str = "") -> None:
    if not _pid_alive(pid):
        return
    rec = {"pid": pid, "start_ticks": start_ticks, "exe_hint": exe_hint}
    if not _pid_matches_record(rec):
        print(
            f"[!] Refusing to signal {label} PID {pid}: process identity changed (PID reused); skipping.",
            file=sys.stderr,
        )
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return
    for _ in range(25):
        if not _pid_matches_record(rec):
            print(f"[+] Stopped {label} (PID {pid})")
            return
        time.sleep(0.1)
    if _pid_matches_record(rec):
        try:
            os.kill(pid, signal.SIGKILL)
            print(f"[+] Force-stopped {label} (PID {pid})")
        except OSError:
            pass


def start_ssh_tunnel(
    target: str,
    remote_port: int,
    local_port: Optional[int] = None,
    timeout: float = 10.0,
    token: str = "",
    log_path: Optional[Path] = None,
) -> Tuple[int, subprocess.Popen, WorkerProbeResult]:
    if not shutil.which("ssh"):
        raise RuntimeError("OpenSSH 'ssh' client not found in PATH")
    lp = local_port or _pick_free_local_port()
    if log_path is None:
        log_dir = detect_workspace_dir() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"cluster_ssh_{lp}.log"
    else:
        log_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ssh",
        "-N",
        "-T",
        "-o", "BatchMode=yes",
        "-o", "ExitOnForwardFailure=yes",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=3",
        "-L", f"127.0.0.1:{lp}:127.0.0.1:{remote_port}",
        "--",
        target,
    ]
    env = _sanitized_env_without_rpc_tokens()
    with open(log_path, "ab") as lf:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=lf,
            start_new_session=True,
        )
    deadline = time.time() + timeout
    last_err = ""
    while time.time() < deadline:
        if proc.poll() is not None:
            try:
                err_tail = log_path.read_text(encoding="utf-8", errors="replace")[-500:].strip()
            except OSError:
                err_tail = ""
            raise RuntimeError(
                f"SSH tunnel to '{target}' exited early (rc={proc.returncode}): {err_tail or 'see ' + str(log_path)}"
            )
        pr = probe_rpc_worker("127.0.0.1", lp, token=token, rtt_samples=3, timeout=min(1.5, max(0.3, deadline - time.time())))
        if pr.reachable:
            return lp, proc, pr
        last_err = pr.error
        time.sleep(0.2)
    try:
        proc.terminate()
        proc.wait(timeout=2.0)
    except Exception:
        try:
            proc.kill()
        except OSError:
            pass
    raise RuntimeError(
        f"Timed out waiting for SSH tunnel 127.0.0.1:{lp} -> {target}:127.0.0.1:{remote_port} "
        f"(last probe error: {last_err}; ssh log: {log_path})"
    )


# ---------------------------------------------------------------------------
# Subcommand Handlers
# ---------------------------------------------------------------------------
def cmd_keygen(args: argparse.Namespace) -> int:
    out_path = Path(args.out) if args.out else default_token_path()
    try:
        generate_token_file(out_path, force=args.force)
    except (ValueError, OSError) as exc:
        print(f"[!] {exc}", file=sys.stderr)
        return 1
    print(f"[+] Generated 256-bit HMAC-SHA256 RPC cluster PSK (chmod 0600): {out_path}")
    print("[i] Copy this file securely (e.g., via 'scp -p') to each worker machine and keep mode 0600.")
    print(f"[i] Start worker : ./modchip cluster worker --host <LAN_IP> --token-file {out_path}")
    print(f"[i] Or SSH mode  : ./modchip cluster worker  (binds 127.0.0.1 only, connect with --ssh-workers)")
    return 0


def cmd_worker(args: argparse.Namespace) -> int:
    try:
        _validate_numeric_bounds(args)
    except ValueError as exc:
        print(f"[!] {exc}", file=sys.stderr)
        return 1

    rpc_bin = detect_binary("ggml-rpc-server", args.rpc_bin)
    if not rpc_bin:
        print(
            "[!] Could not locate 'ggml-rpc-server'. Build with RPC support:\n"
            "      GGML_RPC=ON bash scripts/build_zen5_llama.sh workspace/llama.cpp",
            file=sys.stderr,
        )
        return 1

    try:
        token, tok_file = resolve_auth_token(args.token_file)
    except ValueError as exc:
        print(f"[!] {exc}", file=sys.stderr)
        return 1

    host = args.host.strip()
    if not is_loopback_host(host) and not token:
        print(
            f"[!] FAIL-CLOSED: Refusing to bind worker to non-loopback host '{host}' without authentication.\n"
            "    Generate a 256-bit PSK first:\n"
            "      ./modchip cluster keygen\n"
            "      ./modchip cluster worker --host <LAN_IP> --token-file workspace/run/cluster/rpc.token\n"
            "    Or bind 127.0.0.1 (default) and connect encrypted via '--ssh-workers user@host'.",
            file=sys.stderr,
        )
        return 1

    pid_file = cluster_run_dir() / "worker.pid"
    if not args.foreground:
        existing = _read_pid_record(pid_file)
        if _pid_matches_record(existing):
            print(
                f"[!] A local RPC worker is already running (PID {existing['pid']}). "
                "Run './modchip cluster stop' before starting another worker.",
                file=sys.stderr,
            )
            return 1

    threads = args.threads or optimal_worker_threads()
    avail_gib, total_gib = local_ram_gib()
    cmd = [rpc_bin, "-H", host, "-p", str(args.port), "-t", str(threads)]
    if not args.no_cache:
        cmd.append("-c")
    if args.device:
        cmd.extend(["-d", args.device])
    if tok_file:
        cmd.extend(["--auth-token-file", tok_file])

    env = os.environ.copy()
    if tok_file:
        env.pop("MODCHIP_RPC_TOKEN", None)
    elif token:
        env["MODCHIP_RPC_TOKEN"] = token
    if args.allreduce_wire:
        env["MODCHIP_RPC_ALLREDUCE_WIRE"] = args.allreduce_wire

    auth_desc = (
        "HMAC-SHA256 admission auth (plaintext post-handshake TCP; trusted switched LAN or SSH/WireGuard)"
        if token
        else "loopback-only (use SSH tunnel)"
    )
    print(f"[*] Starting llama-modchip RPC worker on {format_endpoint(host, args.port)}")
    print(f"    Threads : {threads} | RAM: {avail_gib:.1f}/{total_gib:.1f} GiB | Cache: {'ON' if not args.no_cache else 'OFF'}")
    print(f"    Auth    : {auth_desc}")
    if is_loopback_host(host):
        print(f"    Join    : ./modchip cluster start --model <model.gguf> --ssh-workers <user>@<this-host>:{args.port}")
    else:
        print(f"    Join    : ./modchip cluster start --model <model.gguf> --workers {format_endpoint(host, args.port)} --token-file <rpc.token>")

    if args.foreground:
        return subprocess.call(cmd, env=env)

    log_path = detect_workspace_dir() / "logs" / "cluster_worker.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "ab") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    _write_pid_record(pid_file, proc.pid, os.path.basename(rpc_bin))

    time.sleep(0.5)
    if proc.poll() is not None:
        pid_file.unlink(missing_ok=True)
        print(f"[!] Worker exited early (rc={proc.returncode}). Check {log_path}", file=sys.stderr)
        return 1
    print(f"[+] Worker running in background (PID {proc.pid}, log: {log_path})")
    return 0


def _collect_workers_for_plan(
    worker_args: Sequence[str],
    token: str,
    probe_live: bool = True,
) -> List[WorkerNodeSpec]:
    nodes: List[WorkerNodeSpec] = []
    for raw_list in worker_args:
        for item in raw_list.split(","):
            item = item.strip()
            if not item:
                continue
            host, port, explicit_ram = parse_worker_spec(item)
            ep = format_endpoint(host, port)
            if explicit_ram is not None:
                nodes.append(WorkerNodeSpec(endpoint=ep, ram_gib=explicit_ram, source="manual"))
            elif probe_live:
                pr = probe_rpc_worker(host, port, token=token, rtt_samples=3)
                if not pr.reachable:
                    raise RuntimeError(
                        f"Cannot probe worker '{ep}': {pr.error} "
                        "(or pass explicit RAM like host:port=32 for offline planning)"
                    )
                nodes.append(WorkerNodeSpec(endpoint=ep, ram_gib=pr.free_gib or pr.total_gib, source="live"))
            else:
                raise ValueError(f"Worker '{ep}' requires explicit '=RAM_GiB' when --offline is set")
    return nodes


def cmd_plan(args: argparse.Namespace) -> int:
    try:
        _validate_numeric_bounds(args)
        token, _ = resolve_auth_token(args.token_file)
        model = mc.inspect_gguf(args.model)
        coord_avail, coord_total = local_ram_gib()
        coord_ram = args.coord_ram_gib if args.coord_ram_gib is not None else coord_total
        workers = _collect_workers_for_plan(args.workers, token=token, probe_live=not args.offline)
        plan = compute_cluster_plan(
            model=model,
            coord_ram_gib=coord_ram,
            workers=workers,
            split_mode=args.split_mode,
            ctx_size=args.ctx_size,
            headroom_gib=args.headroom_gib,
            lan_mbps=args.lan_mbps,
            lan_rtt_ms=args.lan_rtt_ms,
            pin_head_local=not args.no_pin_head,
        )
    except Exception as exc:
        print(f"[!] {exc}", file=sys.stderr)
        return 1

    server_bin = detect_binary("llama-server", args.server_bin) or "llama-server"
    cmd = build_cluster_server_args(
        plan,
        server_bin=server_bin,
        port=args.port,
        ctx_size=args.ctx_size,
        threads=args.threads,
        routecrack=not args.no_routecrack,
        sf1bit=args.sf1bit,
    )
    if args.json:
        print(json.dumps({
            "plan": {
                "model_filename": plan.model_filename,
                "arch": plan.arch,
                "total_layers": plan.total_layers,
                "nextn_layers": plan.nextn_layers,
                "has_mtp": plan.has_mtp,
                "model_size_gib": plan.model_size_gib,
                "kv_est_gib": plan.kv_est_gib,
                "split_mode": plan.split_mode,
                "coord_ram_gib": plan.coord_ram_gib,
                "coord_layers": plan.coord_layers,
                "offload_ngl": plan.offload_ngl,
                "worker_layers": plan.worker_layers,
                "tensor_split": plan.tensor_split,
                "pinned_overrides": plan.pinned_overrides,
                "rpc_endpoints": plan.rpc_endpoints,
                "feasible": plan.feasible,
                "shortfall_gib": plan.shortfall_gib,
                "warnings": plan.warnings,
                "net_math": plan.net_math,
            },
            "command": cmd,
        }, indent=2))
        return 0 if plan.feasible else 2

    print_plan_report(plan, cmd=cmd)
    return 0 if plan.feasible else 2


def cmd_doctor(args: argparse.Namespace) -> int:
    print("=== llama-modchip Multi-Node Cluster Doctor ===")
    server_bin = detect_binary("llama-server", args.server_bin)
    rpc_bin = detect_binary("ggml-rpc-server", args.rpc_bin)
    avail_gib, total_gib = local_ram_gib()
    print(f"[*] Coordinator RAM : {avail_gib:.1f} GiB available / {total_gib:.1f} GiB total")
    print(f"[*] llama-server    : {server_bin or 'NOT FOUND'}")
    if server_bin:
        has_rpc = binary_supports_rpc(server_bin)
        print(f"    --rpc support   : {'YES' if has_rpc else 'NO (rebuild with GGML_RPC=ON bash scripts/build_zen5_llama.sh)'}")
    print(f"[*] ggml-rpc-server : {rpc_bin or 'NOT FOUND (rebuild with GGML_RPC=ON)'}")

    try:
        token, tok_file = resolve_auth_token(args.token_file)
    except ValueError as exc:
        print(f"[FAIL] Auth token   : {exc}", file=sys.stderr)
        return 1
    print(f"[*] Auth token      : {'CONFIGURED (' + (tok_file or 'MODCHIP_RPC_TOKEN env') + ')' if token else 'none (loopback / SSH tunnel only)'}")

    ok = True
    if args.workers:
        seen = 0
        for raw_list in args.workers:
            for item in raw_list.split(","):
                item = item.strip()
                if not item:
                    continue
                seen += 1
                if seen > MAX_CLUSTER_WORKERS:
                    print(f"[FAIL] Too many workers (> {MAX_CLUSTER_WORKERS})", file=sys.stderr)
                    return 1
                try:
                    host, port, _ = parse_worker_spec(item)
                except ValueError as exc:
                    ok = False
                    print(f"[FAIL] Invalid worker spec '{item}': {exc}")
                    continue
                pr = probe_rpc_worker(host, port, token=token, rtt_samples=15)
                if pr.reachable:
                    print(
                        f"[PASS] Worker {pr.endpoint}: proto v{pr.proto_version} | "
                        f"devices={pr.device_count} | RAM={pr.free_gib:.1f}/{pr.total_gib:.1f} GiB | "
                        f"RTT median={pr.rtt_ms_median:.2f} ms, p95={pr.rtt_ms_p95:.2f} ms | "
                        f"auth={'HMAC-SHA256' if pr.authenticated else 'loopback'}"
                    )
                else:
                    ok = False
                    print(f"[FAIL] Worker {pr.endpoint}: {pr.error}")
    return 0 if ok else 1


def cmd_start(args: argparse.Namespace) -> int:
    try:
        _validate_numeric_bounds(args)
    except ValueError as exc:
        print(f"[!] {exc}", file=sys.stderr)
        return 1

    server_bin = detect_binary("llama-server", args.server_bin)
    if not server_bin:
        print("[!] Could not locate 'llama-server'. Run './modchip setup --source' first.", file=sys.stderr)
        return 1
    if not binary_supports_rpc(server_bin):
        print(
            f"[!] '{server_bin}' was compiled without GGML_RPC=ON.\n"
            "    Rebuild with: GGML_RPC=ON bash scripts/build_zen5_llama.sh workspace/llama.cpp",
            file=sys.stderr,
        )
        return 1

    try:
        token, tok_file = resolve_auth_token(args.token_file)
        model = mc.inspect_gguf(args.model)
    except Exception as exc:
        print(f"[!] {exc}", file=sys.stderr)
        return 1

    if not args.workers and not args.ssh_workers:
        print("[!] Provide --workers host:port,... or --ssh-workers user@host[:port],...", file=sys.stderr)
        return 1

    # Fail-closed coordinator HTTP exposure check (P1-8)
    coord_host = args.host.strip()
    if coord_host.startswith("[") and coord_host.endswith("]") and ":" in coord_host:
        coord_host = coord_host[1:-1]
    if not is_loopback_host(coord_host) and not os.environ.get("LLAMA_API_KEY", "").strip() and not args.allow_unauth_http:
        print(
            f"[!] FAIL-CLOSED: Refusing to bind coordinator llama-server HTTP API to non-loopback host '{coord_host}' without LLAMA_API_KEY.\n"
            "    Either keep --host 127.0.0.1 (default), set LLAMA_API_KEY=<secret>, or pass --allow-unauth-http on an isolated LAN.",
            file=sys.stderr,
        )
        return 1

    # Fail-fast: --ssh-workers cannot support -sm tensor peer-to-peer comm (P1-4)
    ssh_specs: List[Tuple[str, int, Optional[float]]] = []
    for raw_list in (args.ssh_workers or []):
        for item in raw_list.split(","):
            if item.strip():
                try:
                    ssh_specs.append(parse_ssh_worker_spec(item))
                except ValueError as exc:
                    print(f"[!] {exc}", file=sys.stderr)
                    return 1
    if ssh_specs and args.split_mode == "tensor":
        print(
            "[!] FAIL-FAST: --ssh-workers is incompatible with --split-mode tensor.\n"
            "    Tensor parallelism opens direct worker-to-worker peer AllReduce sockets (port + 1000),\n"
            "    which cannot traverse coordinator-only SSH '-L' tunnels.\n"
            "    Use --split-mode layer with --ssh-workers, or direct LAN --workers + --token-file (or WireGuard) for -sm tensor.",
            file=sys.stderr,
        )
        return 1

    # Fail-closed check BEFORE opening any connections
    direct_specs: List[Tuple[str, int, Optional[float]]] = []
    for raw_list in (args.workers or []):
        for item in raw_list.split(","):
            if item.strip():
                try:
                    h, p, r = parse_worker_spec(item)
                except ValueError as exc:
                    print(f"[!] {exc}", file=sys.stderr)
                    return 1
                if not is_loopback_host(h) and not token:
                    print(
                        f"[!] FAIL-CLOSED: Refusing direct non-loopback worker '{format_endpoint(h, p)}' without auth token.\n"
                        "    Pass --token-file <0600_file> / set MODCHIP_RPC_TOKEN, or use --ssh-workers.",
                        file=sys.stderr,
                    )
                    return 1
                direct_specs.append((h, p, r))

    total_workers = len(ssh_specs) + len(direct_specs)
    if total_workers == 0:
        print("[!] No valid workers specified.", file=sys.stderr)
        return 1
    if total_workers > MAX_CLUSTER_WORKERS:
        print(
            f"[!] Too many RPC workers ({total_workers} > {MAX_CLUSTER_WORKERS}, matching llama_max_devices()).",
            file=sys.stderr,
        )
        return 1

    run_dir = cluster_run_dir()
    if not args.dry_run:
        existing_coord = _read_pid_record(run_dir / "coordinator.pid")
        if _pid_matches_record(existing_coord):
            print(
                f"[!] Cluster coordinator is already running (PID {existing_coord['pid']}). "
                "Run './modchip cluster stop' first.",
                file=sys.stderr,
            )
            return 1

    tunnels: List[Dict[str, Any]] = []
    tunnel_procs: List[subprocess.Popen] = []
    workers: List[WorkerNodeSpec] = []
    srv_proc: Optional[subprocess.Popen] = None
    gw_proc: Optional[subprocess.Popen] = None

    def _terminate_child(p_obj: subprocess.Popen, label: str, exe_hint: str) -> None:
        if p_obj.poll() is not None:
            return
        _stop_pid(p_obj.pid, label, _read_proc_start_ticks(p_obj.pid), exe_hint)
        try:
            p_obj.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            try:
                p_obj.kill()
                p_obj.wait(timeout=1.0)
            except OSError:
                pass

    def _cleanup_started() -> None:
        if gw_proc is not None:
            _terminate_child(gw_proc, "gateway", "sse_gateway.py")
            (run_dir / "gateway.pid").unlink(missing_ok=True)
        if srv_proc is not None:
            _terminate_child(srv_proc, "coordinator", os.path.basename(server_bin))
            (run_dir / "coordinator.pid").unlink(missing_ok=True)
        for p_obj in tunnel_procs:
            _terminate_child(p_obj, "SSH tunnel", "ssh")
        (run_dir / "tunnels.json").unlink(missing_ok=True)

    try:
        log_dir = detect_workspace_dir() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)

        # 1. Start managed SSH tunnels
        for idx, (target, rport, explicit_ram) in enumerate(ssh_specs):
            print(f"[*] Opening encrypted SSH tunnel to {target} (remote 127.0.0.1:{rport})...")
            ssh_log = log_dir / f"cluster_ssh_{idx}.log"
            lp, proc, pr = start_ssh_tunnel(target, rport, token=token, log_path=ssh_log)
            tunnel_procs.append(proc)
            tunnels.append({
                "pid": proc.pid,
                "exe_hint": "ssh",
                "start_ticks": _read_proc_start_ticks(proc.pid),
                "target": target,
                "remote_port": rport,
                "local_port": lp,
            })
            ram_g = explicit_ram if explicit_ram is not None else (pr.free_gib or pr.total_gib)
            workers.append(WorkerNodeSpec(endpoint=f"127.0.0.1:{lp}", ram_gib=ram_g, source="live"))
            print(f"[+] Tunnel ready: 127.0.0.1:{lp} -> {target}:{rport} ({ram_g:.1f} GiB, RTT {pr.rtt_ms_median:.2f} ms)")

        # 2. Probe direct workers
        for h, p, explicit_ram in direct_specs:
            pr = probe_rpc_worker(h, p, token=token, rtt_samples=5)
            if not pr.reachable:
                raise RuntimeError(f"Preflight probe to worker {format_endpoint(h, p)} failed: {pr.error}")
            ram_g = explicit_ram if explicit_ram is not None else (pr.free_gib or pr.total_gib)
            workers.append(WorkerNodeSpec(endpoint=format_endpoint(h, p), ram_gib=ram_g, source="live"))
            print(f"[+] Worker ready: {pr.endpoint} ({ram_g:.1f} GiB, RTT {pr.rtt_ms_median:.2f} ms)")

        # 3. Compute optimal heterogeneous split plan
        _, coord_total = local_ram_gib()
        coord_ram = args.coord_ram_gib if args.coord_ram_gib is not None else coord_total
        plan = compute_cluster_plan(
            model=model,
            coord_ram_gib=coord_ram,
            workers=workers,
            split_mode=args.split_mode,
            ctx_size=args.ctx_size,
            headroom_gib=args.headroom_gib,
            pin_head_local=not args.no_pin_head,
        )
        cmd = build_cluster_server_args(
            plan,
            server_bin=server_bin,
            host=coord_host,
            port=args.port,
            ctx_size=args.ctx_size,
            threads=args.threads,
            routecrack=not args.no_routecrack,
            sf1bit=args.sf1bit,
        )
        print_plan_report(plan, cmd=cmd if args.dry_run else None)
        if not plan.feasible and not args.allow_oversubscribe:
            raise RuntimeError(
                f"Cluster usable RAM is short by {plan.shortfall_gib:.2f} GiB "
                "(add a worker, reduce --ctx-size, or pass --allow-oversubscribe)."
            )
        if args.dry_run:
            _cleanup_started()
            return 0

        # 4. Launch llama-server coordinator
        env = os.environ.copy()
        if tok_file:
            env.pop("MODCHIP_RPC_TOKEN", None)
            env["MODCHIP_RPC_TOKEN_FILE"] = tok_file
        elif token:
            env["MODCHIP_RPC_TOKEN"] = token
        if model.arch != "nemotron_h_moe":
            env.setdefault("RC_TABLES_DIR", "/nonexistent")

        srv_log = log_dir / "cluster_coordinator.log"
        with open(srv_log, "ab") as lf:
            srv_proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)

        _write_pid_record(run_dir / "coordinator.pid", srv_proc.pid, os.path.basename(server_bin))
        (run_dir / "tunnels.json").write_text(json.dumps(tunnels, indent=2), encoding="utf-8")

        # Wait for /health (IPv6-safe URL formatting)
        if coord_host == "0.0.0.0":
            probe_host = "127.0.0.1"
        elif coord_host in ("::", "[::]"):
            probe_host = "::1"
        else:
            probe_host = coord_host
        coord_base_url = f"http://{format_endpoint(probe_host, args.port)}"
        print(f"[*] Waiting for cluster llama-server on {coord_base_url}/health (log: {srv_log})...")
        ready = False
        for _ in range(args.startup_timeout):
            if srv_proc.poll() is not None:
                raise RuntimeError(f"Coordinator llama-server exited early (rc={srv_proc.returncode}); check {srv_log}")
            try:
                with urllib.request.urlopen(f"{coord_base_url}/health", timeout=1.0) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(1.0)
        if not ready:
            raise RuntimeError(f"Timed out waiting for coordinator /health after {args.startup_timeout}s")

        # 5. Optional SSE Gateway (127.0.0.1 only unless GATEWAY_API_KEY is set; strip RPC tokens!)
        gw_pid: Optional[int] = None
        if not args.no_gateway:
            gw_script = Path(_REPO_ROOT) / "gateway" / "sse_gateway.py"
            if gw_script.is_file():
                gw_env = _build_cluster_gateway_env(coord_base_url, int(args.gateway_port))
                gw_log = log_dir / "cluster_gateway.log"
                with open(gw_log, "ab") as glf:
                    gw_proc = subprocess.Popen(
                        [sys.executable, str(gw_script)],
                        env=gw_env, stdout=glf, stderr=subprocess.STDOUT, start_new_session=True,
                    )
                gw_pid = gw_proc.pid
                _write_pid_record(run_dir / "gateway.pid", gw_pid, "sse_gateway.py")

        state = {
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model": plan.model_filename,
            "split_mode": plan.split_mode,
            "coordinator_pid": srv_proc.pid,
            "coordinator_url": coord_base_url,
            "gateway_pid": gw_pid,
            "gateway_url": f"http://127.0.0.1:{args.gateway_port}" if gw_pid else None,
            "workers": [w.endpoint for w in workers],
            "tunnels": tunnels,
        }
        (run_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(f"[+] Cluster READY! Coordinator: {coord_base_url}" +
              (f" | Gateway: http://127.0.0.1:{args.gateway_port}" if gw_pid else ""))
        return 0
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt):
            print("\n[!] Interrupted during cluster startup; cleaning up spawned processes...", file=sys.stderr)
        else:
            print(f"[!] Cluster start failed: {exc}", file=sys.stderr)
        _cleanup_started()
        return 130 if isinstance(exc, KeyboardInterrupt) else 1


def cmd_status(_args: argparse.Namespace) -> int:
    run_dir = cluster_run_dir()
    print("=== llama-modchip Multi-Node Cluster Status ===")
    for label, fname in (("Coordinator", "coordinator.pid"), ("Gateway", "gateway.pid"), ("Local Worker", "worker.pid")):
        pf = run_dir / fname
        if pf.is_file():
            rec = _read_pid_record(pf)
            if rec:
                pid = int(rec["pid"])
                print(f"  {label:<14}: {'RUNNING' if _pid_matches_record(rec) else 'STOPPED'} (PID {pid})")
            else:
                print(f"  {label:<14}: UNKNOWN")
        else:
            print(f"  {label:<14}: not started")
    tf = run_dir / "tunnels.json"
    if tf.is_file():
        try:
            tunnels = json.loads(tf.read_text(encoding="utf-8"))
            for t in tunnels:
                alive = _pid_matches_record(t)
                print(
                    f"  SSH Tunnel    : {'UP' if alive else 'DOWN'} "
                    f"(127.0.0.1:{t['local_port']} -> {t['target']}:{t['remote_port']}, PID {t['pid']})"
                )
        except Exception:
            pass
    sf = run_dir / "state.json"
    if sf.is_file():
        try:
            st = json.loads(sf.read_text(encoding="utf-8"))
            print(f"  Model         : {st.get('model')} (mode={st.get('split_mode')})")
            print(f"  Workers       : {', '.join(st.get('workers', []))}")
        except Exception:
            pass
    return 0


def cmd_stop(_args: argparse.Namespace) -> int:
    run_dir = cluster_run_dir()
    for label, fname in (("gateway", "gateway.pid"), ("coordinator", "coordinator.pid"), ("local worker", "worker.pid")):
        pf = run_dir / fname
        if pf.is_file():
            rec = _read_pid_record(pf)
            if rec:
                _stop_pid(
                    int(rec["pid"]),
                    label,
                    start_ticks=rec.get("start_ticks"),
                    exe_hint=str(rec.get("exe_hint") or ""),
                )
            pf.unlink(missing_ok=True)
    tf = run_dir / "tunnels.json"
    if tf.is_file():
        try:
            for t in json.loads(tf.read_text(encoding="utf-8")):
                _stop_pid(
                    int(t.get("pid", 0)),
                    f"SSH tunnel {t.get('target')}",
                    start_ticks=t.get("start_ticks"),
                    exe_hint=str(t.get("exe_hint") or "ssh"),
                )
        except Exception:
            pass
        tf.unlink(missing_ok=True)
    (run_dir / "state.json").unlink(missing_ok=True)
    print("[+] Cluster shutdown complete.")
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="modchip cluster",
        description="Secure Multi-Node CPU/Hybrid Cluster Orchestrator for llama-modchip",
    )
    sub = p.add_subparsers(dest="subcmd", required=True)

    p_kg = sub.add_parser("keygen", help="Generate a 256-bit HMAC-SHA256 PSK (chmod 0600)")
    p_kg.add_argument("--out", type=str, default=None, help="Output path (default: workspace/run/cluster/rpc.token)")
    p_kg.add_argument("--force", action="store_true", help="Overwrite an existing token file")
    p_kg.set_defaults(func=cmd_keygen)

    p_wk = sub.add_parser("worker", help="Start a hardened ggml-rpc-server worker on this machine")
    p_wk.add_argument("--host", "-H", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1; non-loopback requires auth token)")
    p_wk.add_argument("--port", "-p", type=int, default=50052, help="Bind port (default: 50052)")
    p_wk.add_argument("--threads", "-t", type=int, default=None, help="CPU worker threads (default: physical cores - 1)")
    p_wk.add_argument("--token-file", type=str, default=None, help="Path to 0600 PSK file (or set MODCHIP_RPC_TOKEN / MODCHIP_RPC_TOKEN_FILE)")
    p_wk.add_argument("--device", "-d", type=str, default=None, help="Optional ggml device filter (e.g. CPU, Metal, CUDA0)")
    p_wk.add_argument("--no-cache", action="store_true", help="Disable worker local disk tensor cache (-c)")
    p_wk.add_argument("--allreduce-wire", choices=["auto", "f32", "bf16", "q8"], default=None, help="Wire format for 2-node -sm tensor AllReduce")
    p_wk.add_argument("--rpc-bin", type=str, default=None, help="Explicit path to ggml-rpc-server binary")
    p_wk.add_argument("--foreground", "-f", action="store_true", help="Run worker in foreground instead of backgrounding")
    p_wk.set_defaults(func=cmd_worker)

    p_pl = sub.add_parser("plan", help="Compute heterogeneous RAM-aware layer split & 1 Gbps LAN latency math")
    p_pl.add_argument("--model", "-m", required=True, help="Path to GGUF model (shard 1 for multi-shard)")
    p_pl.add_argument("--workers", "-w", action="append", required=True, help="Comma-separated worker specs: host[:port][=RAM_GiB]")
    p_pl.add_argument("--coord-ram-gib", type=float, default=None, help="Override detected coordinator RAM (GiB)")
    p_pl.add_argument("--split-mode", "-sm", choices=["layer", "tensor"], default="layer", help="Parallelism mode (default: layer)")
    p_pl.add_argument("--ctx-size", "-c", type=int, default=8192, help="Context size for KV RAM estimate (default: 8192)")
    p_pl.add_argument("--headroom-gib", type=float, default=4.0, help="OS headroom reserved per node in GiB (default: 4.0)")
    p_pl.add_argument("--lan-mbps", type=float, default=940.0, help="Effective LAN throughput in Mbps for math (default: 940)")
    p_pl.add_argument("--lan-rtt-ms", type=float, default=0.35, help="LAN RTT in ms for math (default: 0.35)")
    p_pl.add_argument("--no-pin-head", action="store_true", help="Do not pin output.weight/MTP to coordinator CPU")
    p_pl.add_argument("--no-routecrack", action="store_true", help="Omit --spec-type routecrack2")
    p_pl.add_argument("--sf1bit", type=str, default=None, help="Optional --sf1bit-lmhead setting (off|mtp|both)")
    p_pl.add_argument("--token-file", type=str, default=None, help="0600 PSK file for live worker probing")
    p_pl.add_argument("--offline", action="store_true", help="Offline planning using explicit host:port=RAM_GiB specs")
    p_pl.add_argument("--server-bin", type=str, default=None, help="Path to llama-server binary")
    p_pl.add_argument("--port", type=int, default=8789, help="Coordinator llama-server port (default: 8789)")
    p_pl.add_argument("--threads", "-t", type=int, default=None, help="Coordinator CPU threads")
    p_pl.add_argument("--json", action="store_true", help="Output plan as JSON")
    p_pl.set_defaults(func=cmd_plan)

    p_st = sub.add_parser("start", help="Launch multi-node cluster coordinator (+ optional SSH tunnels & gateway)")
    p_st.add_argument("--model", "-m", required=True, help="Path to GGUF model")
    p_st.add_argument("--workers", "-w", action="append", default=[], help="Direct RPC workers (host:port[=RAM_GiB]); non-loopback requires auth")
    p_st.add_argument("--ssh-workers", action="append", default=[], help="Encrypted SSH-tunneled workers ([user@]host[:remote_port][=RAM_GiB])")
    p_st.add_argument("--token-file", type=str, default=None, help="0600 PSK file for HMAC-SHA256 auth")
    p_st.add_argument("--split-mode", "-sm", choices=["layer", "tensor"], default="layer", help="Parallelism mode (default: layer)")
    p_st.add_argument("--ctx-size", "-c", type=int, default=8192, help="Context size (default: 8192)")
    p_st.add_argument("--coord-ram-gib", type=float, default=None, help="Override coordinator RAM (GiB)")
    p_st.add_argument("--headroom-gib", type=float, default=4.0, help="OS headroom reserved per node (GiB)")
    p_st.add_argument("--host", type=str, default="127.0.0.1", help="Coordinator llama-server bind host (default: 127.0.0.1)")
    p_st.add_argument("--port", type=int, default=8789, help="Coordinator llama-server port (default: 8789)")
    p_st.add_argument("--gateway-port", type=int, default=8787, help="SSE Gateway port (default: 8787)")
    p_st.add_argument("--no-gateway", action="store_true", help="Do not launch SSE gateway")
    p_st.add_argument("--no-pin-head", action="store_true", help="Do not pin output.weight/MTP to coordinator CPU")
    p_st.add_argument("--no-routecrack", action="store_true", help="Disable --spec-type routecrack2")
    p_st.add_argument("--sf1bit", type=str, default=None, help="Optional --sf1bit-lmhead setting (off|mtp|both)")
    p_st.add_argument("--threads", "-t", type=int, default=None, help="Coordinator CPU threads")
    p_st.add_argument("--server-bin", type=str, default=None, help="Explicit path to llama-server binary")
    p_st.add_argument("--startup-timeout", type=int, default=300, help="Seconds to wait for model load & /health (default: 300)")
    p_st.add_argument("--allow-oversubscribe", action="store_true", help="Proceed even if RAM plan warns of shortfall")
    p_st.add_argument("--allow-unauth-http", action="store_true", help="Allow non-loopback coordinator --host without LLAMA_API_KEY (trusted LAN only)")
    p_st.add_argument("--dry-run", action="store_true", help="Probe workers and print launch command without starting")
    p_st.set_defaults(func=cmd_start)

    p_doc = sub.add_parser("doctor", help="Check RPC binary readiness, auth tokens, worker RAM & RTT")
    p_doc.add_argument("--workers", "-w", action="append", default=[], help="Workers to probe (host:port,...)")
    p_doc.add_argument("--token-file", type=str, default=None, help="0600 PSK file")
    p_doc.add_argument("--server-bin", type=str, default=None, help="Explicit path to llama-server")
    p_doc.add_argument("--rpc-bin", type=str, default=None, help="Explicit path to ggml-rpc-server")
    p_doc.set_defaults(func=cmd_doctor)

    p_stat = sub.add_parser("status", help="Show active multi-node cluster processes & SSH tunnels")
    p_stat.set_defaults(func=cmd_status)

    p_stop = sub.add_parser("stop", help="Stop cluster coordinator, gateway, local worker, and SSH tunnels")
    p_stop.set_defaults(func=cmd_stop)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
