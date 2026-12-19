"""Regression & security tests for scripts/modchip_cluster.py.

Run with: python3 -m unittest scripts.test_modchip_cluster -v
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import llama_modchip as mc
import modchip_cluster as cl


def _make_model(
    filename: str = "Qwen3.8-Flash-Next-MaxQ-64GB-00001-of-00002.gguf",
    arch: str = "qwen4exp",
    size_gib: float = 53.99,
    blocks: int = 49,
    embd: int = 4096,
    has_mtp: bool = True,
    kv_q8q4: int = 24576,
    nextn_layers: int = 0,
) -> mc.GGUFModelInfo:
    if nextn_layers == 0 and has_mtp:
        nextn_layers = 1
    return mc.GGUFModelInfo(
        path=f"/models/{filename}",
        filename=filename,
        file_size_gib=size_gib,
        arch=arch,
        name=filename,
        block_count=blocks,
        context_length=262144,
        embedding_length=embd,
        head_count=32,
        attn_layers=12,
        ssm_layers=36,
        total_kv_heads=24,
        key_length=128,
        value_length=128,
        kv_bytes_per_tok_fp16=kv_q8q4 * 2,
        kv_bytes_per_tok_q8q4=kv_q8q4,
        expert_count=128,
        expert_used_count=8,
        expert_shared_count=1,
        expert_ffn_length=1024,
        expert_shared_ffn_length=1024,
        expert_weights_norm=True,
        expert_weights_scale=1.0,
        effective_expert_units=9,
        has_mtp=has_mtp,
        ple_dim=0,
        nextn_layers=nextn_layers,
    )


class ClusterSecurityTest(unittest.TestCase):
    def test_loopback_classifier_is_fail_closed(self):
        for good in (
            "127.0.0.1", " 127.0.0.1 ", "127.0.0.2", "::1", "[::1]",
            "::ffff:127.0.0.1", "localhost", "LOCALHOST", "localhost.",
        ):
            self.assertTrue(cl.is_loopback_host(good), f"Expected loopback for {good!r}")
        for bad in (
            "0.0.0.0", "", "  ", "*", "127.1", "0127.0.0.1",
            "198.51.100.10", "203.0.113.5", "worker1.lan", "[::]", "::ffff:198.51.100.10",
        ):
            self.assertFalse(cl.is_loopback_host(bad), f"Expected non-loopback for {bad!r}")

    def test_keygen_permissions_atomic_rotation_and_symlink_guard(self):
        with tempfile.TemporaryDirectory() as td:
            tok_path = Path(td) / "rpc.token"
            tok = cl.generate_token_file(tok_path, force=False)
            self.assertEqual(len(tok), 64)
            st = os.lstat(tok_path)
            if os.name != "nt":
                self.assertEqual(st.st_mode & 0o077, 0)
            self.assertEqual(cl.load_token_file(str(tok_path)), tok)

            # Refuses accidental overwrite without --force
            with self.assertRaises(ValueError):
                cl.generate_token_file(tok_path, force=False)

            # Allows atomic rotation with --force and leaves no stray temp files
            tok2 = cl.generate_token_file(tok_path, force=True)
            self.assertEqual(len(tok2), 64)
            self.assertNotEqual(tok, tok2)
            self.assertEqual(cl.load_token_file(str(tok_path)), tok2)
            self.assertEqual([p.name for p in Path(td).iterdir()], ["rpc.token"])

            # Refuses --force rotation on a symlink target
            victim = Path(td) / "victim.txt"
            victim.write_text("keep-me\n", encoding="utf-8")
            link_path = Path(td) / "sym.token"
            os.symlink(victim, link_path)
            with self.assertRaises(ValueError):
                cl.generate_token_file(link_path, force=True)
            self.assertEqual(victim.read_text(encoding="utf-8"), "keep-me\n")

    def test_load_token_file_rejects_insecure_perms_symlinks_fifos_and_oversize(self):
        with tempfile.TemporaryDirectory() as td:
            p_world = Path(td) / "world.tok"
            p_world.write_text("a" * 64 + "\n", encoding="utf-8")
            os.chmod(p_world, 0o644)
            if os.name != "nt":
                with self.assertRaises(ValueError):
                    cl.load_token_file(str(p_world))

            p_good = Path(td) / "good.tok"
            p_good.write_text("b" * 64 + "\n", encoding="utf-8")
            os.chmod(p_good, 0o600)
            self.assertEqual(cl.load_token_file(str(p_good)), "b" * 64)

            p_link = Path(td) / "link.tok"
            os.symlink(p_good, p_link)
            with self.assertRaises(ValueError):
                cl.load_token_file(str(p_link))

            p_short = Path(td) / "short.tok"
            p_short.write_text("short123\n", encoding="utf-8")
            os.chmod(p_short, 0o600)
            with self.assertRaises(ValueError):
                cl.load_token_file(str(p_short))

            p_big = Path(td) / "big.tok"
            p_big.write_text("c" * 5000 + "\n", encoding="utf-8")
            os.chmod(p_big, 0o600)
            with self.assertRaises(ValueError):
                cl.load_token_file(str(p_big))

            # P1-6: FIFO must be rejected immediately via O_NONBLOCK + fstat without hanging
            if hasattr(os, "mkfifo"):
                p_fifo = Path(td) / "pipe.tok"
                os.mkfifo(p_fifo, 0o600)
                with self.assertRaises(ValueError):
                    cl.load_token_file(str(p_fifo))

    def test_worker_and_ssh_spec_injection_guards(self):
        self.assertEqual(cl.parse_worker_spec("198.51.100.10:50052=32"), ("198.51.100.10", 50052, 32.0))
        self.assertEqual(cl.parse_worker_spec("[::1]:50053"), ("::1", 50053, None))
        self.assertEqual(cl.parse_ssh_worker_spec("alice@worker1.lan:50052=64"), ("alice@worker1.lan", 50052, 64.0))
        self.assertEqual(cl.parse_ssh_worker_spec("alice@[::1]:50052"), ("alice@::1", 50052, None))

        for bad_worker in (
            "-oProxyCommand=evil", "host;rm -rf /", "host:99999", "host:0", "host=-5",
            "host[0]:50052", "bad:host:50052", "[notipv6]:50052", "",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject worker {bad_worker!r}"):
                cl.parse_worker_spec(bad_worker)

        # P1-9: Reject option injection in user OR host (including alice@-foo!)
        for bad_ssh in (
            "-oProxyCommand=id", "alice@-foo", "alice@-oProxyCommand=id", "-alice@worker1.lan",
            "a@b@worker1.lan", "alice@host;id", "alice@host $(whoami)", "alice@host:notaport", "",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject ssh target {bad_ssh!r}"):
                cl.parse_ssh_worker_spec(bad_ssh)

    def test_probe_fails_closed_for_non_loopback_without_token(self):
        res = cl.probe_rpc_worker("198.51.100.10", 50052, token="")
        self.assertFalse(res.reachable)
        self.assertIn("Refusing unauthenticated", res.error)

    def test_pure_python_hmac_handshake_domain_separation_and_probe_protocol(self):
        token = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(2)

        def mock_worker():
            for _ in range(2):
                cli, _ = srv.accept()
                try:
                    s_nonce = b"\x42" * 32
                    cli.sendall(b"MRPA\x01" + s_nonce)
                    c_resp = cl._recv_exact(cli, 64)
                    c_nonce, c_tag = c_resp[:32], c_resp[32:]
                    # P1-2: Domain-separated 'rpc' channel labels
                    exp = hmac.new(token.encode(), b"modchip-rpc-v1:rpc:c2s:" + s_nonce + c_nonce, hashlib.sha256).digest()
                    if not hmac.compare_digest(c_tag, exp):
                        cli.close()
                        continue
                    s_tag = hmac.new(token.encode(), b"modchip-rpc-v1:rpc:s2c:" + c_nonce + s_nonce, hashlib.sha256).digest()
                    cli.sendall(s_tag)
                    while True:
                        hdr = cli.recv(9)
                        if len(hdr) < 9:
                            break
                        cmd, req_len = struct.unpack("<BQ", hdr)
                        if req_len:
                            cl._recv_exact(cli, req_len)
                        if cmd == cl.RPC_CMD_HELLO:
                            rsp = struct.pack("<BBBB", 11, 0, 0, 1) + (b"\x00" * 24)
                        elif cmd == cl.RPC_CMD_DEVICE_COUNT:
                            rsp = struct.pack("<I", 1)
                        elif cmd == cl.RPC_CMD_GET_DEVICE_MEMORY:
                            rsp = struct.pack("<QQ", 28 * (1024 ** 3), 32 * (1024 ** 3))
                        else:
                            break
                        cli.sendall(struct.pack("<Q", len(rsp)) + rsp)
                except Exception:
                    pass
                finally:
                    cli.close()

        t = threading.Thread(target=mock_worker, daemon=True)
        t.start()
        try:
            ok_res = cl.probe_rpc_worker("127.0.0.1", port, token=token, rtt_samples=1)
            self.assertTrue(ok_res.reachable, ok_res.error)
            self.assertTrue(ok_res.authenticated)
            self.assertEqual(ok_res.proto_version, "11.0.0")
            self.assertEqual(ok_res.device_count, 1)
            self.assertAlmostEqual(ok_res.free_gib, 28.0, places=2)
            self.assertAlmostEqual(ok_res.total_gib, 32.0, places=2)

            bad_res = cl.probe_rpc_worker("127.0.0.1", port, token="f" * 64, rtt_samples=1)
            self.assertFalse(bad_res.reachable)
        finally:
            srv.close()
            t.join(timeout=2)

    def test_sanitized_env_strips_rpc_tokens(self):
        # P1-8: Gateway and SSH tunnels must NEVER inherit MODCHIP_RPC_TOKEN*
        with mock.patch.dict(os.environ, {"MODCHIP_RPC_TOKEN": "secret" * 12, "MODCHIP_RPC_TOKEN_FILE": "/tmp/x"}):
            env = cl._sanitized_env_without_rpc_tokens()
            self.assertNotIn("MODCHIP_RPC_TOKEN", env)
            self.assertNotIn("MODCHIP_RPC_TOKEN_FILE", env)

    def test_cluster_gateway_env_overrides_stale_llama_backend_url(self):
        with mock.patch.dict(os.environ, {
            "LLAMA_BACKEND_URL": "http://127.0.0.1:9999",
            "UPSTREAM_BASE": "http://127.0.0.1:9998",
            "MODCHIP_RPC_TOKEN": "secret" * 12,
            "MODCHIP_RPC_TOKEN_FILE": "/tmp/x",
        }):
            gw_env = cl._build_cluster_gateway_env("http://127.0.0.1:8789", 8787)
            self.assertEqual(gw_env["LLAMA_BACKEND_URL"], "http://127.0.0.1:8789")
            self.assertEqual(gw_env["UPSTREAM_BASE"], "http://127.0.0.1:8789")
            self.assertEqual(gw_env["GATEWAY_HOST"], "127.0.0.1")
            self.assertEqual(gw_env["GATEWAY_PORT"], "8787")
            self.assertNotIn("MODCHIP_RPC_TOKEN", gw_env)
            self.assertNotIn("MODCHIP_RPC_TOKEN_FILE", gw_env)

    def test_pid_reuse_guard_refuses_mismatched_process(self):
        # P1-7: Spawn a benign sleep process and ensure mismatched start_ticks / exe_hint is NOT killed
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            real_ticks = cl._read_proc_start_ticks(proc.pid)
            self.assertTrue(cl._pid_matches_record({"pid": proc.pid, "start_ticks": real_ticks, "exe_hint": "python"}))
            if real_ticks is not None:
                # Wrong start_ticks -> must NOT match and _stop_pid must NOT terminate it
                self.assertFalse(cl._pid_matches_record({"pid": proc.pid, "start_ticks": real_ticks + 999999, "exe_hint": "python"}))
                cl._stop_pid(proc.pid, "reused-test", start_ticks=real_ticks + 999999, exe_hint="python")
                self.assertIsNone(proc.poll(), "Mismatched start_ticks process must not be killed!")
            # Wrong exe_hint -> must NOT match and _stop_pid must NOT terminate it
            if cl._read_proc_cmdline(proc.pid):
                self.assertFalse(cl._pid_matches_record({"pid": proc.pid, "start_ticks": real_ticks, "exe_hint": "ggml-rpc-server"}))
                cl._stop_pid(proc.pid, "reused-exe", start_ticks=real_ticks, exe_hint="ggml-rpc-server")
                self.assertIsNone(proc.poll(), "Mismatched exe_hint process must not be killed!")
        finally:
            proc.terminate()
            proc.wait(timeout=5)


class ClusterPlannerTest(unittest.TestCase):
    def test_p0_3_generalized_mtp_pinning_never_corrupts_layer_48_on_62l_models(self):
        workers = [cl.WorkerNodeSpec(endpoint="198.51.100.10:50052", ram_gib=64.0, source="manual")]

        # 1. 62L DeepSeek+MTP (nextn_layers=1) -> pins ^blk\.61\.=CPU, NOT ^blk\.48\.=CPU!
        ds62 = _make_model(filename="DeepSeek-V4-MTP.gguf", arch="deepseek32", size_gib=65.0, blocks=62, embd=5120, has_mtp=True, nextn_layers=1)
        p62 = cl.compute_cluster_plan(ds62, coord_ram_gib=64.0, workers=workers)
        self.assertEqual(p62.total_layers, 61)
        self.assertIn(r"^blk\.61\.=CPU", p62.pinned_overrides)
        self.assertNotIn(r"^blk\.48\.=CPU", p62.pinned_overrides)

        # 2. 33L MTP (nextn_layers=1) -> pins ^blk\.32\.=CPU, NOT ^blk\.48\.=CPU!
        m33 = _make_model(filename="Small-MTP-33L.gguf", arch="glm4", size_gib=20.0, blocks=33, embd=4096, has_mtp=True, nextn_layers=1)
        p33 = cl.compute_cluster_plan(m33, coord_ram_gib=32.0, workers=workers)
        self.assertEqual(p33.total_layers, 32)
        self.assertIn(r"^blk\.32\.=CPU", p33.pinned_overrides)
        self.assertNotIn(r"^blk\.48\.=CPU", p33.pinned_overrides)

        # 3. 49L Qwen3.8+MTP (nextn_layers=1) -> pins ^blk\.48\.=CPU!
        q49 = _make_model(filename="Qwen3.8.gguf", arch="qwen4exp", size_gib=54.0, blocks=49, embd=4096, has_mtp=True, nextn_layers=1)
        p49 = cl.compute_cluster_plan(q49, coord_ram_gib=64.0, workers=workers)
        self.assertEqual(p49.total_layers, 48)
        self.assertIn(r"^blk\.48\.=CPU", p49.pinned_overrides)

        # 4. 61L non-MTP (nextn_layers=0) -> 0 blk.* overrides!
        ds61 = _make_model(filename="DeepSeek-61L-NoMTP.gguf", arch="deepseek2", size_gib=62.0, blocks=61, embd=5120, has_mtp=False, nextn_layers=0)
        p61 = cl.compute_cluster_plan(ds61, coord_ram_gib=64.0, workers=workers)
        self.assertEqual(p61.total_layers, 61)
        self.assertFalse(any("blk\\." in ov for ov in p61.pinned_overrides))

        # 5. Multi-head MTP (50L, nextn_layers=2) -> pins BOTH blk.48 and blk.49!
        m50 = _make_model(filename="MultiHead-MTP.gguf", arch="step35", size_gib=40.0, blocks=50, embd=4096, has_mtp=True, nextn_layers=2)
        p50 = cl.compute_cluster_plan(m50, coord_ram_gib=64.0, workers=workers)
        self.assertEqual(p50.total_layers, 48)
        self.assertIn(r"^blk\.48\.=CPU", p50.pinned_overrides)
        self.assertIn(r"^blk\.49\.=CPU", p50.pinned_overrides)

    def test_p1_3_ngl_matches_llama_model_i_gpu_start_exactly(self):
        # Verify exact llama-model.cpp:1959 identity:
        #   i_gpu_start = max(n_layer_all + 1 - offload_ngl, 0) == coord_layers
        workers = [cl.WorkerNodeSpec(endpoint="198.51.100.10:50052", ram_gib=32.0, source="manual")]

        # 24L non-MTP
        m24 = _make_model(filename="Qwen2.5.gguf", arch="qwen2", size_gib=10.0, blocks=24, embd=896, has_mtp=False, nextn_layers=0)
        p24 = cl.compute_cluster_plan(m24, coord_ram_gib=32.0, workers=workers)
        i_gpu_start_24 = max((24 + 1) - p24.offload_ngl, 0)
        self.assertEqual(i_gpu_start_24, p24.coord_layers)
        self.assertEqual(p24.coord_layers + sum(p24.worker_layers), 24)

        # 49L Qwen3.8 + 1 MTP
        q49 = _make_model(filename="Qwen3.8.gguf", arch="qwen4exp", size_gib=53.99, blocks=49, embd=4096, has_mtp=True, nextn_layers=1)
        p49 = cl.compute_cluster_plan(q49, coord_ram_gib=64.0, workers=workers)
        i_gpu_start_49 = max((49 + 1) - p49.offload_ngl, 0)
        self.assertEqual(i_gpu_start_49, p49.coord_layers)
        self.assertEqual(p49.coord_layers + sum(p49.worker_layers), 48)

    def test_heterogeneous_two_node_plan_pins_head_and_mtp_locally(self):
        model = _make_model(size_gib=53.99, blocks=49, embd=4096, has_mtp=True, nextn_layers=1)
        workers = [cl.WorkerNodeSpec(endpoint="198.51.100.10:50052", ram_gib=32.0, source="manual")]
        plan = cl.compute_cluster_plan(model, coord_ram_gib=64.0, workers=workers, split_mode="layer", ctx_size=8192)
        self.assertTrue(plan.feasible)
        self.assertEqual(plan.total_layers, 48)
        self.assertEqual(plan.coord_layers + sum(plan.worker_layers), 48)
        self.assertGreater(plan.coord_layers, sum(plan.worker_layers))
        self.assertIn(r"^output\.weight$=CPU", plan.pinned_overrides)
        self.assertIn(r"^output_norm\.weight$=CPU", plan.pinned_overrides)
        self.assertIn(r"^blk\.48\.=CPU", plan.pinned_overrides)
        for ov in plan.pinned_overrides:
            pat = ov.split("=", 1)[0]
            self.assertIsNone(re.search(pat, "blk.13.attn_output.weight"))
        self.assertGreater(plan.net_math["bandwidth_reduction_x"], 15.0)
        self.assertLess(plan.net_math["pinned_net_ms_per_tok_rc2_b4"], plan.net_math["pinned_net_ms_per_tok_n1"])

    def test_three_node_heterogeneous_plan_and_insufficient_ram_detection(self):
        model = _make_model(
            filename="DeepSeek-V4-Flash-0731-MaxQ-v4-00001-of-00003.gguf",
            arch="deepseek4",
            size_gib=62.3,
            blocks=61,
            embd=5120,
            has_mtp=False,
            nextn_layers=0,
        )
        workers = [
            cl.WorkerNodeSpec(endpoint="198.51.100.11:50052", ram_gib=32.0),
            cl.WorkerNodeSpec(endpoint="198.51.100.12:50052", ram_gib=16.0),
        ]
        plan = cl.compute_cluster_plan(model, coord_ram_gib=32.0, workers=workers, split_mode="layer", ctx_size=8192)
        self.assertTrue(plan.feasible)
        self.assertEqual(plan.coord_layers + sum(plan.worker_layers), 61)
        self.assertGreater(plan.worker_layers[0], plan.worker_layers[1])
        self.assertNotIn(r"^blk\.48\.=CPU", plan.pinned_overrides)

        tiny = cl.compute_cluster_plan(
            model,
            coord_ram_gib=16.0,
            workers=[cl.WorkerNodeSpec(endpoint="198.51.100.11:50052", ram_gib=16.0)],
            split_mode="layer",
        )
        self.assertFalse(tiny.feasible)
        self.assertGreater(tiny.shortfall_gib, 30.0)

    def test_max_workers_cap_and_sm_tensor_guards(self):
        model = _make_model(arch="qwen2", size_gib=10.0, blocks=24, has_mtp=False, nextn_layers=0)
        too_many = [cl.WorkerNodeSpec(endpoint=f"198.51.100.{i}:50052", ram_gib=16.0) for i in range(1, 18)]
        with self.assertRaises(ValueError):
            cl.compute_cluster_plan(model, coord_ram_gib=16.0, workers=too_many)

        nemo = _make_model(
            filename="NVIDIA-Nemotron-3.5-30B-A3B-VQ3-64.gguf",
            arch="nemotron_h_moe",
            size_gib=14.3,
            blocks=52,
            embd=2688,
            has_mtp=False,
            nextn_layers=0,
        )
        with self.assertRaises(ValueError):
            cl.compute_cluster_plan(
                nemo,
                coord_ram_gib=16.0,
                workers=[
                    cl.WorkerNodeSpec(endpoint="198.51.100.11:50052", ram_gib=16.0),
                    cl.WorkerNodeSpec(endpoint="198.51.100.12:50052", ram_gib=16.0),
                ],
                split_mode="tensor",
            )


class ClusterCLIGuardsTest(unittest.TestCase):
    def test_p0_4_allreduce_wire_flag_only_on_worker_not_start(self):
        parser = cl.build_arg_parser()
        # Accepted on worker
        ns_w = parser.parse_args(["worker", "--allreduce-wire", "q8"])
        self.assertEqual(ns_w.allreduce_wire, "q8")
        # Rejected on start (no longer a misleading no-op flag!)
        with self.assertRaises(SystemExit):
            parser.parse_args(["start", "-m", "x.gguf", "-w", "127.0.0.1:50052", "--allreduce-wire", "q8"])

    def test_p1_4_ssh_workers_rejected_with_sm_tensor(self):
        parser = cl.build_arg_parser()
        args = parser.parse_args([
            "start", "-m", "/fake/model.gguf",
            "--ssh-workers", "alice@worker1.lan:50052",
            "--split-mode", "tensor",
        ])
        fake_model = _make_model(arch="qwen2", blocks=24, has_mtp=False, nextn_layers=0)
        with mock.patch.object(cl, "detect_binary", return_value="/usr/bin/true"), \
             mock.patch.object(cl, "binary_supports_rpc", return_value=True), \
             mock.patch.object(mc, "inspect_gguf", return_value=fake_model):
            rc = cl.cmd_start(args)
            self.assertEqual(rc, 1)

    def test_p1_8_non_loopback_coordinator_host_fails_closed_without_api_key(self):
        parser = cl.build_arg_parser()
        args = parser.parse_args([
            "start", "-m", "/fake/model.gguf",
            "--workers", "127.0.0.1:50052",
            "--host", "0.0.0.0",
        ])
        fake_model = _make_model(arch="qwen2", blocks=24, has_mtp=False, nextn_layers=0)
        clean_env = {k: v for k, v in os.environ.items() if k != "LLAMA_API_KEY"}
        with mock.patch.dict(os.environ, clean_env, clear=True), \
             mock.patch.object(cl, "detect_binary", return_value="/usr/bin/true"), \
             mock.patch.object(cl, "binary_supports_rpc", return_value=True), \
             mock.patch.object(mc, "inspect_gguf", return_value=fake_model):
            rc = cl.cmd_start(args)
            self.assertEqual(rc, 1)

    def test_numeric_bounds_validation(self):
        parser = cl.build_arg_parser()
        bad_argvs = [
            ["worker", "--port", "0"],
            ["worker", "--port", "70000"],
            ["worker", "--threads", "0"],
            ["plan", "-m", "x.gguf", "-w", "127.0.0.1:50052=16", "--ctx-size", "16"],
            ["plan", "-m", "x.gguf", "-w", "127.0.0.1:50052=16", "--headroom-gib", "-1"],
            ["plan", "-m", "x.gguf", "-w", "127.0.0.1:50052=16", "--lan-mbps", "0"],
            ["start", "-m", "x.gguf", "-w", "127.0.0.1:50052", "--startup-timeout", "0"],
        ]
        for argv in bad_argvs:
            ns = parser.parse_args(argv)
            with self.assertRaises(ValueError, msg=f"Should reject bounds for {argv}"):
                cl._validate_numeric_bounds(ns)


if __name__ == "__main__":
    unittest.main()
