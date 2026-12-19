"""Regression tests for sse_gateway.py: SSE normalizer and bind/auth policy."""

import http.client
import importlib.util
import json
import os
import socket
import subprocess
import sys
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path


def _load_gateway():
    # Keep the import side-effect free: the module opens /dev/shm when HARP_CACHE
    # is enabled, which a unit test must not do. Restore the caller's environment.
    previous = os.environ.get("HARP_CACHE")
    os.environ["HARP_CACHE"] = "0"
    try:
        path = Path(__file__).resolve().parent / "sse_gateway.py"
        spec = importlib.util.spec_from_file_location("sse_gateway_under_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            os.environ.pop("HARP_CACHE", None)
        else:
            os.environ["HARP_CACHE"] = previous
    return module


gw = _load_gateway()

TOOL_OPEN = "<tool_call>"
TOOL_CLOSE = "</tool_call>"


def _event(type_, **payload):
    payload["type"] = type_
    return f"event: {type_}\ndata: {json.dumps(payload)}\n\n"


def _stream(parts):
    out = [
        _event(
            "message_start",
            message={
                "id": "msg",
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": "test",
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        ),
        _event(
            "content_block_start",
            index=0,
            content_block={"type": "text", "text": ""},
        ),
    ]
    for part in parts:
        out.append(
            _event(
                "content_block_delta",
                index=0,
                delta={"type": "text_delta", "text": part},
            )
        )
    out.append(_event("content_block_stop", index=0))
    out.append(
        _event(
            "message_delta",
            delta={"stop_reason": "end_turn", "stop_sequence": None},
            usage={"output_tokens": 1},
        )
    )
    out.append(_event("message_stop"))
    return "".join(out)


def _events(rendered):
    events = []
    for block in rendered.split("\n\n"):
        for line in block.split("\n"):
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


class ToolCallStreamingTest(unittest.TestCase):
    def _run(self, parts):
        stream_filter = gw.ThinkBlockFilter(
            mode="med", schemas={"Bash": {"command": {"type": "string"}}}
        )
        rendered = stream_filter.feed(_stream(parts)) + stream_filter.flush()
        return _events(rendered)

    def _assert_single_bash_call(self, events):
        starts = [
            e
            for e in events
            if e["type"] == "content_block_start"
            and e.get("content_block", {}).get("type") == "tool_use"
        ]
        self.assertEqual(len(starts), 1, events)
        self.assertEqual(starts[0]["content_block"]["name"], "Bash")
        deltas = [
            e
            for e in events
            if e["type"] == "content_block_delta"
            and e.get("delta", {}).get("type") == "input_json_delta"
        ]
        self.assertEqual(len(deltas), 1, events)
        self.assertEqual(
            json.loads(deltas[0]["delta"]["partial_json"]), {"command": "ls"}
        )
        message_delta = next(e for e in events if e["type"] == "message_delta")
        self.assertEqual(message_delta["delta"]["stop_reason"], "tool_use")

    def test_tool_call_in_one_delta(self):
        text = (
            TOOL_OPEN
            + '{"name": "Bash", "arguments": {"command": "ls"}}'
            + TOOL_CLOSE
        )
        self._assert_single_bash_call(self._run([text]))

    def test_close_tag_split_across_deltas(self):
        text = (
            TOOL_OPEN
            + '{"name": "Bash", "arguments": {"command": "ls"}}'
            + TOOL_CLOSE
        )
        for split in range(1, len(text)):
            with self.subTest(split=split):
                self._assert_single_bash_call(self._run([text[:split], text[split:]]))

    def test_text_before_and_after_tool_call(self):
        text = (
            "Running it now.\n"
            + TOOL_OPEN
            + '{"name": "Bash", "arguments": {"command": "ls"}}'
            + TOOL_CLOSE
            + "\nDone."
        )
        for split in range(1, len(text)):
            with self.subTest(split=split):
                events = self._run([text[:split], text[split:]])
                self._assert_single_bash_call(events)
                visible = "".join(
                    e["delta"]["text"]
                    for e in events
                    if e["type"] == "content_block_delta"
                    and e.get("delta", {}).get("type") == "text_delta"
                )
                self.assertIn("Running it now.", visible)
                self.assertIn("Done.", visible)
                self.assertNotIn("<tool_call>", visible)
                self.assertNotIn("</tool_call>", visible)


class NativeBlockIndexTest(unittest.TestCase):
    """Native thinking-after-text streams must never reuse or orphan block indices."""

    def _native_stream(self):
        def cb_start(index, cb):
            return _event("content_block_start", index=index, content_block=cb)

        def cb_delta(index, delta):
            return _event("content_block_delta", index=index, delta=delta)

        return (
            _event(
                "message_start",
                message={
                    "id": "msg", "type": "message", "role": "assistant",
                    "content": [], "model": "test", "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
            )
            + cb_start(0, {"type": "text", "text": ""})
            + cb_delta(0, {"type": "text_delta", "text": "Here"})
            + _event("content_block_stop", index=0)
            + cb_start(1, {"type": "thinking", "thinking": ""})
            + cb_delta(1, {"type": "thinking_delta", "thinking": "double check"})
            + _event("content_block_stop", index=1)
            + cb_start(2, {"type": "text", "text": ""})
            + cb_delta(2, {"type": "text_delta", "text": "Final: 42."})
            + _event("content_block_stop", index=2)
            + _event(
                "message_delta",
                delta={"stop_reason": "end_turn", "stop_sequence": None},
                usage={"output_tokens": 3},
            )
            + _event("message_stop")
        )

    def test_native_thinking_after_text_uses_distinct_indices(self):
        stream = self._native_stream()
        for feed_size in (1, 2, 3, 5, 7, 11, 13, 4096):
            with self.subTest(feed=feed_size):
                stream_filter = gw.ThinkBlockFilter(mode="med", schemas={})
                rendered = ""
                for i in range(0, len(stream), feed_size):
                    rendered += stream_filter.feed(stream[i:i + feed_size])
                rendered += stream_filter.flush()
                events = _events(rendered)

                starts = [
                    (e["index"], e["content_block"]["type"])
                    for e in events
                    if e["type"] == "content_block_start"
                ]
                stops = [e["index"] for e in events if e["type"] == "content_block_stop"]
                deltas = [
                    (e["index"], e["delta"]["type"])
                    for e in events
                    if e["type"] == "content_block_delta"
                ]
                opened = [i for i, _ in starts]
                self.assertEqual(
                    len(opened), len(set(opened)),
                    f"duplicate block index in {starts}",
                )
                self.assertEqual(
                    sorted(opened), sorted(set(stops)),
                    "every opened block must be stopped exactly once",
                )
                self.assertTrue(
                    all(i in opened for i, _ in deltas),
                    f"delta on a block that never opened: {deltas}",
                )
                self.assertEqual(
                    [t for _, t in starts], ["text", "thinking", "text"]
                )

    def test_native_thinking_after_text_in_no_think_mode(self):
        """mode=no still emits the text block; its stop must be closed when thinking follows."""
        stream = self._native_stream()
        for feed_size in (1, 3, 7, 64, 4096):
            with self.subTest(feed=feed_size):
                stream_filter = gw.ThinkBlockFilter(mode="no", schemas={})
                rendered = ""
                for i in range(0, len(stream), feed_size):
                    rendered += stream_filter.feed(stream[i:i + feed_size])
                rendered += stream_filter.flush()
                events = _events(rendered)

                opened = [
                    e["index"] for e in events
                    if e["type"] == "content_block_start"
                ]
                stopped = [
                    e["index"] for e in events
                    if e["type"] == "content_block_stop"
                ]
                self.assertEqual(len(opened), len(set(opened)),
                                 f"duplicate block index in {opened}")
                self.assertEqual(sorted(opened), sorted(stopped),
                                 f"block lifecycle mismatch: {opened} vs {stopped}")
                # thinking content must be suppressed in mode=no
                self.assertFalse(any(
                    e.get("delta", {}).get("type") == "thinking_delta"
                    for e in events
                ))


class ValidateGatewayBindTest(unittest.TestCase):
    """Non-loopback binds (and wildcard CORS) must require an API key."""

    def test_loopback_hosts_need_no_key(self):
        for host in ("127.0.0.1", "127.0.0.2", "127.255.0.1", "::1", "[::1]",
                     "localhost", "LOCALHOST", "localhost.", " 127.0.0.1 "):
            with self.subTest(host=host):
                gw._validate_gateway_bind(host, "", "http://127.0.0.1:8787")

    def test_non_loopback_hosts_rejected_without_key(self):
        # "" would bind every interface; "127.1"/hostnames are not canonical
        # loopback, so they fail closed instead of being guessed at.
        # Uses RFC 5737 TEST-NET addresses (never RFC1918 private LAN IPs).
        for host in ("0.0.0.0", "::", "::0", "[::]", "0:0:0:0:0:0:0:0", "",
                     "   ", "192.0.2.10", "198.51.100.5", "203.0.113.10",
                     "8.8.8.8", "myhost", "example.local", "0", "127.1",
                     "[localhost]", "127.0.0.1%eth0"):
            with self.subTest(host=host):
                with self.assertRaises(ValueError):
                    gw._validate_gateway_bind(host, "")

    def test_non_loopback_allowed_with_key(self):
        for host in ("0.0.0.0", "::", "192.0.2.10", "myhost"):
            with self.subTest(host=host):
                gw._validate_gateway_bind(host, "secret")

    def test_whitespace_key_counts_as_no_key(self):
        with self.assertRaises(ValueError):
            gw._validate_gateway_bind("0.0.0.0", "   ")

    def test_wildcard_cors_requires_key_even_on_loopback(self):
        with self.assertRaises(ValueError):
            gw._validate_gateway_bind("127.0.0.1", "", "*")
        gw._validate_gateway_bind("127.0.0.1", "secret", "*")
        gw._validate_gateway_bind("0.0.0.0", "secret", "*")
        gw._validate_gateway_bind("127.0.0.1", "", "")


class GatewayAuthHttpTest(unittest.TestCase):
    """Real HTTP against GatewayHandler on an ephemeral loopback port.

    The configured GATEWAY_HOST/API key globals are patched per test; the
    socket itself always stays on 127.0.0.1. A POST with a bogus
    Content-Length returns 400 only after auth passes, so 400 vs 401
    distinguishes "authenticated" from "rejected" without an upstream.
    """

    def _serve(self, configured_host, api_key):
        saved = (gw.GATEWAY_HOST, gw.GATEWAY_API_KEY)
        gw.GATEWAY_HOST, gw.GATEWAY_API_KEY = configured_host, api_key
        server = ThreadingHTTPServer(("127.0.0.1", 0), gw.GatewayHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(lambda: (server.shutdown(), server.server_close(),
                                 setattr(gw, "GATEWAY_HOST", saved[0]),
                                 setattr(gw, "GATEWAY_API_KEY", saved[1])))
        return server.server_address[1]

    def _post_status(self, port, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.putrequest("POST", "/v1/chat/completions",
                            skip_host=True, skip_accept_encoding=True)
            conn.putheader("Host", "127.0.0.1")
            conn.putheader("Content-Length", "bogus")
            for name, value in (headers or {}).items():
                conn.putheader(name, value)
            conn.endheaders()
            return conn.getresponse().status
        finally:
            conn.close()

    def test_loopback_without_key_still_open(self):
        port = self._serve("127.0.0.1", "")
        self.assertEqual(self._post_status(port), 400)

    def test_non_loopback_without_key_fails_closed(self):
        port = self._serve("0.0.0.0", "")
        self.assertEqual(self._post_status(port), 401)
        self.assertEqual(
            self._post_status(port, {"Authorization": "Bearer anything"}), 401)

    def test_non_loopback_with_key_requires_it(self):
        port = self._serve("0.0.0.0", "secret")
        self.assertEqual(self._post_status(port), 401)
        self.assertEqual(
            self._post_status(port, {"Authorization": "Bearer wrong"}), 401)
        self.assertEqual(
            self._post_status(port, {"Authorization": "Bearer secret"}), 400)
        self.assertEqual(
            self._post_status(port, {"x-api-key": "secret"}), 400)


class GatewayStartupTest(unittest.TestCase):
    """The real entry point must refuse unsafe configs before binding."""

    def _run_gateway(self, env_extra, args=("0",)):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("GATEWAY_")}
        env.update({"HARP_CACHE": "0"}, **env_extra)
        return subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parent
                                 / "sse_gateway.py"), *args],
            env=env, capture_output=True, text=True, timeout=15)

    def test_refuses_non_loopback_without_key(self):
        for env_extra in ({"GATEWAY_HOST": "0.0.0.0"},
                          {"GATEWAY_HOST": "192.0.2.10"},
                          {"GATEWAY_HOST": "0.0.0.0",
                           "GATEWAY_API_KEY": "   "},
                          {"GATEWAY_CORS_ORIGIN": "*"}):
            with self.subTest(env=env_extra):
                result = self._run_gateway(env_extra)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("Refusing to start", result.stderr)
                self.assertIn("GATEWAY_API_KEY", result.stderr)
                self.assertNotIn("Listening", result.stdout)

    def test_loopback_without_key_starts_and_serves(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("GATEWAY_")}
        env.update({"HARP_CACHE": "0", "GATEWAY_HOST": "127.0.0.1"})
        proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve().parent
                                 / "sse_gateway.py"), str(port)],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 10
            status = None
            while time.monotonic() < deadline and proc.poll() is None:
                try:
                    conn = http.client.HTTPConnection("127.0.0.1", port,
                                                      timeout=2)
                    conn.request("GET", "/")  # local UI; /health proxies upstream
                    status = conn.getresponse().status
                    conn.close()
                    break
                except OSError:
                    time.sleep(0.1)
            self.assertEqual(status, 200)
        finally:
            proc.terminate()
            proc.wait(timeout=10)


class ShmSlot0AndWarmupSecurityTest(unittest.TestCase):
    """Fail-closed /dev/shm Slot-0 lstat checks and O_NOFOLLOW warmup payload capture."""

    def test_slot0_snapshot_validation_rejects_symlinks_fifos_and_permissive_modes(self):
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            good = Path(td) / "slot0_good.bin"
            good.write_bytes(b"ok")
            os.chmod(good, 0o600)
            self.assertTrue(gw._is_safe_slot0_snapshot(str(good)))

            perm = Path(td) / "slot0_perm.bin"
            perm.write_bytes(b"bad")
            os.chmod(perm, 0o644)
            if os.name != "nt":
                self.assertFalse(gw._is_safe_slot0_snapshot(str(perm)))

            link = Path(td) / "slot0_link.bin"
            os.symlink(good, link)
            self.assertFalse(gw._is_safe_slot0_snapshot(str(link)))

            dangling = Path(td) / "slot0_dangling.bin"
            os.symlink(Path(td) / "does_not_exist", dangling)
            self.assertFalse(gw._is_safe_slot0_snapshot(str(dangling)))

            if hasattr(os, "mkfifo"):
                fifo = Path(td) / "slot0_fifo.bin"
                os.mkfifo(fifo, 0o600)
                self.assertFalse(gw._is_safe_slot0_snapshot(str(fifo)))

            # Verify _ensure_slot0_restored never contacts upstream when pre-existing /dev/shm snap is unsafe
            snap_name = f"test_slot0_{os.getpid()}.bin"
            uid_snap = f"/dev/shm/test_slot0_{os.getpid()}_{gw._EUID}.bin"
            try:
                Path(uid_snap).unlink(missing_ok=True)
                os.symlink(good, uid_snap)
                with mock.patch.object(gw, "SLOT0_SNAPSHOT_NAME", snap_name), \
                     mock.patch.object(gw.urllib.request, "urlopen") as mock_open:
                    gw._ensure_slot0_restored("http://127.0.0.1:8789")
                    mock_open.assert_not_called()
            finally:
                try:
                    os.unlink(uid_snap)
                except OSError:
                    pass

    def test_warmup_payload_capture_enforces_nofollow_and_0600(self):
        import stat
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            victim = Path(td) / "victim.txt"
            victim.write_text("do-not-overwrite", encoding="utf-8")
            link = Path(td) / "warmup_link.json"
            os.symlink(victim, link)
            with self.assertRaises(OSError):
                gw._write_warmup_payload_secure(str(link), {"hello": "world"})
            self.assertEqual(victim.read_text(encoding="utf-8"), "do-not-overwrite")

            if hasattr(os, "mkfifo"):
                fifo = Path(td) / "warmup_fifo.json"
                os.mkfifo(fifo, 0o600)
                with self.assertRaises(OSError):
                    gw._write_warmup_payload_secure(str(fifo), {"hello": "world"})

            out = Path(td) / "nested" / "warmup.json"
            gw._write_warmup_payload_secure(str(out), {"model": "test", "ok": True})
            st = os.lstat(out)
            self.assertTrue(stat.S_ISREG(st.st_mode))
            if os.name != "nt":
                self.assertEqual(st.st_mode & 0o777, 0o600)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8")), {"model": "test", "ok": True})


if __name__ == "__main__":
    unittest.main()
