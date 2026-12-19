#!/usr/bin/env python3
"""Tests for check_flake_lock.py (synthetic fixtures; no nix, no repo code).

NOTE: the narHash values below are format-valid dummies (base64 of 32 zero
bytes), NOT real NAR hashes. They must never be copied into a real
flake.lock; only `nix flake update` produces a trustworthy narHash.
"""
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_flake_lock import check_flake_lock, parse_flake_inputs

PINNED_REV = "017c3a785bf2118947b3593f5f7696d4225f0306"   # flake.nix pin
STALE_REV = "46eb1742db6d2caec1bfa848c5702b1bdcc815e5"    # stale lock rev
NIXPKGS_REV = "2786a2a72088ecf32aea5b3ec52099e6a7cff78f"
DUMMY_NARHASH = "sha256-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="  # dummy, format only

FLAKE = """
{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    llama-cpp = {
      url = "github:ggml-org/llama.cpp/%s";
      flake = false;
    };
  };
}
""" % PINNED_REV


def make_lock(llama_rev=PINNED_REV, nixpkgs_ref="nixos-unstable",
              narhash=DUMMY_NARHASH, last_modified=1795240830):
    return {
        "nodes": {
            "llama-cpp": {
                "flake": False,
                "locked": {
                    "lastModified": last_modified,
                    "narHash": narhash,
                    "owner": "ggml-org",
                    "repo": "llama.cpp",
                    "rev": llama_rev,
                    "type": "github",
                },
                "original": {
                    "owner": "ggml-org",
                    "repo": "llama.cpp",
                    "rev": llama_rev,
                    "type": "github",
                },
            },
            "nixpkgs": {
                "locked": {
                    "lastModified": 1795234589,
                    "narHash": DUMMY_NARHASH,
                    "owner": "NixOS",
                    "repo": "nixpkgs",
                    "rev": NIXPKGS_REV,
                    "type": "github",
                },
                "original": {
                    "owner": "NixOS",
                    "ref": nixpkgs_ref,
                    "repo": "nixpkgs",
                    "type": "github",
                },
            },
            "root": {"inputs": {"llama-cpp": "llama-cpp", "nixpkgs": "nixpkgs"}},
        },
        "root": "root",
        "version": 7,
    }


class ParseTest(unittest.TestCase):
    def test_parses_both_input_shapes(self):
        inputs = parse_flake_inputs(FLAKE)
        self.assertEqual(inputs["llama-cpp"]["rev"], PINNED_REV)
        self.assertIsNone(inputs["llama-cpp"]["ref"])
        self.assertEqual(inputs["nixpkgs"]["ref"], "nixos-unstable")
        self.assertIsNone(inputs["nixpkgs"]["rev"])

    def test_inline_comment_with_brace_does_not_drop_inputs(self):
        flake_with_inline_brace = """
{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable"; # note with closing brace }
    /* block comment with } brace */
    llama-cpp = {
      url = "github:ggml-org/llama.cpp/%s"; # inline } inside block
      flake = false;
    };
  };
}
""" % PINNED_REV
        inputs = parse_flake_inputs(flake_with_inline_brace)
        self.assertIn("nixpkgs", inputs)
        self.assertIn("llama-cpp", inputs)
        self.assertEqual(inputs["llama-cpp"]["rev"], PINNED_REV)


class CoherenceTest(unittest.TestCase):
    def test_coherent_lock_passes(self):
        self.assertEqual(check_flake_lock(FLAKE, make_lock()), [])

    def test_stale_llama_rev_fails(self):
        errors = check_flake_lock(FLAKE, make_lock(llama_rev=STALE_REV))
        self.assertTrue(any("llama-cpp.locked.rev" in e and STALE_REV in e for e in errors), errors)
        self.assertTrue(any("llama-cpp.original.rev" in e for e in errors), errors)

    def test_nixpkgs_ref_mismatch_fails(self):
        errors = check_flake_lock(FLAKE, make_lock(nixpkgs_ref="nixos-25.05"))
        self.assertTrue(any("nixpkgs.original.ref" in e for e in errors), errors)

    def test_bad_narhash_fails(self):
        errors = check_flake_lock(FLAKE, make_lock(narhash="sha256-not-valid"))
        self.assertTrue(any("narHash" in e for e in errors), errors)

    def test_missing_node_fails(self):
        lock = make_lock()
        del lock["nodes"]["root"]["inputs"]["llama-cpp"]
        errors = check_flake_lock(FLAKE, lock)
        self.assertTrue(any("llama-cpp" in e for e in errors), errors)

    def test_stale_extra_root_input_fails(self):
        lock = make_lock()
        lock["nodes"]["root"]["inputs"]["removed-input"] = "removed-input"
        errors = check_flake_lock(FLAKE, lock)
        self.assertTrue(any("removed-input" in e for e in errors), errors)

    def test_malformed_non_dict_lock_returns_errors_without_crashing(self):
        for bad_lock in ([], None, "not-an-object", 42):
            with self.subTest(bad_lock=bad_lock):
                errors = check_flake_lock(FLAKE, bad_lock)
                self.assertTrue(errors)
        bad_root = make_lock()
        bad_root["root"] = ["root"]
        self.assertTrue(check_flake_lock(FLAKE, bad_root))
        bad_fields = make_lock()
        bad_fields["nodes"]["llama-cpp"]["locked"] = ["not-a-dict"]
        bad_fields["nodes"]["nixpkgs"]["original"] = 123
        errors = check_flake_lock(FLAKE, bad_fields)
        self.assertTrue(any("llama-cpp.locked" in e for e in errors), errors)
        self.assertTrue(any("nixpkgs.original" in e for e in errors), errors)


class CliTest(unittest.TestCase):
    def _run_cli(self, lock, *extra):
        with tempfile.TemporaryDirectory() as td:
            flake = Path(td) / "flake.nix"
            lockp = Path(td) / "flake.lock"
            flake.write_text(FLAKE, encoding="utf-8")
            lockp.write_text(json.dumps(lock), encoding="utf-8")
            script = Path(__file__).resolve().parent / "check_flake_lock.py"
            return subprocess.run(
                [sys.executable, str(script), "--flake", str(flake),
                 "--lock", str(lockp), *extra],
                text=True, capture_output=True,
            )

    def test_cli_pass_on_coherent(self):
        res = self._run_cli(make_lock())
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("[PASS]", res.stdout)

    def test_cli_fail_on_stale(self):
        res = self._run_cli(make_lock(llama_rev=STALE_REV))
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("[FAIL]", res.stdout)

    def test_cli_warn_only_on_stale(self):
        res = self._run_cli(make_lock(llama_rev=STALE_REV), "--warn-only")
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("[WARN]", res.stdout)


if __name__ == "__main__":
    unittest.main()
