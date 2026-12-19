#!/usr/bin/env python3
"""Coherence check between flake.nix inputs and flake.lock (no nix required).

Invoked by Gate 1 of scripts/preflight_release_check.py; also runnable
standalone. Stdlib only.

What it verifies, for every `github:` input declared in flake.nix:
  * a corresponding node exists in flake.lock (via root.inputs mapping);
  * locked/original owner+repo+type match the declared input;
  * if flake.nix pins a 40-hex rev, locked.rev AND original.rev equal it;
  * if flake.nix names a ref (branch), original.ref equals it and
    locked.rev is a 40-hex commit;
  * locked.narHash is a well-formed SRI sha256 and lastModified is a
    positive integer.

What it does NOT verify: that narHash is the true NAR hash of the locked
tree, or that the flake evaluates/builds. Only `nix flake check` / a build
can prove that. This check exists so a stale lock (flake.nix bumped,
flake.lock not regenerated) fails fast in preflight/CI without nix.

Exit codes: 0 = coherent (or --warn-only), 1 = incoherent, 2 = unreadable.
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import sys
from pathlib import Path
from typing import Any

REV_RE = re.compile(r"^[0-9a-f]{40}$")
NARHASH_RE = re.compile(r"^sha256-([A-Za-z0-9+/]{43}=)$")

_NAME_RE = re.compile(r'"(?P<quoted>[^"]+)"|(?P<bare>[A-Za-z_][A-Za-z0-9_-]*)')
_URL_RE = re.compile(r'url\s*=\s*"github:(?P<spec>[^"]+)"')
_DOTTED_URL_RE = re.compile(r'\.url\s*=\s*"github:(?P<spec>[^"]+)"')
_STRING_URL_RE = re.compile(r'=\s*"github:(?P<spec>[^"]+)"')


def _brace_block(text: str, open_idx: int) -> tuple[str, int]:
    """Return (inner_text, index_after_closing_brace) for the { at open_idx.

    String literals are skipped so braces inside them do not affect depth.
    """
    depth = 0
    i = open_idx
    while i < len(text):
        ch = text[i]
        if ch == '"':
            i += 1
            while i < len(text) and text[i] != '"':
                i += 2 if text[i] == "\\" else 1
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i], i + 1
        i += 1
    return text[open_idx + 1 :], len(text)


def _spec_to_input(spec: str) -> dict[str, str | None] | None:
    spec = spec.split("?", 1)[0]  # strip ?dir=... etc.
    parts = spec.split("/")
    if len(parts) < 2:
        return None
    rest = "/".join(parts[2:]) or None
    rev = rest if rest and REV_RE.match(rest) else None
    return {"owner": parts[0], "repo": parts[1], "rev": rev, "ref": None if rev else rest}


def _strip_nix_comments(text: str) -> str:
    """Remove Nix `# ...` line comments and `/* ... */` block comments outside strings."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            out.append(ch)
            i += 1
            while i < n:
                c = text[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(text[i + 1])
                    i += 2
                    continue
                i += 1
                if c == '"':
                    break
        elif ch == "#":
            while i < n and text[i] != "\n":
                i += 1
        elif ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_flake_inputs(flake_text: str) -> dict[str, dict[str, str | None]]:
    """Extract github: inputs declared in the `inputs = { ... }` block.

    Deliberately a small textual parser, not a Nix evaluator. It handles the
    shapes used in this repo, at the top level of the inputs block:
        name.url = "github:owner/repo[/ref-or-rev]";
        name = { url = "github:owner/repo[/ref-or-rev]"; flake = false; };
        name = "github:owner/repo[/ref-or-rev]";
    Inputs declared in other shapes (follows, let-bound URLs, interpolation)
    are not seen; extend this parser if the flake grows those.
    """
    # Strip line and block comments outside string literals so braces inside
    # inline comments (e.g. `# }`) cannot break brace matching.
    text = _strip_nix_comments(flake_text)
    m = re.search(r"\binputs\s*=\s*\{", text)
    if not m:
        return {}
    block, _ = _brace_block(text, m.end() - 1)

    inputs: dict[str, dict[str, str | None]] = {}
    i = 0
    while i < len(block):
        if block[i] in " \t\r\n;":
            i += 1
            continue
        name_m = _NAME_RE.match(block, i)
        if not name_m:
            i += 1
            continue
        name = name_m.group("quoted") or name_m.group("bare")
        rest = block[name_m.end() :]

        dotted = _DOTTED_URL_RE.match(rest)
        if dotted:
            parsed = _spec_to_input(dotted.group("spec"))
            if parsed:
                inputs[name] = parsed
            i = name_m.end() + dotted.end()
            continue

        assign = re.match(r"\s*=\s*", rest)
        if not assign:
            i = name_m.end()
            continue
        value_start = name_m.end() + assign.end()
        if value_start < len(block) and block[value_start] == "{":
            inner, after = _brace_block(block, value_start)
            url_m = _URL_RE.search(inner)
            if url_m:
                parsed = _spec_to_input(url_m.group("spec"))
                if parsed:
                    inputs[name] = parsed
            i = after
            continue
        string_m = _STRING_URL_RE.match(block[name_m.end() :])
        if string_m:
            parsed = _spec_to_input(string_m.group("spec"))
            if parsed:
                inputs[name] = parsed
            i = name_m.end() + string_m.end()
            continue
        i = value_start  # some other value shape: skip the name, keep scanning
    return inputs


def _valid_narhash(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    m = NARHASH_RE.match(value)
    if not m:
        return False
    try:
        return len(base64.b64decode(m.group(1), validate=True)) == 32
    except Exception:
        return False


def check_flake_lock(flake_text: str, lock: Any) -> list[str]:
    """Return a list of coherence errors (empty = coherent)."""
    errors: list[str] = []
    declared = parse_flake_inputs(flake_text)
    if not declared:
        return ["flake.nix: no github: inputs found (parser shapes: name.url / name = { url = ...; })"]

    if not isinstance(lock, dict):
        return [f"flake.lock: top-level JSON must be an object, got {type(lock).__name__}"]
    nodes = lock.get("nodes")
    if not isinstance(nodes, dict):
        return ["flake.lock: missing 'nodes' object"]
    root_name = lock.get("root", "root")
    if not isinstance(root_name, str):
        return [f"flake.lock: invalid root node name {root_name!r}"]
    root = nodes.get(root_name)
    if not isinstance(root, dict) or not isinstance(root.get("inputs"), dict):
        return [f"flake.lock: missing root node '{root_name}' inputs"]
    root_inputs: dict[str, Any] = root["inputs"]

    for name, want in sorted(declared.items()):
        node_name = root_inputs.get(name)
        if not isinstance(node_name, str):
            errors.append(f"flake.lock: input '{name}' declared in flake.nix has no lock node")
            continue
        node = nodes.get(node_name)
        if not isinstance(node, dict):
            errors.append(f"flake.lock: node '{node_name}' for input '{name}' missing")
            continue
        raw_locked = node.get("locked")
        raw_original = node.get("original")
        if not isinstance(raw_locked, dict):
            errors.append(f"flake.lock: {name}.locked must be an object, got {type(raw_locked).__name__}")
        if not isinstance(raw_original, dict):
            errors.append(f"flake.lock: {name}.original must be an object, got {type(raw_original).__name__}")
        if not isinstance(raw_locked, dict) or not isinstance(raw_original, dict):
            continue
        locked = raw_locked
        original = raw_original

        for label, spec in (("locked", locked), ("original", original)):
            if spec.get("type") != "github":
                errors.append(f"flake.lock: {name}.{label}.type={spec.get('type')!r}, expected 'github'")
            for field in ("owner", "repo"):
                got = spec.get(field)
                if not isinstance(got, str) or got.lower() != str(want[field]).lower():
                    errors.append(
                        f"flake.lock: {name}.{label}.{field}={got!r}, flake.nix declares {want[field]!r}"
                    )

        if want["rev"]:
            for label, spec in (("locked", locked), ("original", original)):
                if spec.get("rev") != want["rev"]:
                    errors.append(
                        f"flake.lock: {name}.{label}.rev={spec.get('rev')} != "
                        f"flake.nix pinned rev {want['rev']} "
                        f"(stale lock: run `nix flake update {name}`)"
                    )
        elif want["ref"]:
            if original.get("ref") != want["ref"]:
                errors.append(
                    f"flake.lock: {name}.original.ref={original.get('ref')!r} != "
                    f"flake.nix ref {want['ref']!r} (run `nix flake update {name}`)"
                )
            if not (isinstance(locked.get("rev"), str) and REV_RE.match(locked["rev"])):
                errors.append(f"flake.lock: {name}.locked.rev={locked.get('rev')!r} is not a 40-hex commit")
        else:
            if not (isinstance(locked.get("rev"), str) and REV_RE.match(locked["rev"])):
                errors.append(f"flake.lock: {name}.locked.rev={locked.get('rev')!r} is not a 40-hex commit")

        if not _valid_narhash(locked.get("narHash")):
            errors.append(f"flake.lock: {name}.locked.narHash={locked.get('narHash')!r} is not a valid SRI sha256")
        last_modified = locked.get("lastModified")
        if not isinstance(last_modified, int) or isinstance(last_modified, bool) or last_modified <= 0:
            errors.append(f"flake.lock: {name}.locked.lastModified={last_modified!r} is not a positive integer")

    for name in sorted(root_inputs):
        if name not in declared:
            errors.append(f"flake.lock: root input '{name}' not declared in flake.nix (stale lock node)")

    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check flake.nix <-> flake.lock coherence (no nix required)")
    ap.add_argument("--flake", default="flake.nix", help="path to flake.nix")
    ap.add_argument("--lock", default="flake.lock", help="path to flake.lock")
    ap.add_argument(
        "--warn-only",
        action="store_true",
        help="report incoherence as warnings and exit 0 "
        "(only until the lock is regenerated; then drop this flag)",
    )
    args = ap.parse_args(argv)

    try:
        flake_text = Path(args.flake).read_text(encoding="utf-8")
        lock = json.loads(Path(args.lock).read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[FATAL] cannot read flake/lock: {exc}", file=sys.stderr)
        return 2

    errors = check_flake_lock(flake_text, lock)
    if not errors:
        print("[PASS] flake.nix <-> flake.lock coherent")
        return 0
    label = "WARN" if args.warn_only else "FAIL"
    for err in errors:
        print(f"[{label}] {err}")
    if args.warn_only:
        print("flake.lock incoherence tolerated (--warn-only); regenerate with nix and remove the flag.")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
