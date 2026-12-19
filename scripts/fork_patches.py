#!/usr/bin/env python3
"""Patch layers of the in-repo llama.cpp/ engine tree (the same idea as llama-modchip's patches/).

The engine is built from the plain-file llama.cpp/ tree. That tree is also kept as layers,
listed in order in patches/fork/series:

    upstream ggml-org/llama.cpp @ <base>              (the commit llama-modchip's patch applies to)
    + patches/llama-modchip-vX.Y.Z.patch              llama-modchip, byte-identical to its release
    + patches/modchip-rpc-cluster.patch               llama-modchip, byte-identical to its release
    + patches/fork/0000-upstream-*.patch              upstream <base> -> our pin, merged with modchip
    + patches/fork/0001-*.patch ...                   this fork's own changes, one patch per area

Commands:
    check                  rebuild the tree from upstream + the patches, compare it with llama.cpp/
    export                 rewrite this fork's own patches (the ones with an area) from llama.cpp/
    apply DIR [--upto P]   write the rebuilt tree (up to and including patch P) into DIR
    trees                  print the tree hash after each layer

Use --rev to pick the commit whose llama.cpp/ is compared or exported (default HEAD); commit
the tree first. Upstream is fetched with depth 1 from $LLAMA_UPSTREAM_REPO (default
https://github.com/ggml-org/llama.cpp.git) unless the base commit is already in this repository.

Updating (see patches/fork/README.md):
  * new llama-modchip release: replace its patch files and the base in series, rebuild the
    0000 layer (upstream base -> our pin merged with the new modchip), then re-apply this
    fork's patches with `git apply -3` on top and resolve; build, validate, commit the tree,
    run `export` and `check`.
  * new upstream pin: rebuild the 0000 layer only, then the same as above.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SERIES = REPO_ROOT / "patches" / "fork" / "series"
SOURCE_DIR = "llama.cpp"
DEFAULT_UPSTREAM = "https://github.com/ggml-org/llama.cpp.git"
DIFF_OPTS = ["--binary", "--full-index", "--no-renames", "--no-color", "--no-ext-diff",
             "--src-prefix=a/", "--dst-prefix=b/"]


def git(args: list[str], cwd: Path, env: dict[str, str] | None = None, capture: bool = True,
        check: bool = True) -> str:
    cmd = ["git", "-c", "core.autocrlf=false", "-c", "core.safecrlf=false", *args]
    res = subprocess.run(cmd, cwd=cwd, env=env, check=False,
                         stdout=subprocess.PIPE if capture else None,
                         stderr=subprocess.PIPE if capture else None)
    if check and res.returncode != 0:
        err = res.stderr.decode("utf-8", "replace") if capture and res.stderr else ""
        raise SystemExit(f"git {' '.join(args[:3])} failed ({res.returncode}): {err.strip()}")
    return res.stdout.decode("utf-8", "replace").strip() if capture and res.stdout else ""


class Layer:
    def __init__(self, path: str, areas: list[str]) -> None:
        self.path = path
        self.areas = areas  # empty: fixed layer; ["*"]: everything not in the other areas

    @property
    def name(self) -> str:
        return Path(self.path).name


def read_series() -> tuple[str, list[Layer]]:
    base = ""
    layers: list[Layer] = []
    for raw in SERIES.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if parts[0] == "base":
            base = parts[1]
        else:
            layers.append(Layer(parts[0], parts[1:]))
    if not base or not layers:
        raise SystemExit(f"{SERIES}: needs a 'base <commit>' line and at least one patch")
    return base, layers


class Scratch:
    """Temporary repository that borrows this repository's objects (alternates)."""

    def __init__(self) -> None:
        self.dir = Path(tempfile.mkdtemp(prefix="fork-patches-"))
        git(["init", "-q", str(self.dir)], REPO_ROOT)
        common = Path(git(["rev-parse", "--git-common-dir"], REPO_ROOT))
        if not common.is_absolute():
            common = (REPO_ROOT / common).resolve()
        alt = self.dir / ".git" / "objects" / "info" / "alternates"
        alt.write_bytes(((common / "objects").as_posix() + "\n").encode("utf-8"))
        self.env = dict(os.environ, GIT_INDEX_FILE=str(self.dir / ".git" / "index"))

    def git(self, args: list[str], capture: bool = True, check: bool = True) -> str:
        return git(args, self.dir, self.env, capture, check)

    def has(self, obj: str) -> bool:
        return subprocess.run(["git", "cat-file", "-e", obj + "^{commit}"], cwd=self.dir,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0

    def close(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)


def base_tree(s: Scratch, base: str) -> str:
    if not s.has(base):
        url = os.environ.get("LLAMA_UPSTREAM_REPO", DEFAULT_UPSTREAM)
        print(f"[*] fetching upstream {base[:12]} from {url}", file=sys.stderr)
        # without the borrowed objects: a shallow history there would confuse the negotiation
        alt = s.dir / ".git" / "objects" / "info" / "alternates"
        saved = alt.read_bytes()
        alt.unlink()
        try:
            s.git(["fetch", "-q", "--depth=1", "--no-tags", url, base], capture=False)
        finally:
            alt.write_bytes(saved)
    return s.git(["rev-parse", base + "^{tree}"])


def build(s: Scratch, base: str, layers: list[Layer], upto: str | None = None,
          only_fixed: bool = False) -> list[tuple[str, str]]:
    """Apply the layers on the base tree; returns (layer name, tree) after each one."""
    trees = [("base " + base[:12], base_tree(s, base))]
    s.git(["read-tree", trees[0][1]])
    for layer in layers:
        if only_fixed and layer.areas:
            break
        patch = REPO_ROOT / layer.path
        if not patch.exists():
            raise SystemExit(f"missing patch: {layer.path}")
        res = subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--cached",
                              "--whitespace=nowarn", str(patch)], cwd=s.dir, env=s.env,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode != 0:
            raise SystemExit(f"{layer.path} does not apply:\n{res.stderr.decode('utf-8', 'replace')}")
        trees.append((layer.name, s.git(["write-tree"])))
        if upto and layer.name == Path(upto).name:
            break
    return trees


TREE_OVERRIDE: str | None = None


def target_tree(rev: str) -> str:
    if TREE_OVERRIDE:
        return git(["rev-parse", TREE_OVERRIDE + "^{tree}"], REPO_ROOT)
    return git(["rev-parse", f"{rev}:{SOURCE_DIR}"], REPO_ROOT)


def cmd_check(args: argparse.Namespace) -> int:
    base, layers = read_series()
    s = Scratch()
    try:
        trees = build(s, base, layers)
        want = target_tree(args.rev)
        label = TREE_OVERRIDE or f"{args.rev}:{SOURCE_DIR}"
        got = trees[-1][1]
        if got != want:
            print(f"[FAIL] upstream + patches = {got}, {label} = {want}")
            out = s.git(["diff", "--stat=160", got, want])
            print("\n".join(out.splitlines()[-40:]))
            return 1
        print(f"[OK] upstream {base[:12]} + {len(layers)} patches = {label} ({want})")
        return 0
    finally:
        s.close()


def cmd_trees(args: argparse.Namespace) -> int:
    base, layers = read_series()
    s = Scratch()
    try:
        for name, tree in build(s, base, layers, upto=args.upto):
            print(f"{tree}  {name}")
        return 0
    finally:
        s.close()


def cmd_apply(args: argparse.Namespace) -> int:
    base, layers = read_series()
    out = Path(args.dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    s = Scratch()
    try:
        trees = build(s, base, layers, upto=args.upto)
        s.git(["--work-tree", str(out), "checkout-index", "-a", "-f"], capture=False)
        print(f"[OK] {trees[-1][0]}: tree {trees[-1][1]} written to {out}")
        return 0
    finally:
        s.close()


def cmd_export(args: argparse.Namespace) -> int:
    base, layers = read_series()
    own = [l for l in layers if l.areas]
    if not own or layers[-len(own):] != own:
        raise SystemExit("series: the patches with an area must come last")
    s = Scratch()
    try:
        prev = build(s, base, layers, only_fixed=True)[-1][1]
        want = target_tree(args.rev)
        earlier: list[str] = []  # each file goes to the first area that holds it
        for layer in own:
            spec = ["."] if layer.areas == ["*"] else list(layer.areas)
            spec += [f":(exclude){a}" for a in earlier]
            earlier += [a for a in layer.areas if a != "*"]
            res = subprocess.run(["git", "-c", "core.autocrlf=false", "diff", *DIFF_OPTS, prev, want,
                                  "--", *spec], cwd=s.dir, env=s.env, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE)
            if res.returncode != 0:
                raise SystemExit(f"git diff failed: {res.stderr.decode('utf-8', 'replace')}")
            dst = REPO_ROOT / layer.path
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(res.stdout)  # raw bytes: the patch must stay exact
            n = res.stdout.count(b"\ndiff --git ") + res.stdout.startswith(b"diff --git ")
            print(f"[*] {layer.path}: {n} files, {len(res.stdout)} bytes")
    finally:
        s.close()
    return cmd_check(args)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rev", default="HEAD", help="commit whose llama.cpp/ tree is compared or exported")
    ap.add_argument("--tree", help="compare or export this tree (hash) instead of <rev>:llama.cpp")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    sub.add_parser("export")
    p = sub.add_parser("apply")
    p.add_argument("dir")
    p.add_argument("--upto")
    p = sub.add_parser("trees")
    p.add_argument("--upto")
    args = ap.parse_args()
    global TREE_OVERRIDE
    TREE_OVERRIDE = args.tree
    return {"check": cmd_check, "export": cmd_export, "apply": cmd_apply, "trees": cmd_trees}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
