# Patch layers of the `llama.cpp/` tree

The engine is built from the plain-file [`llama.cpp/`](../../llama.cpp/) tree. The same tree is also kept here
as layers, so that each part can be updated on its own:

| Order | Patch | What it is |
| :--- | :--- | :--- |
| base | `ggml-org/llama.cpp @ 0e66caddc` (`b13449`) | the upstream commit llama-modchip's patch applies to |
| 1 | [`../llama-modchip-v4.2.0.patch`](../llama-modchip-v4.2.0.patch) | llama-modchip v4.2.0, byte-identical to its release (`patch_sha256` in `release_manifest.json`) |
| 2 | [`../modchip-rpc-cluster.patch`](../modchip-rpc-cluster.patch) | llama-modchip's multi-node RPC cluster patch, byte-identical |
| 3 | [`0000-upstream-d106dbe7.patch`](0000-upstream-d106dbe7.patch) | upstream `0e66caddc` -> `d106dbe71` (`b13564`), merged with llama-modchip |
| 4 | [`0001-cpu-kernels.patch`](0001-cpu-kernels.patch) | this fork: `ggml/src/ggml-cpu/` (AVX2/AVX-VNNI kernels, int8 flash attention, GatedDeltaNet, SF1Bit LUT, ...) |
| 5 | [`0002-ggml-types.patch`](0002-ggml-types.patch) | this fork: the rest of `ggml/` (`iq*_k`/`iq*_ks` types, quantization, `ggml.c`) |
| 6 | [`0003-model-graph.patch`](0003-model-graph.patch) | this fork: `src/`, `include/` (`qwen4exp` graph, KV/memory, PLE direct reads, MTP drafts) |
| 7 | [`0004-server-common-tools.patch`](0004-server-common-tools.patch) | this fork: `tools/`, `common/` (server re-read fix, speculative/sampling, imatrix, quantize) |
| 8 | [`0005-tests-misc.patch`](0005-tests-misc.patch) | this fork: everything else (tests) |

The order and the areas are in [`series`](series). `.gitattributes` keeps every file under `patches/` byte for byte
(no end-of-line conversion).

## Commands

```bash
python3 scripts/fork_patches.py check            # upstream + patches == HEAD:llama.cpp (fetches the base commit)
python3 scripts/fork_patches.py export           # rewrite layers 4-8 from HEAD:llama.cpp, then check
python3 scripts/fork_patches.py apply DIR --upto 0000-upstream-d106dbe7.patch   # write a layer's tree into DIR
python3 scripts/fork_patches.py trees            # tree hash after each layer
```

`LLAMA_UPSTREAM_REPO` points the fetch at a local clone instead of GitHub. `MODCHIP_CHECK_PATCH_LAYERS=1` makes
`scripts/preflight_release_check.py` run the full `check`.

## Updating

- **New llama-modchip release:** put its patch files in `patches/` unchanged (the old ones go to `patches/archive/`),
  set `base` in `series` to the upstream commit it applies to, and update `patch_file` / `patch_sha256` in
  `release_manifest.json`. Rebuild the `0000` layer: merge upstream `base` -> our pin with the new modchip tree
  (`git merge-tree --merge-base=<base> <pin> <base+modchip>`), resolve, and save the diff from `base+modchip` to the
  result. Then re-apply this fork's patches on top with `git apply -3`, resolve the conflicts (only the places where
  modchip and this fork touch the same code), build, validate, commit the tree in `llama.cpp/`, run `export` and `check`.
- **New upstream pin:** the same, without the first step: rebuild only the `0000` layer, then re-apply this fork's
  patches.
- **A change of this fork:** change `llama.cpp/` as usual, commit, run `export` (the area patches are generated, never
  edited by hand).
