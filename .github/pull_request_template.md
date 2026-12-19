## Problem

<!-- What is broken, missing, or unclear? Link the related issue/discussion if there is one. -->

## Changes

<!-- What does this PR change, and why this approach? Keep the PR to one topic. -->

## Tests

<!-- Exact commands you ran and their outcome. If something was not run, say so. -->

- [ ] `python3 scripts/preflight_release_check.py --strict --run-cpp-tests` passes (0 errors, 0 warnings; commit changes first or pass `--allow-dirty` while iterating locally), **or** the PR description states what was run instead and why
- [ ] Targeted tests for the changed area were run (list them above)

## Claims / benchmark impact

<!-- Delete this section if not applicable. -->

- [ ] No benchmark numbers, model presets, checksums, or performance/quality claims are affected
- [ ] Claims/benchmarks are affected, and the docs, benchmark JSON, and `release_manifest.json` were updated consistently in this PR

## Checklist

- [ ] One topic only; no unrelated refactors or version/tag bumps
- [ ] New downloads/presets/binaries are pinned (exact commit or 40-char revision SHA) and carry a verified SHA-256; no floating revisions
- [ ] If `speculative/cpp/rc_*.h` or `patches/` changed, duplicated headers are still byte-identical
- [ ] Documentation updated where behaviour, commands, or figures changed
- [ ] No secrets, private paths, or personal data in code, logs, or benchmark results
