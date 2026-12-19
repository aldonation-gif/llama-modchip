# Contributing to llama-modchip

Thanks for your interest. This is a single-maintainer project: contributions
are welcome, reviews are best effort, and small, well-scoped changes get
reviewed fastest. There is no guaranteed response or merge timeline.

## Where things go

- **Questions and ideas** — use
  [GitHub Discussions](https://github.com/synchopate/llama-modchip/discussions),
  and check the [FAQ](FAQ.md) first.
- **Bugs** — open an issue with the bug report template. Include your
  version/commit, platform and build type, model preset, the exact command,
  and the error output.
- **Benchmark results** — open an issue with the CPU benchmark submission
  template and paste the full `./modchip bench` or
  `scripts/check_cpu_readiness.py` output. Leaderboard entries come from
  those submissions, so complete hardware/RAM details matter.
- **Security problems** — do not open a public issue; follow
  [SECURITY.md](SECURITY.md).

For anything large (new platform, new model family, changes to the patch or
the gateway's behaviour), please start a
[GitHub Discussion](https://github.com/synchopate/llama-modchip/discussions)
first (blank issues are disabled in favor of templates and Discussions) so
the approach can be agreed before you invest in the code.

## Pull requests

- Keep each PR to **one topic** and as small as the change allows. Split
  unrelated fixes, refactors, and documentation updates into separate PRs.
- Explain the problem, what you changed, and how you tested it (the PR
  template asks for exactly this).
- If your change affects benchmark numbers, model presets, checksums, or any
  performance/quality claim, say so explicitly in the PR and update the
  affected documents and `release_manifest.json` in the same PR — numbers in
  the docs are reconciled against the benchmark JSON by the preflight gate.
- If you touch `speculative/cpp/rc_*.h` or the patch in `patches/`, keep the
  duplicated headers byte-identical between the two; the preflight gate
  checks this.
- Release mechanics (manifest, version bumps, tagging) follow
  [docs/RELEASE_PROCEDURE.md](docs/RELEASE_PROCEDURE.md) and are normally
  done by the maintainer; a normal PR should not bump versions or tags.

## Checks to run before opening a PR

CI runs the release preflight gate on every pull request. Run the same gate
locally first (commit your changes beforehand, or pass `--allow-dirty` while
iterating locally, because Gate 12 checks for a clean working tree):

```bash
python3 scripts/preflight_release_check.py --strict --run-cpp-tests
```

It checks, among other things, version/checksum parity, pinned revisions,
header sync, benchmark JSON ↔ documentation reconciliation, broken relative
links, shell/Python syntax, the Python unit tests, and the C++ sanitizer
tests. It needs `g++`, `numpy`, and `poppler-utils` (`pdftotext`) available,
as in CI. The gate must pass with 0 errors and 0 warnings.

If you cannot run the full gate (for example on Windows or macOS), run the
targeted tests for the area you changed and state in the PR exactly what you
did and did not run. "Not run" is fine; silence is not.

## Conventions used in this repository

- **Pin everything.** Upstream llama.cpp is pinned to an exact commit,
  Hugging Face model presets pin an immutable 40-character revision SHA
  (floating revisions such as `main` are not accepted), and downloadable
  artifacts carry a SHA-256 that is verified before use. New presets,
  binaries, or downloads must follow the same rule.
- **Keep the sync surfaces consistent.** Version strings, checksums, preset
  names, and benchmark figures appear in several places (README,
  RELEASE_NOTES, ARCHITECTURE, FAQ, manifest, templates). If you change one,
  change them all — the preflight gate catches most mismatches.
- Match the style of the file you are editing; there is no separate
  formatter/linter configuration in the repository.

## Licensing

The project is licensed under Apache-2.0 (see [LICENSE](LICENSE)). By
contributing, you agree that your contributions are licensed under the same
terms.

## Conduct

Be respectful and constructive in issues, discussions, and reviews; critique
code and claims, not people. The maintainer may edit, close, or remove
contributions that are abusive or off-topic.
