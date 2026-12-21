# Security Policy

## Reporting a vulnerability

Please report suspected vulnerabilities **privately**. Do **not** open a
public issue, discussion, or pull request for a security problem, and do not
include exploit details in public channels before a fix is available.

Use GitHub's private vulnerability reporting for this repository:
**Security tab → "Report a vulnerability"**
(<https://github.com/synchopate/llama-modchip/security/advisories/new>).
This opens a private draft security advisory visible only to you and the
maintainer.

There is no separate security e-mail address for this project; the GitHub
advisory channel above is the way to reach the maintainer privately.

## What to include

A useful report contains:

- the affected version or commit (`git rev-parse HEAD`, or the release tag)
  and how you installed it (prebuilt binary, build from source, platform
  launcher);
- platform and build type (OS, CPU/ISA tier, GPU if relevant) and the model
  preset or GGUF involved, if any;
- a minimal reproduction: exact commands, configuration (for example gateway
  bind address and whether an API key was set), and observed vs. expected
  behaviour;
- the impact you believe it has (what an attacker gains, and what access or
  preconditions they need first);
- relevant logs, with secrets, tokens, and private paths redacted;
- whether the issue is already public anywhere, and whether you would like
  credit in the advisory/release notes.

A proof of concept helps, but please keep it minimal and do not test against
systems or data that are not yours.

## Supported versions

This project is maintained by a single developer and releases frequently.
Security fixes are made on `main` and shipped in the next release; only the
**latest release** is supported. Older releases do not receive backported
security fixes. Please upgrade before reporting, and check whether the
problem still reproduces on the latest release or current `main`.

## Scope

In scope: code and artifacts shipped by this repository, including:

- the installer and CLI (`install.sh`, `modchip`) and the start scripts they
  generate;
- the SSE gateway (`gateway/`) and its authentication, path allow-list, and
  tool-call parsing;
- handling of untrusted input such as third-party GGUF files (metadata
  parsing, profiling, generated launch commands);
- the llama.cpp patch (`patches/`), platform launchers (`windows/`,
  `apple-silicon/`, `fedora/`, `systemd/`), and release artifacts and their
  published SHA-256 checksums.

Out of scope:

- vulnerabilities in upstream llama.cpp/ggml or in third-party model weights
  themselves. Please report those to the respective upstream project. If
  llama-modchip's integration *exposes or worsens* an upstream issue, that
  integration problem is in scope here;
- model output content, including the documented opt-in "abliterated"
  presets;
- issues that require an already-compromised host, physical access, or
  running attacker-supplied code outside the paths above;
- volumetric denial of service against a self-hosted instance.

If you are unsure whether something is in scope, report it privately anyway
and it will be triaged.

## What to expect

This is a single-maintainer project, so responses are **best effort**: there
is no guaranteed acknowledgement or fix timeline. Reports are read and
acknowledged as soon as practical, normally within a few days, but travel,
work, and release work can make it longer. A lack of immediate reply does not
mean the report was ignored.

Please allow reasonable time for a fix to be prepared and released before any
public disclosure, and coordinate the disclosure timing through the advisory
thread. Fixes are announced in the release notes (and a GitHub security
advisory where appropriate), with credit to the reporter if they wish.

## Repository history

Prior to `v4.2.0`, git history underwent a one-time hygiene cleanup to redact local lab filesystem paths and hostnames that had appeared in early benchmark logs and commit metadata. No source code, benchmarks, or release artifacts were hidden, and from `v4.2.0` onward repository history is strictly append-only with pinned release tags and CI preflight checks on every push.
