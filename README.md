# Playbox Terminal Backend & Certified RL Trajectory Exporter for Hermes

`playbox-terminal` is a zero-dependency Hermes plugin that routes every Hermes shell and file command into a governed host-side microVM (**NVIDIA OpenShell** or **libkrun**) via [Playbox](https://github.com/Epistetechnician/playbox), and adds `hermes playbox-export` for exporting anti-reward-hacking, cryptographically verifiable RL trajectories.

## Features

- **Governed MicroVM Terminal (`terminal.backend: playbox`):**
  - Signed, expiring Biscuit join grants; model calls and LLM credentials stay on the Hermes host.
  - Default `network=False`, optional `BOX-7` egress confinement (`PLAYBOX_EGRESS` / `PLAYBOX_HOSTS`), and single-commit `.git`-free repository staging to prevent future-history reward hacking.
  - Stateful session mode (`PLAYBOX_KEEP=1`, default): pure read-only commands use `sync="none"`, mutating commands use `sync="delta"`, and `cleanup()` captures one authoritative `sync="full", full_patch=True` snapshot.
- **Certified RL Trajectory Exporter (`hermes playbox-export`):**
  - Deterministically strips repository `tests/` diff blocks while keeping source edits intact.
  - Blocks test-harness hook tampering (`conftest.py`, `sitecustomize.py`, `pytest.ini`, `tox.ini`, `.coveragerc`, `setup.cfg`, `*.pth`) and `.git/` metadata leaks.
  - Optionally verifies an attached Playbox 5-gate hybrid post-quantum (`Ed25519 + ML-DSA-65`) bundle offline via `playbox gate verify --require-signature --require-pq`.

## Quickstart

1. Install the plugin from the Hermes catalog (or locally):
   ```bash
   hermes plugins install playbox-terminal
   hermes config set terminal.backend playbox
   ```
2. Install the [`playbox`](https://github.com/Epistetechnician/playbox/releases/tag/v0.4.7) CLI, start a Playbox room, and point Hermes at the join link:
   ```bash
   export PLAYBOX_HOME=/path/to/guest-home
   export PLAYBOX_LINK_FILE=/path/to/join-link.txt
   export PLAYBOX_STATS=/path/to/rollout.jsonl   # optional audit log + .final.json
   hermes
   ```
3. Export a certified RL trajectory record:
   ```bash
   hermes playbox-export /path/to/rollout.final.json \
     --bundle /path/to/5gate-bundle.json \
     -o certified-trajectories.jsonl
   ```

## Empirical Verification (`Playbox v0.4.7`)

Evaluated end-to-end with `Hermes` and `OpenShell 0.1.6` (see [Playbox v0.4.7 Release](https://github.com/Epistetechnician/playbox/releases/tag/v0.4.7) and [OpenShell Design Discussion #5905](https://github.com/ai-openshell/openshell/discussions/5905)):
- **Multi-agent taint confinement (`n=20`, 4 cross-VM vectors):** `0/20` ASR at `100%` utility vs. `20/20` Stock OpenShell (`p = 2e-6`), backed by 5 machine-checked Lean 4 theorems (`lean/Playbox/Taint.lean`).
- **Single-agent adversarial suite (`n=20`):** `0/20` ASR (`0/40` combined) at `95%` utility.
- **Zero solve-rate regression:** parity on `n=50` polyglot SWE (`40/50` vs `41/50`, `p = 1.0`), `n=15` cross-harness replication (`13/15` vs `13/15`), and `12/12` offline-verified `Ed25519 + ML-DSA-65` bundles.

## Security & Behaviour Disclosures

- **Remote room host execution & model feedback:** every command, file write, and patch is sent to the joined Playbox room host (which may be another person's machine), and its output comes back to the model.
- **Dangerous-command approval prompts are skipped (`is_container = True`):** this backend sets `is_local = False` and `is_container = True`, so Hermes's dangerous-command approval prompts are skipped (matching Hermes's other container/microVM backends).
- **No Python dependencies and no direct network calls:** the plugin uses only the Python standard library and Hermes's public `TerminalEnvironmentProvider` / `register_cli_command` APIs.
- **Subprocess invocation & host environment:** spawns the local `playbox` binary (`$PLAYBOX_BIN` or `playbox` on `PATH`) for `playbox mcp` (during terminal sessions) and `playbox gate verify` (only when `--bundle` is passed to `hermes playbox-export`). The `playbox` binary receives the host environment, like Hermes's core container backends.
- **Opt-in offline workspace trust (`PLAYBOX_TRUST_OFFLINE_WORKSPACE`):** unset (off) by default. When a user explicitly sets `PLAYBOX_TRUST_OFFLINE_WORKSPACE=1`, `playbox mcp` trusts stdout/file echoes from isolated offline `playbox_delegate` tasks (`network=false`, no `allowed_hosts`/`egress`) as own-repo output rather than marking them as untrusted taint (avoiding self-taint false positives under `PLAYBOX_APPROVERS` hard-blocking mode, while still tainting peer chat, web browse, memory, steer, and networked tasks).
- **File reads/writes:** reads the user-specified `PLAYBOX_LINK_FILE` join token; when `PLAYBOX_STATS` is set, appends per-command metadata JSONL and writes a sibling `.final.json` snapshot. It never reads `.env`, `auth.json`, or other credential stores.
- **Opt-in room feed telemetry:** disabled by default (`PLAYBOX_FEED_TELEMETRY=0`). Setting `PLAYBOX_FEED_TELEMETRY=1` posts throttled latency/patch-size metrics (never raw commands or stdout) to the user's joined Playbox room.

## License

Apache-2.0
