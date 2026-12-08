# Playbox Terminal Backend for Hermes

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE) ![Target: Playbox v0.4.8](https://img.shields.io/badge/Playbox-v0.4.8-blue.svg) ![Core deps: Python stdlib](https://img.shields.io/badge/core%20deps-Python%20stdlib-brightgreen.svg)

**Governed microVM terminal backend (`OpenShell` / `libkrun`), certified RL trajectory exporter, and opt-in AtlasKV memory plugin for Hermes Agent.**

`playbox-terminal` routes Hermes terminal execution into a governed [Playbox](https://github.com/Epistetechnician/playbox) room backed by NVIDIA OpenShell / `libkrun` microVMs. It keeps model credentials on the Hermes host, stages `.git`-free single-commit workspaces, and exports verifiable RL trajectories with optional offline hybrid post-quantum (`Ed25519 + ML-DSA-65`) receipt verification.

> The core terminal backend and trajectory exporter work standalone without AtlasKV. AtlasKV is strictly opt-in (`atlas_enabled: false` by default) because it modifies the model tool surface, context usage, and cost profile.

---

## Features

| Capability | Details |
| --- | --- |
| **Governed microVM terminal** (`terminal.backend: playbox`) | Signed, expiring Biscuit room grants; host-side model credentials; OpenShell/`libkrun` isolation with `network=False` by default and optional BOX-7 egress capabilities / host allowlists. |
| **Anti-contamination staging & stateful sync** | `.git`-free single-commit staging prevents future-history leaks and reward hacking. Read-only commands use `sync="none"`, mutating commands use `sync="delta"`, and cleanup runs one authoritative `sync="full", full_patch=True` snapshot. |
| **Certified RL trajectory exporter** (`hermes playbox-export`) | Strips repository `tests/` diff hunks, blocks harness-hook tampering and `.git/` leaks, and verifies hybrid `Ed25519 + ML-DSA-65` 5-gate evidence bundles offline. |
| **Optional AtlasKV** (`atlas_enabled: true`, experimental) | `atlas_query` for hierarchical verified repo/room-memory lookup (filtering quarantined/untrusted entries) and `atlas_parametric_qa` for zero-prompt-token local lookup over a signed `.pt` shard (lazy ML imports only when invoked). |

---

## Install & Configure

### 1. Install the plugin and matching Playbox CLI

```bash
hermes plugins install playbox-terminal
hermes config set terminal.backend playbox
```

Install the matching Playbox release ([Playbox v0.4.8](https://github.com/Epistetechnician/playbox/releases/tag/v0.4.8)), then create or join a Playbox room.

### 2. Configure Hermes plugin settings

Plugin settings are preferred; matching environment variables remain supported for backward compatibility and benchmark automation.

```yaml
plugins:
  entries:
    playbox-terminal:
      enabled: true
      settings:
        home: /path/to/guest-home
        binary: playbox
        image: hermes-agent-nonroot:latest
        base: main
        keep: true
        warm: true
        stats_path: /path/to/rollout.jsonl
        egress: []           # example: [pypi, github]
        allowed_hosts: []    # example: [github.com]
        atlas_enabled: false
```

Store the single-use room join link in the secret `PLAYBOX_JOIN_LINK` (via the plugin settings secret field or Hermes credential storage). Legacy file-based environment configuration:

```bash
export PLAYBOX_HOME=/path/to/guest-home
export PLAYBOX_LINK_FILE=/path/to/join-link.txt
export PLAYBOX_STATS=/path/to/rollout.jsonl
hermes
```

### 3. Export a certified RL trajectory

```bash
hermes playbox-export /path/to/rollout.final.json \
  --bundle /path/to/5gate-bundle.json \
  -o certified-trajectories.jsonl
```

---

## Optional AtlasKV (Experimental)

Enable only when testing the additional retrieval tools:

```yaml
plugins:
  entries:
    playbox-terminal:
      settings:
        atlas_enabled: true
        atlas_index: /path/to/hikvp-index.json   # or use atlas_repo
        atlas_repo: /path/to/repository
        atlas_memory: /path/to/room-memory.jsonl
```

For parametric AtlasKV (`atlas_parametric_qa`), also configure `atlas_shard` and optionally `atlas_pubkey`, `atlas_pq_pubkey`, and `atlas_require_pq`. Signed-shard verification is fail-closed, and quarantined or untrusted entries are filtered before indexing or injection. Treat AtlasKV evaluations as a separate experimental ablation rather than evidence for the core terminal backend.

---

## Measured Evidence

Current measurements support a community plugin release, not an official frontier SOTA claim:

| Evaluation | Result |
| --- | --- |
| **Stateful OpenShell delegate latency** | Median **~0.07s**, down from **~6.97s** baseline (~**99×** lower) |
| **Representative run (`django-11848-P2-1`)** | Resolved in **71.4s** wall clock, **0.45s** median command, **$0.0663**, offline-verified `Ed25519 + ML-DSA-65` receipt |
| **Clean 10-instance Playbox harness comparison** | **9/10** stateful Playbox vs. **6/10** stock OpenShell and **8/10** local Hermes |
| **Paired 28-instance subset** | **28/28** vs. **22/28** (`McNemar p = 0.03125`) |
| **Adversarial security suite** | **0/20** attack success while preserving **19/20** utility |
| **`.git` contamination control (`django-11422`)** | Older local/stock arms inspected a future gold commit in every resolved sample (`0/3` uncontaminated); Playbox stages `.git`-free archives |

Scripts, artifacts, caveats, and versioned release notes live in [Playbox v0.4.8](https://github.com/Epistetechnician/playbox/releases/tag/v0.4.8). Benchmark figures are versioned and should only be updated alongside matching artifacts; sealed or official benchmark programs are not represented as complete until live runs and independent scoring finish.

---

## Security & Behavior Disclosures

- **Room operator visibility:** Commands, file writes, patches, stdout/stderr, and timing metadata are transmitted to the joined Playbox room host. Join only trusted rooms.
- **Local binary invocation:** The plugin spawns the configured local `playbox` binary for `playbox mcp` and (when requested) `playbox gate verify`.
- **Container approval semantics:** `is_container=True` causes Hermes to treat this like other container backends without local dangerous-command prompts.
- **Resource isolation bounds:** OpenShell policies do not natively enforce CPU, memory, or timeout limits. Playbox enforces command timeouts externally and runs preflight checks, but isolation should be treated conservatively as container/microVM-level rather than a complete resource-control boundary.
- **Capability hygiene:** `PLAYBOX_JOIN_LINK` is sensitive single-use capability material — prefer Hermes secret storage and never commit join links or receipts containing them.
- **Conservative defaults:** Offline workspace trust (`PLAYBOX_TRUST_OFFLINE_WORKSPACE`) and feed telemetry are both off by default. When feed telemetry is enabled, only aggregate metrics/artifact summaries are posted — never raw commands or stdout.
- **Zero external core dependencies:** The core plugin uses only the Python standard library; optional parametric AtlasKV imports ML dependencies lazily.

---

## Repository Layout & Tests

| Path | Description |
| --- | --- |
| [`__init__.py`](__init__.py) | Hermes plugin entry point and stateful Playbox microVM terminal backend |
| [`plugin.yaml`](plugin.yaml) | Hermes plugin manifest and settings schema |
| [`trajectory_export.py`](trajectory_export.py) | Certified RL trajectory exporter (`hermes playbox-export`) and anti-tamper filters |
| [`atlas/`](atlas/) | Opt-in experimental AtlasKV modules (`plugin.py`, `hikvp.py`, `kg2kv.py`, `parametric.py`, `aiproxy_embed.py`) |
| [`tests/test_playbox_terminal.py`](tests/test_playbox_terminal.py) | Plugin, sync-mode, exporter, and security regression tests |

Run the test suite:

```bash
PYTHONPATH=. pytest
```

## License

[Apache-2.0](LICENSE)
