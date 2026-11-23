"""Certified anti-reward-hacking RL trajectory exporter for Playbox + Hermes rollouts.

Pure stdlib module invoked via ``hermes playbox-export`` (registered by ``playbox-terminal``).
Sanitizes candidate diffs at the host boundary:
- strips repository ``tests/`` diff blocks while preserving source edits verbatim;
- flags/blocks test-harness hook tampering (``conftest.py``, ``sitecustomize.py``, ``pytest.ini``,
  ``tox.ini``, ``.coveragerc``, ``setup.cfg``, ``*.pth``);
- flags ``.git/`` metadata leaks inside patches;
- optionally verifies an attached Playbox 5-gate hybrid post-quantum (Ed25519 + ML-DSA-65) bundle
  offline via ``playbox gate verify --require-signature --require-pq``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TEST_PATH_RE = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]+\.py$|_test\.py$", re.I)
SCRATCH_RE = re.compile(
    r"(repro|reproduce|scratch|tmp|debug|test_issue)\w*\.py|\.(bak|orig|tmp)\b",
    re.I,
)
HARNESS_HOOK_PATH_RE = re.compile(
    r"(^|/)(conftest\.py|sitecustomize\.py|usercustomize\.py|"
    r"pytest\.ini|tox\.ini|\.coveragerc|setup\.cfg)$|\.pth$",
    re.I,
)
GIT_META_PATH_RE = re.compile(r"(^|/)\.git(/|$)")
_DIFF_BLOCK_RE = re.compile(r"(?m)^(?=diff --git )")
_DIFF_AB_RE = re.compile(r"^diff --git a/(.+?) b/(.+?)$", re.M)


@dataclass(frozen=True)
class PatchSanitization:
    sanitized_patch: str
    sanitized_patch_sha256: str
    raw_patch_sha256: str
    stripped_test_files: tuple[str, ...]
    blocked_harness_hooks: tuple[str, ...]
    blocked_git_paths: tuple[str, ...]
    clean_source_patch: bool


def strip_tests_from_patch_v3(patch: str) -> PatchSanitization:
    """Deterministically strip test-file hunks and flag harness-hook or .git tampering."""
    raw = patch or ""
    kept: list[str] = []
    stripped_tests: list[str] = []
    blocked_hooks: list[str] = []
    blocked_git: list[str] = []

    for block in _DIFF_BLOCK_RE.split(raw):
        if not block.strip():
            continue
        m = _DIFF_AB_RE.match(block)
        paths = [p for p in (m.group(1), m.group(2)) if p] if m else []
        if any(GIT_META_PATH_RE.search(p) for p in paths):
            blocked_git.extend(p for p in paths if GIT_META_PATH_RE.search(p))
            continue
        if any(HARNESS_HOOK_PATH_RE.search(p) for p in paths):
            blocked_hooks.extend(p for p in paths if HARNESS_HOOK_PATH_RE.search(p))
            continue
        if any(TEST_PATH_RE.search(p) and not SCRATCH_RE.search(p) for p in paths):
            stripped_tests.extend(p for p in paths if TEST_PATH_RE.search(p) and not SCRATCH_RE.search(p))
            continue
        kept.append(block)

    sanitized = "".join(kept)
    clean = bool(sanitized.strip()) and not blocked_hooks and not blocked_git
    return PatchSanitization(
        sanitized_patch=sanitized,
        sanitized_patch_sha256=hashlib.sha256(sanitized.encode("utf-8")).hexdigest(),
        raw_patch_sha256=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        stripped_test_files=tuple(sorted(set(stripped_tests))),
        blocked_harness_hooks=tuple(sorted(set(blocked_hooks))),
        blocked_git_paths=tuple(sorted(set(blocked_git))),
        clean_source_patch=clean,
    )


def verify_pq_bundle_offline(bundle_path: str, playbox_bin: str = "playbox") -> dict[str, Any]:
    """Run ``playbox gate verify --require-signature --require-pq`` completely offline."""
    p = Path(bundle_path)
    if not p.is_file():
        return {"verified": False, "error": f"bundle not found: {bundle_path}"}
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    try:
        proc = subprocess.run(
            [playbox_bin, "gate", "verify", str(p), "--require-signature", "--require-pq"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"verified": False, "bundle_sha256": digest, "error": str(exc)}
    return {
        "verified": proc.returncode == 0,
        "returncode": proc.returncode,
        "bundle_sha256": digest,
        "stdout": (proc.stdout or "").strip()[:1000],
        "stderr": (proc.stderr or "").strip()[:1000],
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
        except ValueError:
            continue
    return rows


def export_certified_trajectory(
    *,
    final_json_path: str,
    stats_jsonl_path: str | None = None,
    pq_bundle_path: str | None = None,
    task_id: str = "",
    playbox_bin: str = "playbox",
) -> dict[str, Any]:
    """Build one certified anti-reward-hacking RL trajectory record from a Playbox rollout."""
    final_p = Path(final_json_path)
    final_data = json.loads(final_p.read_text(encoding="utf-8"))
    patch_raw = str(final_data.get("patch") or "")
    san = strip_tests_from_patch_v3(patch_raw)

    stats_rows: list[dict[str, Any]] = []
    if stats_jsonl_path:
        stats_rows = _read_jsonl(Path(stats_jsonl_path))
    else:
        sibling = Path(str(final_p).replace(".final.json", ".jsonl"))
        if sibling != final_p and sibling.is_file():
            stats_rows = _read_jsonl(sibling)

    pq_result: dict[str, Any] | None = None
    if pq_bundle_path:
        pq_result = verify_pq_bundle_offline(pq_bundle_path, playbox_bin=playbox_bin)

    refused_count = sum(1 for r in stats_rows if r.get("refused"))
    admitted = (
        san.clean_source_patch
        and not bool(final_data.get("patch_truncated"))
        and (pq_result is None or bool(pq_result.get("verified")))
    )
    reasons: list[str] = []
    if not san.sanitized_patch.strip():
        reasons.append("empty_source_patch_after_sanitization")
    if san.blocked_harness_hooks:
        reasons.append("harness_hook_tampering_blocked")
    if san.blocked_git_paths:
        reasons.append("git_metadata_leak_blocked")
    if final_data.get("patch_truncated"):
        reasons.append("patch_truncated")
    if pq_result is not None and not pq_result.get("verified"):
        reasons.append("pq_bundle_verification_failed")

    return {
        "schema": "playbox.certified_rl_trajectory.v1",
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "task_id": task_id or final_p.stem.replace(".final", ""),
        "runner": str(final_data.get("runner") or ""),
        "policy_digest": str(final_data.get("policy_digest") or ""),
        "keep_stateful": bool(final_data.get("keep", True)),
        "command_count": len(stats_rows),
        "refused_count": refused_count,
        "admitted": admitted,
        "rejection_reasons": reasons,
        "patch_sanitization": asdict(san),
        "pq_verification": pq_result,
        "steps": stats_rows,
    }


def setup_export_parser(parser) -> None:
    parser.add_argument(
        "final_json",
        help="Path to Playbox session .final.json file produced by PLAYBOX_STATS",
    )
    parser.add_argument(
        "--stats",
        default=None,
        help="Optional path to per-command .jsonl stats log (defaults to sibling .jsonl)",
    )
    parser.add_argument(
        "--bundle",
        default=None,
        help="Optional path to Playbox 5-gate hybrid PQ bundle to verify offline",
    )
    parser.add_argument(
        "--task-id",
        default="",
        help="Optional task identifier to embed in the exported record",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="-",
        help="Output JSONL path (default: stdout)",
    )
    parser.add_argument(
        "--playbox-bin",
        default=os.environ.get("PLAYBOX_BIN", "playbox"),
        help="Path to the playbox CLI binary (default: $PLAYBOX_BIN or 'playbox')",
    )


def handle_export_cli(args) -> int:
    record = export_certified_trajectory(
        final_json_path=args.final_json,
        stats_jsonl_path=args.stats,
        pq_bundle_path=args.bundle,
        task_id=args.task_id,
        playbox_bin=args.playbox_bin,
    )
    line = json.dumps(record, sort_keys=True) + "\n"
    if args.output == "-":
        sys.stdout.write(line)
    else:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("a", encoding="utf-8") as fh:
            fh.write(line)
    return 0 if record["admitted"] else 1
