"""Behavior-contract tests for playbox-terminal and certified RL trajectory export."""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_plugin_pkg():
    """Load the plugin package in isolation without requiring a full Hermes install."""
    if "agent.terminal_env_provider" not in sys.modules:
        agent_mod = types.ModuleType("agent")
        prov_mod = types.ModuleType("agent.terminal_env_provider")
        tools_mod = types.ModuleType("tools")
        envs_mod = types.ModuleType("tools.environments")
        base_mod = types.ModuleType("tools.environments.base")

        class BaseEnvironment:
            def __init__(self, cwd="", timeout=120):
                self.cwd = cwd
                self.timeout = timeout

        class TerminalEnvironmentProvider:
            pass

        base_mod.BaseEnvironment = BaseEnvironment
        prov_mod.TerminalEnvironmentProvider = TerminalEnvironmentProvider
        sys.modules["agent"] = agent_mod
        sys.modules["agent.terminal_env_provider"] = prov_mod
        sys.modules["tools"] = tools_mod
        sys.modules["tools.environments"] = envs_mod
        sys.modules["tools.environments.base"] = base_mod

    pkg_name = "playbox_terminal_pkg"
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_classify_sync_mode_readonly_vs_mutating():
    mod = _load_plugin_pkg()
    assert mod.classify_sync_mode("git status && rg foo src/", keep=True) == "none"
    assert mod.classify_sync_mode("cat README.md | head -n 20", keep=True) == "none"
    assert mod.classify_sync_mode("sed -i 's/a/b/' foo.py", keep=True) == "delta"
    assert mod.classify_sync_mode("echo hi > out.txt", keep=True) == "delta"
    assert mod.classify_sync_mode("pytest -q", keep=True) == "delta"
    assert mod.classify_sync_mode("cat foo", stdin_data="payload", keep=True) == "delta"
    assert mod.classify_sync_mode("ls", keep=False) == "full"


def test_with_stdin_preserves_trailing_newline_and_binary_safe_no_newline():
    mod = _load_plugin_pkg()
    s1 = mod.with_stdin("cat > a.txt", "hello\n")
    assert "<<'__PBX_STDIN__'" in s1
    s2 = mod.with_stdin("cat > a.txt", "hello")
    assert "base64 -d" in s2


def test_strip_tests_and_block_harness_hooks_and_git_leaks():
    mod = _load_plugin_pkg()
    patch = (
        "diff --git a/src/app.py b/src/app.py\n"
        "--- a/src/app.py\n+++ b/src/app.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
        "diff --git a/tests/test_app.py b/tests/test_app.py\n"
        "--- a/tests/test_app.py\n+++ b/tests/test_app.py\n@@ -1 +1 @@\n-assert False\n+assert True\n"
    )
    san = mod.trajectory_export.strip_tests_from_patch_v3(patch)
    assert san.clean_source_patch is True
    assert san.stripped_test_files == ("tests/test_app.py",)
    assert "src/app.py" in san.sanitized_patch
    assert "tests/test_app.py" not in san.sanitized_patch

    tamper_patch = (
        "diff --git a/src/app.py b/src/app.py\n+x = 2\n"
        "diff --git a/conftest.py b/conftest.py\n+def pytest_collection_modifyitems(): pass\n"
    )
    san2 = mod.trajectory_export.strip_tests_from_patch_v3(tamper_patch)
    assert san2.clean_source_patch is False
    assert san2.blocked_harness_hooks == ("conftest.py",)

    git_leak_patch = "diff --git a/.git/HEAD b/.git/HEAD\n+ref: refs/heads/future\n"
    san3 = mod.trajectory_export.strip_tests_from_patch_v3(git_leak_patch)
    assert san3.clean_source_patch is False
    assert san3.blocked_git_paths == (".git/HEAD",)


def test_export_certified_trajectory_roundtrip(tmp_path: Path):
    mod = _load_plugin_pkg()
    final_p = tmp_path / "run1.final.json"
    stats_p = tmp_path / "run1.jsonl"
    final_p.write_text(
        json.dumps(
            {
                "keep": True,
                "runner": "openshell",
                "policy_digest": "abc123",
                "patch": "diff --git a/src/fix.py b/src/fix.py\n+ok = True\n",
                "patch_truncated": False,
            }
        ),
        encoding="utf-8",
    )
    stats_p.write_text(json.dumps({"sync": "delta", "rc": 0}) + "\n", encoding="utf-8")
    rec = mod.trajectory_export.export_certified_trajectory(final_json_path=str(final_p), task_id="demo-1")
    assert rec["admitted"] is True
    assert rec["command_count"] == 1
    assert rec["task_id"] == "demo-1"
    assert rec["schema"] == "playbox.certified_rl_trajectory.v1"


def test_register_wires_terminal_provider_and_cli_command():
    mod = _load_plugin_pkg()
    calls: dict[str, list] = {"providers": [], "cli": []}

    class DummyCtx:
        def register_terminal_environment_provider(self, prov):
            calls["providers"].append(prov)

        def register_cli_command(self, name, **kw):
            calls["cli"].append((name, kw))

    mod.register(DummyCtx())
    assert len(calls["providers"]) == 1
    assert calls["providers"][0].name == "playbox"
    assert len(calls["cli"]) == 1
    assert calls["cli"][0][0] == "playbox-export"
