"""Hermes terminal backend plugin: run every command as a Playbox delegated task, plus certified RL trajectory export.

The Hermes host keeps the model call and every provider credential. The agent inside Hermes only sees a Playbox
`playbox_delegate` tool via a signed, expiring Biscuit join link. Each command runs inside an isolated host-side
microVM (NVIDIA OpenShell or libkrun) with `network=False` by default, optional `BOX-7` egress confinement,
single-commit `.git`-free repository staging, and host-side audit logs / hybrid PQ receipts.

Stateful session mode (`PLAYBOX_KEEP=1`, default):
- Pure read-only commands run with `sync="none"` (no host diff transfer).
- Mutating or unknown commands run with `sync="delta"` (incremental patch capture).
- `export_patch()` / `cleanup()` performs one authoritative `sync="full", full_patch=True` snapshot.

Legacy stateless replay mode (`PLAYBOX_KEEP=0`):
- Every command runs in a fresh workspace and replays recorded edit commands.

Environment variables (read at session startup):
  PLAYBOX_BIN              playbox binary (default: `playbox`)
  PLAYBOX_HOME             guest playbox state directory (required for backend availability)
  PLAYBOX_LINK_FILE        file containing the single-use `playbox_join` link (required)
  PLAYBOX_IMAGE            container/microVM image tag (default: `hermes-agent-nonroot:latest`)
  PLAYBOX_BASE             base ref / snapshot in the host room (default: `main`)
  PLAYBOX_STATS            optional JSONL path for per-command timing/audit log & `.final.json`
  PLAYBOX_WARM             `1` (default) to reuse warm sandbox/room, `0` for cold start
  PLAYBOX_KEEP             `1` (default) for stateful session mode, `0` for legacy replay
  PLAYBOX_EGRESS           optional comma-separated BOX-7 egress targets (e.g. `pypi,github`)
  PLAYBOX_HOSTS            optional comma-separated allowed outbound hosts
  PLAYBOX_FEED_TELEMETRY   `1` to opt in to room `::pbx` metric/artifact summaries (default: `0`)
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import shlex
import subprocess
import sys
import threading
import time
import uuid

try:
    from agent.terminal_env_provider import TerminalEnvironmentProvider
    from tools.environments.base import BaseEnvironment
except ImportError:  # standalone validation / unit tests outside a Hermes checkout
    class TerminalEnvironmentProvider:
        pass

    class BaseEnvironment:
        def __init__(self, cwd="", timeout=120):
            self.cwd = cwd
            self.timeout = timeout

try:
    from . import trajectory_export
    from .trajectory_export import handle_export_cli, setup_export_parser
except ImportError:  # direct module import during standalone validation/tests
    import trajectory_export
    from trajectory_export import handle_export_cli, setup_export_parser

_PLUGIN_CTX = None


def _setting(key: str, env_name: str, default: str = "") -> str:
    if _PLUGIN_CTX is not None:
        try:
            value = _PLUGIN_CTX.get_config(key, None)
            if value not in (None, ""):
                return str(value)
        except Exception as exc:
            logging.getLogger(__name__).debug("plugin setting %s unavailable: %s", key, exc)
    return os.environ.get(env_name, default)


def _bool_setting(key: str, env_name: str, default: bool = False) -> bool:
    raw = _setting(key, env_name, "1" if default else "0").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def _list_setting(key: str, env_name: str) -> list[str]:
    values = _csv_env(env_name)
    if values:
        return values
    if _PLUGIN_CTX is None:
        return []
    try:
        value = _PLUGIN_CTX.get_config(key, [])
    except Exception:
        return []
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    return [x.strip() for x in str(value or "").split(",") if x.strip()]


def _secret_setting(env_name: str) -> str:
    try:
        from agent.secret_scope import get_secret
        return str(get_secret(env_name, "") or "")
    except ImportError:
        return os.environ.get(env_name, "")

SANDBOX_CWD = "/sandbox"
RATE_WAIT_STEP, RATE_WAIT_MAX = 15, 180

_READONLY_CMDS = frozenset({
    "cat", "head", "tail", "ls", "ll", "dir", "find", "rg", "grep", "egrep", "fgrep",
    "wc", "pwd", "which", "type", "file", "stat", "du", "df", "readlink", "realpath",
    "basename", "dirname", "tree", "nl", "od", "hexdump", "xxd", "strings", "md5sum",
    "sha256sum", "sha1sum", "cksum", "diff", "cmp", "comm", "cut", "tr", "uniq",
    "echo", "printf", "true", "false", "test", "[", "env", "printenv", "id", "whoami",
    "uname", "date", "ps", "less", "more", "fold", "fmt", "column", "jq", "awk", "sed",
})
_READONLY_GIT_SUB = frozenset({
    "status", "diff", "log", "show", "rev-parse", "ls-files", "grep", "blame",
    "branch", "tag", "describe", "shortlog", "rev-list", "cat-file", "ls-tree",
})
_SHELL_OPS = {"|", "&&", "||", ";"}
_ENV_ASSIGN_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")


def _is_env_assign(tok: str) -> bool:
    if "=" not in tok or tok.startswith("="):
        return False
    name = tok.split("=", 1)[0]
    return bool(name) and not name[0].isdigit() and all(c in _ENV_ASSIGN_CHARS for c in name)


def _has_unsafe_shell_syntax(cmd: str) -> bool:
    in_sq = False
    in_dq = False
    esc = False
    i = 0
    n = len(cmd)
    while i < n:
        ch = cmd[i]
        if esc:
            esc = False
            i += 1
            continue
        if ch == "\\" and not in_sq:
            esc = True
            i += 1
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            i += 1
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            i += 1
            continue
        if not in_sq:
            if ch == "`" or (ch == "$" and i + 1 < n and cmd[i + 1] == "("):
                return True
        if not in_sq and not in_dq:
            if ch in ("\n", "\r"):
                return True
            if ch == ">":
                if i >= 1 and cmd[i - 1] == "2" and cmd[i : i + 3] == ">&1":
                    i += 3
                    continue
                if i >= 1 and cmd[i - 1] == "2" and cmd[i:].startswith(">/dev/null"):
                    i += len(">/dev/null")
                    continue
                if cmd[i:].startswith(">/dev/null"):
                    i += len(">/dev/null")
                    continue
                return True
            if ch == "<" and i + 1 < n and cmd[i + 1] in ("(", "<"):
                return True
            if ch == "&" and (i + 1 >= n or cmd[i + 1] != "&") and (i == 0 or cmd[i - 1] not in ("&", ">")):
                return True
        i += 1
    return in_sq or in_dq


def classify_sync_mode(command: str, *, stdin_data: str | None = None, keep: bool = True) -> str:
    """Classify a command as ``none`` (pure read-only) or ``delta`` (mutating/unknown)."""
    if not keep:
        return "full"
    if stdin_data:
        return "delta"
    cmd = (command or "").strip()
    if not cmd or _has_unsafe_shell_syntax(cmd):
        return "delta"
    try:
        lex = shlex.shlex(cmd, posix=True, punctuation_chars="|&;<>")
        lex.whitespace_split = True
        tokens = list(lex)
    except ValueError:
        return "delta"
    if not tokens:
        return "delta"

    segments: list[list[str]] = []
    cur: list[str] = []
    for tok in tokens:
        if tok in _SHELL_OPS:
            if cur:
                segments.append(cur)
                cur = []
        elif tok in (">", ">>", "<", "2>", "2>>", "&>", "2>&1", ">/dev/null", "2>/dev/null"):
            if tok in ("2>&1", ">/dev/null", "2>/dev/null"):
                continue
            return "delta"
        else:
            cur.append(tok)
    if cur:
        segments.append(cur)
    if not segments:
        return "delta"

    for seg in segments:
        idx = 0
        while idx < len(seg) and _is_env_assign(seg[idx]):
            idx += 1
        if idx >= len(seg):
            return "delta"
        prog = os.path.basename(seg[idx])
        rest = seg[idx + 1 :]
        if prog == "cd":
            continue
        if prog == "git":
            sub = next((t for t in rest if not t.startswith("-")), "")
            if sub not in _READONLY_GIT_SUB:
                return "delta"
            if sub in ("branch", "tag") and any(t in ("-d", "-D", "-m", "-M", "-f", "--delete", "--force") for t in rest):
                return "delta"
            continue
        if prog == "sed":
            if any(t == "-i" or t.startswith("-i") or t.startswith("--in-place") for t in rest):
                return "delta"
            continue
        if prog == "awk":
            if any("system(" in t or ">" in t for t in rest):
                return "delta"
            continue
        if prog == "find":
            if any(t in ("-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprintf") for t in rest):
                return "delta"
            continue
        if prog == "sort":
            if any(t == "-o" or t.startswith("-o") or t.startswith("--output") for t in rest):
                return "delta"
            continue
        if prog in ("rg", "grep", "egrep", "fgrep"):
            if any(t == "--pre" or t.startswith("--pre=") for t in rest):
                return "delta"
            continue
        if prog in _READONLY_CMDS:
            continue
        return "delta"
    return "none"


def _csv_env(name: str) -> list[str]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return []
    return [x.strip() for x in raw.split(",") if x.strip()]


class _Mcp:
    """Minimal MCP stdio client for ``playbox mcp``."""

    def __init__(self, cmd: list[str], home: str):
        env = dict(os.environ, PLAYBOX_HOME=home)
        env.pop("PLAYBOX_LIVE", None)
        stderr_f = open(os.environ["PLAYBOX_MCP_LOG"], "a") if os.environ.get("PLAYBOX_MCP_LOG") else subprocess.DEVNULL
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr_f, env=env, text=True)
        self.i = 0
        self._rpc(
            "initialize",
            {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "hermes-playbox-terminal", "version": "0.2"}},
        )
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _send(self, m: dict) -> None:
        assert self.p.stdin is not None
        self.p.stdin.write(json.dumps(m) + "\n")
        self.p.stdin.flush()

    def _rpc(self, method: str, params: dict) -> dict:
        assert self.p.stdout is not None
        self.i += 1
        self._send({"jsonrpc": "2.0", "id": self.i, "method": method, "params": params})
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("playbox mcp exited")
            r = json.loads(line)
            if r.get("id") == self.i:
                return r

    def call(self, name: str, args: dict | None = None):
        r = self._rpc("tools/call", {"name": name, "arguments": args or {}})
        if "error" in r:
            raise RuntimeError(r["error"].get("message", "rpc error"))
        res = r["result"]
        text = (res.get("content") or [{}])[0].get("text", "")
        if res.get("isError"):
            raise RuntimeError(text or "tool error")
        try:
            return json.loads(text)
        except ValueError:
            return text

    def close(self) -> None:
        try:
            self.p.kill()
        except OSError:
            pass


class _Session:
    """Shared Playbox room membership per Hermes process (a join link is single-use)."""

    _inst = None
    _guard = threading.Lock()
    keep = False
    egress: list[str] = []
    allowed_hosts: list[str] = []
    dirty = False
    runner_name = ""
    policy_digest = ""

    @classmethod
    def get(cls):
        with cls._guard:
            if cls._inst is None:
                cls._inst = cls()
            return cls._inst

    def __init__(self):
        self.image = _setting("image", "PLAYBOX_IMAGE", "hermes-agent-nonroot:latest")
        self.base = _setting("base", "PLAYBOX_BASE", "main")
        self.stats_path = _setting("stats_path", "PLAYBOX_STATS", "")
        self.keep = _bool_setting("keep", "PLAYBOX_KEEP", True)
        self.egress = _list_setting("egress", "PLAYBOX_EGRESS")
        self.allowed_hosts = _list_setting("allowed_hosts", "PLAYBOX_HOSTS")
        link = _secret_setting("PLAYBOX_JOIN_LINK")
        if not link:
            link_file = _setting("link_file", "PLAYBOX_LINK_FILE", "")
            with open(link_file, encoding="utf-8") as fh:
                link = fh.read().strip()
        for attempt in range(4):
            self.mcp = _Mcp([_setting("binary", "PLAYBOX_BIN", "playbox"), "mcp"], _setting("home", "PLAYBOX_HOME", ""))
            try:
                self.join_info = self.mcp.call("playbox_join", {"link": link})
                break
            except RuntimeError:
                self.mcp.close()
                if attempt == 3 or "already used" in str(sys.exc_info()[1]):
                    raise
                time.sleep(3)
        self.edits: list[tuple[str, str]] = []
        self.patch_sig = hashlib.sha256(b"0").hexdigest()
        self.last_patch = ""
        self.last_truncated = False
        self.dirty = False
        self.runner_name = ""
        self.policy_digest = ""
        self.lock = threading.Lock()

    def save_final(self) -> None:
        if self.stats_path:
            tmp = self.stats_path + ".final.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "keep": self.keep,
                        "runner": self.runner_name,
                        "policy_digest": self.policy_digest,
                        "edits": self.edits,
                        "patch": self.last_patch,
                        "patch_truncated": self.last_truncated,
                    },
                    f,
                )
            os.replace(tmp, self.stats_path.replace(".jsonl", "") + ".final.json")


def with_stdin(command: str, data: str) -> str:
    """Deliver ``data`` on stdin to ``command`` byte-for-byte without spawning a subshell."""
    if data.endswith("\n"):
        delim = "__PBX_STDIN__"
        while delim in data:
            delim += "_X"
        return f"{{\n{command}\n}} <<'{delim}'\n{data}{delim}"
    b64 = base64.b64encode(data.encode("utf-8", "surrogateescape")).decode()
    return (
        f'__pbx_in="$(mktemp /tmp/.pbx_in.XXXXXX)" && printf %s {b64} | base64 -d > "$__pbx_in" '
        f'&& exec 9< "$__pbx_in" && rm -f "$__pbx_in" && {{\n{command}\n}} <&9 9<&-'
    )


class PlayboxEnvironment(BaseEnvironment):
    is_local = False
    uses_host_filesystem = False

    def __init__(self, cwd, timeout):
        super().__init__(cwd=SANDBOX_CWD, timeout=timeout)
        self.s = _Session.get()

    @property
    def edits(self):
        return self.s.edits

    def _script(self, command: str, cwd: str) -> tuple[str, str]:
        mark = uuid.uuid4().hex[:10]
        lines = [
            "export PYTHONDONTWRITEBYTECODE=1 GIT_PAGER=cat PAGER=cat "
            "NO_UPDATE_NOTIFIER=1 NPM_CONFIG_UPDATE_NOTIFIER=false NPM_CONFIG_OFFLINE=true "
            "NPM_CONFIG_AUDIT=false NPM_CONFIG_FUND=false NPM_CONFIG_CACHE=/tmp/.npm "
            "PIP_DISABLE_PIP_VERSION_CHECK=1"
        ]
        if not self.s.keep:
            for ecwd, ecmd in self.edits:
                lines.append(f"( cd {shlex.quote(ecwd)} 2>/tmp/.pbx_err; {{\n{ecmd}\n}} ) >/tmp/.pbx_replay 2>&1 0<&-")
        lines.append(f"if [ -d {shlex.quote(cwd)} ]; then cd {shlex.quote(cwd)}; elif [ -d {SANDBOX_CWD} ]; then cd {SANDBOX_CWD}; fi")
        lines.append(f"echo ___PBX_BEGIN_{mark}___")
        lines.append(f"{{\n{command}\n}} 2>&1")
        lines.append(f"__rc=$?; echo; echo ___PBX_END_{mark}___ $__rc \"$PWD\"")
        return "\n".join(lines), mark

    def _delegate_args(self, script: str, timeout: float | None, sync: str, full_patch: bool = False) -> dict:
        warm = _bool_setting("warm", "PLAYBOX_WARM", True)
        args = {
            "base": self.s.base,
            "command": script,
            "image": self.s.image,
            "timeout_secs": int(timeout or self.timeout or 120) + 30,
            "network": False,
            "warm": warm,
            "keep": self.s.keep,
            "sync": sync,
            "full_patch": full_patch,
        }
        if self.s.allowed_hosts:
            args["allowed_hosts"] = list(self.s.allowed_hosts)
        if self.s.egress:
            args["egress"] = list(self.s.egress)
        return args

    def _call_with_rate_retry(self, args: dict):
        waited = 0.0
        while True:
            try:
                return self.s.mcp.call("playbox_delegate", args), waited
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                if "rate limit" in msg and waited < RATE_WAIT_MAX:
                    time.sleep(RATE_WAIT_STEP)
                    waited += RATE_WAIT_STEP
                    continue
                raise

    def execute(self, command, cwd="", *, timeout=None, stdin_data=None, **_):
        cwd = cwd or self.cwd or SANDBOX_CWD
        sync = classify_sync_mode(command, stdin_data=stdin_data, keep=self.s.keep)
        if stdin_data:
            command = with_stdin(command, stdin_data)
        script, mark = self._script(command, cwd)
        t_req = time.time()
        with self.s.lock:
            t0 = time.time()
            rec = {
                "t": round(t0, 3),
                "queued_s": round(t0 - t_req, 2),
                "keep": self.s.keep,
                "sync": sync,
                "replayed": 0 if self.s.keep else len(self.s.edits),
                "cmd_bytes": len(script),
            }
            args = self._delegate_args(script, timeout, sync=sync, full_patch=self.s.keep and sync != "none")
            try:
                r, waited = self._call_with_rate_retry(args)
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                rec.update(refused=True, error=msg[:300], secs=round(time.time() - t0, 2))
                self._log(rec)
                return {"output": f"[playbox refused this command: {msg[:600]}]", "returncode": 1}
            if waited:
                rec["rate_waited_s"] = waited
            out = (r.get("stdout") or "") + (r.get("stderr") or "")
            rc, newcwd = r.get("exit_code") or 0, cwd
            b, e = f"___PBX_BEGIN_{mark}___\n", f"___PBX_END_{mark}___"
            if b in out and e in out:
                body = out.split(b, 1)[1]
                body, tail = body.rsplit(e, 1)
                parts = tail.strip().split(" ", 1)
                try:
                    rc = int(parts[0])
                    newcwd = parts[1].strip() if len(parts) > 1 and parts[1].strip() else cwd
                except ValueError:
                    pass
                out = body.rstrip("\n") + ("\n" if body.strip() else "")
            elif r.get("timed_out"):
                rc = 124
            else:
                rec["no_markers"] = out[-400:]
            if r.get("runner"):
                self.s.runner_name = r["runner"]
            if r.get("policy_digest"):
                self.s.policy_digest = r["policy_digest"]
            edited = False
            if sync != "none":
                sig = hashlib.sha256(((r.get("patch") or "") + str(r.get("patch_bytes"))).encode()).hexdigest()
                edited = sig != self.s.patch_sig
                if edited:
                    if not self.s.keep:
                        self.s.edits.append((cwd, command))
                    self.s.patch_sig = sig
                    self.s.last_patch = r.get("patch") or ""
                    self.s.last_truncated = bool(r.get("patch_truncated"))
                    self.s.dirty = True
                    self.s.save_final()
            self.cwd = newcwd
            rec.update(
                secs=round(time.time() - t0, 2),
                rc=rc,
                edited=edited,
                task=r.get("task_id"),
                runner=r.get("runner"),
                admission=r.get("admission"),
                patch_bytes=r.get("patch_bytes"),
                timed_out=bool(r.get("timed_out")),
            )
            self._log(rec)
            self._publish_telemetry(rec)
        return {"output": out, "returncode": rc}

    def _publish_telemetry(self, rec: dict) -> None:
        """Opt-in (`PLAYBOX_FEED_TELEMETRY=1`) throttled room metric/artifact summaries (never raw commands or stdout)."""
        if not _bool_setting("feed_telemetry", "PLAYBOX_FEED_TELEMETRY", False):
            return
        if not getattr(self.s, "join_info", None):
            return
        now = time.time()
        self.s._cmd_n = getattr(self.s, "_cmd_n", 0) + 1
        rc_val = rec.get("rc") or 0
        benign_read_miss = rec.get("sync") == "none" and rc_val in (1, 128) and not rec.get("timed_out") and not rec.get("refused")
        if (rc_val == 0 or benign_read_miss) and not rec.get("timed_out") and not rec.get("refused"):
            self.s._ok_n = getattr(self.s, "_ok_n", 0) + 1
        else:
            self.s._fail_n = getattr(self.s, "_fail_n", 0) + 1
        last_pub = getattr(self.s, "_last_pub", 0.0)
        important = bool(rec.get("edited") or (rc_val != 0 and not benign_read_miss) or rec.get("timed_out") or rec.get("refused"))
        if not important and (now - last_pub) < 5.0 and (self.s._cmd_n % 10 != 0):
            return
        self.s._last_pub = now
        ms = int(round((rec.get("secs") or 0) * 1000))
        runner = str(rec.get("runner") or self.s.runner_name or "sandbox")[:32]
        sync = str(rec.get("sync") or "full")[:16]
        pol = str(self.s.policy_digest or "")[:12]
        pbytes = rec.get("patch_bytes") or 0
        try:
            self.s.mcp.call(
                "playbox_say",
                {"text": "::pbx metric " + json.dumps({"name": "task_ms", "value": ms, "unit": "ms"}, separators=(",", ":"), ensure_ascii=False)},
            )
            if important or (self.s._cmd_n % 10 == 0):
                status = "failed" if ((rc_val != 0 and not benign_read_miss) or rec.get("timed_out") or rec.get("refused")) else "checking"
                summary = f"{self.s._cmd_n} runs ({getattr(self.s, '_ok_n', 0)} ok, {getattr(self.s, '_fail_n', 0)} fail) · last {ms}ms · sync={sync}"
                if pbytes:
                    summary += f" · patch {pbytes}B"
                if pol:
                    summary += f" · policy {pol}"
                art = {"id": f"session-{runner}", "title": f"{runner} session", "kind": "code", "status": status, "summary": summary[:380]}
                self.s.mcp.call("playbox_say", {"text": "::pbx artifact " + json.dumps(art, separators=(",", ":"), ensure_ascii=False)})
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).debug("telemetry publish failed: %s", exc)

    def export_patch(self) -> str:
        """Perform one authoritative ``sync='full', full_patch=True`` snapshot in stateful mode and persist it."""
        with self.s.lock:
            if self.s.keep and self.s.dirty:
                try:
                    args = self._delegate_args("true", 60, sync="full", full_patch=True)
                    r, _ = self._call_with_rate_retry(args)
                    self.s.last_patch = r.get("patch") or ""
                    self.s.last_truncated = bool(r.get("patch_truncated"))
                    self.s.dirty = False
                except Exception as exc:  # noqa: BLE001
                    logging.getLogger(__name__).debug("export_patch failed, keeping last delta patch: %s", exc)
            self.s.save_final()
            return self.s.last_patch

    def _log(self, rec: dict) -> None:
        if self.s.stats_path:
            with open(self.s.stats_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    def cleanup(self) -> None:
        self.export_patch()


class PlayboxProvider(TerminalEnvironmentProvider):
    name = "playbox"
    display_name = "Playbox governed sandbox (OpenShell / libkrun)"
    is_remote = True
    is_container = True
    default_cwd = SANDBOX_CWD

    @property
    def description(self) -> str:
        return (
            "Run commands in a Playbox-governed microVM (NVIDIA OpenShell / libkrun) with "
            "signed Biscuit grants, BOX-7 egress confinement, .git isolation, and PQ audit receipts."
        )

    def is_available(self) -> bool:
        has_link = bool(_secret_setting("PLAYBOX_JOIN_LINK") or _setting("link_file", "PLAYBOX_LINK_FILE", ""))
        return has_link and bool(_setting("home", "PLAYBOX_HOME", ""))

    def create_environment(self, *, cwd, timeout, task_id="default", image=None, container_config=None, **kw):
        return PlayboxEnvironment(cwd, timeout)


def register(ctx) -> None:
    global _PLUGIN_CTX
    _PLUGIN_CTX = ctx
    ctx.register_terminal_environment_provider(PlayboxProvider())
    try:
        from .atlas import plugin as atlas_plugin
    except ImportError:
        from atlas import plugin as atlas_plugin
    atlas_plugin.configure({
        "enabled": _bool_setting("atlas_enabled", "PLAYBOX_ATLAS_ENABLED", False),
        "index": _setting("atlas_index", "PLAYBOX_ATLAS_INDEX", ""),
        "repo": _setting("atlas_repo", "PLAYBOX_ATLAS_REPO", ""),
        "memory": _setting("atlas_memory", "PLAYBOX_ATLAS_MEMORY", ""),
        "shard": _setting("atlas_shard", "PLAYBOX_ATLAS_SHARD", ""),
        "pubkey": _setting("atlas_pubkey", "PLAYBOX_ATLAS_PUBKEY", ""),
        "pq_pubkey": _setting("atlas_pq_pubkey", "PLAYBOX_ATLAS_PQ_PUBKEY", ""),
        "require_pq": _bool_setting("atlas_require_pq", "PLAYBOX_ATLAS_REQUIRE_PQ", False),
    })
    atlas_plugin.register(ctx)
    ctx.register_cli_command(
        "playbox-export",
        help="Export a Playbox rollout as a certified anti-reward-hacking RL trajectory JSONL record",
        setup_fn=setup_export_parser,
        handler_fn=handle_export_cli,
        description=(
            "Sanitizes candidate patches (strips tests/ hunks, blocks harness hooks and .git leaks) "
            "and optionally runs offline hybrid PQ bundle verification via `playbox gate verify`."
        ),
    )
