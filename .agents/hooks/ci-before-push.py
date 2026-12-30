#!/usr/bin/env python3
"""Block agent `git push` unless `.git/ci-passed` matches HEAD.

Supports Claude Code PreToolUse (tool_input.command) and Cursor
beforeShellExecution (top-level command). Fail open on malformed JSON.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys

_GIT = r"\bgit\b(?:\s+-c\s+(?:\"[^\"]*\"|'[^']*'|[^\s;|&]+))*\s+"
_PUSH = re.compile(_GIT + r"push\b", re.IGNORECASE)
_MUTATE = re.compile(
    _GIT + r"(?:commit|merge|rebase|cherry-pick|pull|am)\b",
    re.IGNORECASE,
)
_REMOTE_LIKE = re.compile(r"^(origin|upstream)$", re.IGNORECASE)


def _mask_quotes(command: str) -> str:
    """Replace quoted spans with spaces (same length) so offsets stay valid."""

    def repl(match: re.Match[str]) -> str:
        return " " * len(match.group(0))

    return re.sub(r"\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'", repl, command)


def _command_from_payload(payload: dict) -> str:
    tool = payload.get("tool_input")
    if isinstance(tool, dict) and "command" in tool:
        return str(tool.get("command") or "")
    return str(payload.get("command") or "")


def _cwd_from_payload(payload: dict) -> str:
    cwd = payload.get("cwd")
    if cwd:
        return str(cwd)
    roots = payload.get("workspace_roots")
    if isinstance(roots, list) and roots:
        return str(roots[0])
    return os.getcwd()


def _git(cwd: str, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", cwd, *args],
        capture_output=True,
        text=True,
    )
    return (result.stdout or "").strip()


def _repo_root(cwd: str) -> str | None:
    root = _git(cwd, "rev-parse", "--show-toplevel")
    return root or None


def _ci_passed_path(root: str) -> str:
    common = _git(root, "rev-parse", "--git-common-dir") or ".git"
    if not os.path.isabs(common):
        common = os.path.join(root, common)
    return os.path.join(os.path.realpath(common), "ci-passed")


def _deny(message: str) -> int:
    sys.stdout.write(
        json.dumps(
            {
                "permission": "deny",
                "continue": False,
                "user_message": message,
                "agent_message": message,
            }
        )
        + "\n"
    )
    return 2


def _allow() -> int:
    sys.stdout.write(json.dumps({"permission": "allow", "continue": True}) + "\n")
    return 0


def main() -> int:
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        return _allow()
    if not isinstance(payload, dict):
        return _allow()

    command = _command_from_payload(payload)
    if not command:
        return _allow()

    masked = _mask_quotes(command)
    match = _PUSH.search(masked)
    if match is None:
        return _allow()

    if _MUTATE.search(masked):
        return _deny(
            "Run `git push` as its own command after `make ci`. "
            "Chained commits/merges with push are blocked so the stamped HEAD is the one pushed."
        )

    cwd = _cwd_from_payload(payload)
    cd_moves = re.findall(
        r"(?:^|[;&|(\n])\s*cd\s+(\"[^\"]*\"|'[^']*'|[^\s;&|]+)",
        command[: match.start()],
    )
    for move in cd_moves:
        cwd = os.path.join(cwd, os.path.expandvars(os.path.expanduser(move.strip("\"'"))))
    for move in re.findall(r"\s-C\s+(\"[^\"]*\"|'[^']*'|[^\s;&|]+)", match.group(0)):
        cwd = os.path.join(cwd, os.path.expandvars(os.path.expanduser(move.strip("\"'"))))

    root = _repo_root(cwd)
    if not root:
        return _deny("Could not resolve the git repository for this push.")

    push_tail = masked[match.end() :]
    if re.search(r"(?:^|\s)(?:--dry-run|-n|--delete|-d)(?:\s|$)", push_tail):
        return _allow()

    head = _git(root, "rev-parse", "HEAD")
    for token in push_tail.split():
        if token.startswith("-") or _REMOTE_LIKE.match(token) or ":" not in token:
            continue
        src = token.split(":", 1)[0]
        if src.startswith("+"):
            src = src[1:]
        if not src or src.upper() == "HEAD":
            continue
        resolved = _git(root, "rev-parse", "--verify", f"{src}^{{commit}}")
        if not resolved or resolved != head:
            return _deny(
                "Only pushes of current HEAD are allowed. "
                "Non-HEAD refspecs are blocked even when ci-passed is present."
            )

    stamp_path = _ci_passed_path(root)
    stamped = ""
    if os.path.isfile(stamp_path):
        with open(stamp_path, encoding="utf-8") as fh:
            stamped = fh.read().strip()
    if stamped != head:
        return _deny(
            "Push blocked: `.git/ci-passed` does not match HEAD. "
            "Run `make ci` successfully, then push HEAD alone."
        )
    return _allow()


if __name__ == "__main__":
    sys.exit(main())
