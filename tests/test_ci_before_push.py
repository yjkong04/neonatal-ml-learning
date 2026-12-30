"""Six adversarial cases for `.agents/hooks/ci-before-push.py`."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[1] / ".agents" / "hooks" / "ci-before-push.py"


def git(repo: Path, *args: str) -> str:
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    return subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.com",
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "checkout", "-q", "-b", "main")
    (root / "README").write_text("one\n", encoding="utf-8")
    git(root, "add", "README")
    git(root, "commit", "-qm", "one")
    return root


def run_hook(command: str | None, cwd: Path, raw: str | None = None) -> subprocess.CompletedProcess[str]:
    if raw is not None:
        payload = raw
    else:
        payload = json.dumps({"cwd": str(cwd), "tool_input": {"command": command}})
    return subprocess.run(
        [sys.executable, str(HOOK)],
        input=payload,
        capture_output=True,
        text=True,
    )


def test_1_allows_non_push_commands(repo: Path) -> None:
    result = run_hook("git status", repo)
    assert result.returncode == 0
    assert json.loads(result.stdout)["permission"] == "allow"


def test_2_allows_commit_message_mentioning_git_push(repo: Path) -> None:
    result = run_hook('git commit -m "remind myself to git push later"', repo)
    assert result.returncode == 0
    assert json.loads(result.stdout)["permission"] == "allow"


def test_3_allows_malformed_json(repo: Path) -> None:
    result = run_hook(None, repo, raw="{not-json")
    assert result.returncode == 0


def test_4_allows_verified_head_push(repo: Path) -> None:
    head = git(repo, "rev-parse", "HEAD")
    (repo / ".git" / "ci-passed").write_text(head + "\n", encoding="utf-8")
    for command in ("git push", "git push -u origin HEAD", "git push origin HEAD:main"):
        result = run_hook(command, repo)
        assert result.returncode == 0, command
        assert json.loads(result.stdout)["permission"] == "allow"


def test_5_blocks_unverified_push(repo: Path) -> None:
    result = run_hook("git push", repo)
    assert result.returncode == 2
    body = json.loads(result.stdout)
    assert body["permission"] == "deny"
    assert "ci-passed" in body["agent_message"]


def test_6_blocks_chained_commit_and_non_head_ref_push(repo: Path) -> None:
    head = git(repo, "rev-parse", "HEAD")
    (repo / ".git" / "ci-passed").write_text(head + "\n", encoding="utf-8")

    chained = run_hook("git commit -m x && git push", repo)
    assert chained.returncode == 2
    assert json.loads(chained.stdout)["permission"] == "deny"

    git(repo, "commit", "-q", "--allow-empty", "-m", "two")
    # Stamp still matches the old HEAD (pre-empty-commit), and refspec is non-HEAD.
    old = head
    (repo / ".git" / "ci-passed").write_text(old + "\n", encoding="utf-8")
    # Even with a fresh matching stamp, pushing HEAD~1 must fail.
    head_now = git(repo, "rev-parse", "HEAD")
    (repo / ".git" / "ci-passed").write_text(head_now + "\n", encoding="utf-8")
    non_head = run_hook(f"git push origin {old}:main", repo)
    assert non_head.returncode == 2
    assert json.loads(non_head.stdout)["permission"] == "deny"
    assert "HEAD" in json.loads(non_head.stdout)["agent_message"]
