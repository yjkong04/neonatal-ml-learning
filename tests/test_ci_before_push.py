"""Adversarial cases and regressions for `.agents/hooks/ci-before-push.py`."""
from __future__ import annotations

import importlib.util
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


@pytest.fixture(autouse=True)
def isolated_git_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("GIT_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)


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


def stamp(repo: Path) -> None:
    (repo / ".git" / "ci-passed").write_text(git(repo, "rev-parse", "HEAD") + "\n", encoding="utf-8")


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
    assert "make ci" in result.stderr


def test_6_blocks_chained_commit_and_non_head_ref_push(repo: Path) -> None:
    head = git(repo, "rev-parse", "HEAD")
    (repo / ".git" / "ci-passed").write_text(head + "\n", encoding="utf-8")

    chained = run_hook("git commit -m x && git push", repo)
    assert chained.returncode == 2
    assert json.loads(chained.stdout)["permission"] == "deny"

    old = head
    git(repo, "commit", "-q", "--allow-empty", "-m", "two")
    # Even with a fresh matching stamp, pushing an older commit must fail.
    stamp(repo)
    non_head = run_hook(f"git push origin {old}:main", repo)
    assert non_head.returncode == 2
    assert json.loads(non_head.stdout)["permission"] == "deny"
    assert "HEAD" in json.loads(non_head.stdout)["agent_message"]


def make_repo(root: Path, verified: bool) -> Path:
    root.mkdir()
    git(root, "init", "-q")
    git(root, "checkout", "-q", "-b", "main")
    git(root, "commit", "-q", "--allow-empty", "-m", "one")
    git(root, "config", "alias.p", "push")
    git(root, "branch", "old")
    git(root, "tag", "v1")
    git(root, "commit", "-q", "--allow-empty", "-m", "two")
    if verified:
        stamp(root)
    return root


@pytest.fixture(scope="module")
def unverified(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_repo(tmp_path_factory.mktemp("gate") / "repo", verified=False)


@pytest.fixture(scope="module")
def verified(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_repo(tmp_path_factory.mktemp("gate") / "repo", verified=True)


def blocked(command: str, repo: Path) -> bool:
    spec = importlib.util.spec_from_file_location("ci_before_push", HOOK)
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    try:
        hook.Gate(str(repo), command).script(command, 0)
    except hook.Deny:
        return True
    return False


def test_cursor_payload_is_gated(repo: Path) -> None:
    raw = json.dumps({"command": "git push", "cwd": "", "workspace_roots": [str(repo)]})
    assert run_hook(None, repo, raw=raw).returncode == 2
    stamp(repo)
    assert run_hook(None, repo, raw=raw).returncode == 0


@pytest.mark.parametrize("command", [
    'git -C "." push',
    "git -C . push origin HEAD",
    "git --no-pager push",
    "git -c user.name=x --git-dir=.git push",
    "git --git-dir .git push",
    "/usr/bin/git push",
    "git push && echo -n done",
    "git push; ls -d .",
    "git push --dry-run",
    "git push -o --dry-run origin",
    'bash -c "git push"',
    "sh -c 'git push'",
    "bash -lc 'cd . && git push'",
    "eval git push",
    "FOO=1 timeout 30 git push",
    "(git push)",
    'echo "$(git push)"',
    "echo $((1 << 2))\ngit push",
    "bash <<EOF\ngit push\nEOF",
    "echo 'git push' | sh",
    "git p",
    "git -c alias.up=push up",
])
def test_disguised_unverified_push_is_blocked(unverified: Path, command: str) -> None:
    assert blocked(command, unverified)


@pytest.mark.parametrize("command", [
    'git commit -m "fix; git push && done"',
    "git commit -m 'it works' -m \"don't git push\"",
    "git commit -F - <<'EOF'\ngit push later\nEOF",
    "git commit -m \"$(cat <<'EOF'\nit's (almost) time to git push\nEOF\n)\"",
    "git stash push -m wip",
    "git log --grep push",
    "echo git push",
    "rg 'git push' .",
])
def test_mentions_of_push_are_allowed(unverified: Path, command: str) -> None:
    assert not blocked(command, unverified)


@pytest.mark.parametrize("command", [
    "git push origin old",
    "git push -u origin old",
    'git push origin "old:main"',
    "git push origin +old:main",
    "git push origin HEAD~1",
    "git push origin tag v1",
    "git push origin :",
    "git push origin 'refs/heads/*:refs/heads/*'",
    'git push origin "$BRANCH"',
    "git push --all",
    "git push --al origin",
    "git push origin --tags",
    "git push --mirror origin",
    "git push --follow-tags",
    "git -c remote.origin.push=old:old push origin",
    "git push && git push origin old",
    "echo old | xargs git push origin",
    "git checkout old && git push",
    "git switch old; git push",
    "git reset --hard HEAD~1 && git push",
    "git revert HEAD && git push",
    "git update-ref HEAD old && git push",
    "bash -c 'git commit -m x' && git push",
    "for i in 1 2; do git push; git commit -m x; done",
])
def test_verified_stamp_does_not_cover_other_refs(verified: Path, command: str) -> None:
    assert blocked(command, verified)


@pytest.mark.parametrize("command", [
    "git push -u origin main",
    "git push --force-with-lease origin main 2>&1 | tail -3",
    "git push origin HEAD:refs/heads/main > /dev/null",
    'git push -u origin "$(git branch --show-current)"',
    "git push git@example.com:org/repo.git HEAD",
    "git push https://example.com/org/repo.git main",
    "git status && git push",
    "git push && git checkout -b next",
    'git -C "." --no-pager push',
    "bash -c 'git push'",
])
def test_verified_head_push_forms_are_allowed(verified: Path, command: str) -> None:
    assert not blocked(command, verified)


def test_push_in_another_repo_uses_that_repos_stamp(repo: Path, tmp_path: Path) -> None:
    stamp(repo)
    other = tmp_path / "other repo"
    git(tmp_path, "clone", "-q", str(repo), str(other))
    assert blocked(f'git -C "{other}" push', repo)
    assert blocked(f'cd "{other}" && git push', repo)
    assert blocked(f'(cd "{other}"); git -C "{other}" push', repo)
    assert not blocked(f'(cd "{other}" && true); git push', repo)
