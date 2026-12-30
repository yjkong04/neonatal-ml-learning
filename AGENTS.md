# AGENTS.md

Personal ML learning portfolio on **public or synthetic** data only. Not a clinical product. Never commit employer data, code, or confidential internals. Keep `CLAUDE.md` gitignored — do not force-add or commit it.

## Skills

Durable judgment lives in `.agents/skills/` (`project-goals`, `design-principles`, `testing`). Claude Code loads the same files via `.claude/skills/` symlinks. Prefer those skills over inventing process prose.

## Gates

- `make check` — fast compile + pytest; **fails closed** if pytest collects zero tests.
- `make ci` — clean worktree at `HEAD`, runs `make check`, stamps `.git/ci-passed` with that SHA; skips when the stamp already matches `HEAD`.
- `.agents/hooks/ci-before-push.py` — wired in `.claude/settings.json` and `.cursor/hooks.json`; blocks agent `git push` unless the stamp matches `HEAD`.

Do not weaken gates to land a change. Do not modify training, evaluation, or Space inference runtime unless the task explicitly requires it. Quote frozen metrics from their result artifacts; do not casually overwrite them.
