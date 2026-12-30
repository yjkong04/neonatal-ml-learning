---
name: testing
description: What to test in this learning repo and how gates should behave. Use before adding checks, claiming verification, or changing make check/ci or push hooks.
---

# Testing

## What earns a test

- Gate and hook behavior (push blocking, SHA stamps, empty suites) — adversarial cases required.
- Pure helpers and data-prep invariants that can run without GPU or large downloads.
- Regressions that would silently change frozen metrics paths or hashes.

## What does not belong in `make check`

- Full model training, HF Space live inference, or multi-GB dataset downloads.
- Flaky network calls. Prefer fixtures and local stubs.

## Gate rules

- `make check` must fail closed when pytest collects zero tests (exit code 5).
- `make ci` validates a clean worktree at `HEAD`, then stamps `.git/ci-passed` with that SHA; a second run should skip.
- Do not weaken hooks to land a change. Fix the cause or run `make ci` before push.

If a check cannot run in this environment, say what was not checked — never invent a green result.
