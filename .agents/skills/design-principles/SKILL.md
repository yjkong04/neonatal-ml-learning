---
name: design-principles
description: Design judgment for notebooks, project packages, and demos in this learning repo. Use when structuring a change or deciding what not to refactor.
---

# Design principles

## Shape

- Keep each project small: `src/` for reusable code, notebooks for exploration and narrative, `results/` for frozen figures/metrics.
- Prefer one clear pipeline (data → train/eval → report) over framework sprawl.
- Treat reported numbers as **pinned artifacts**. Do not casually overwrite frozen Run metrics or hashes.

## Boundaries

- Training/evaluation paths and Space/demo inference stay separable; a docs or gate change must not silently retune models.
- Dependencies stay phase-light when possible; do not pull the full stack into a gate that only needs stdlib + pytest.
- Agent skills stay judgment-only: no file trees, no command inventories, no employer-specific playbooks.

## Change discipline

- Prefer additive notebooks or scripts over rewriting a finished experiment.
- If a redesign would invalidate published numbers, say so explicitly and keep the old artifact reachable.
