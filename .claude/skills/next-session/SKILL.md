---
name: next-session
description: Surveys this repo's git branches, README, notes/STUDY_PLAN, and math study plan to recommend ONE concrete, output-heavy task for a 1-2 hour work session. Use when starting a session on neonatal-ml-learning and you don't want to spend time deciding what to work on.
---

# Next Session

Hand back one concrete next action for a 1-2 hour block — not a status report, not a menu. Bias toward resuming in-flight work over starting fresh, and toward producing output (notebook code, project code, practice problems) over passive reading when both are viable.

## Instructions

### Step 1 — Check for in-flight work first
Run `git branch -vv` to see long-lived branches (`project/*`, `notes/*`, `math/*`) and `git log --all --oneline -20` for recent activity across them. Run `git status` on the current branch.

If there's an uncommitted change, a half-finished notebook cell, or a branch that's clearly mid-task — **resume that first.** Lowest context-switch cost, context is already loaded. Skip straight to Step 4.

### Step 2 — If nothing is in flight, read the planning docs
In this order:
1. `README.md` — the Kramer project summary
2. `notes/learning-log.md` — what is done and what is not
3. `notes/STUDY_PLAN.md` — the Status section, the active Phase's Checkpoints/Deliverables, and the Math Foundations section
4. `resources/math_study_plan.md` — if math is the live track, find the next incomplete Day (1–7)
5. Spot-check `notebooks/` and `projects/` for partially-built work that isn't yet reflected in the notes. Docs can lag reality. Trust the files over the table when they disagree.

### Step 3 — Cross-reference and pick ONE task
Priority order:
- A 🚧 in-progress item beats a ⏸️ queued one — finish what's started before opening something new.
- Among ties, prefer whatever unblocks the most other work (e.g., Stage 1.1 probability gates the Phase 5 calibration work; the math plan's own rule is "if shaky, fix before moving on").
- Default to a deliverable-producing task over passive reading, unless the next concept is a genuine prerequisite for the next deliverable.
- Scope to 1–2 hours. If the next checkpoint is bigger, name the first sub-piece only (e.g., "get PhysioNet 2017 ECG data loading working," not "finish Phase 3").

### Step 4 — Output format
3–4 bullets. Nothing else — no preamble paragraph explaining how you cross-referenced the docs, no narrative, no summary after.
- **Branch:** which branch to check out, or the exact `git checkout -b ...` for a new one
- **File/task:** the exact file or notebook to open and what to do in it
- **Why this one:** fold into the task bullet, or drop entirely if obvious — only its own bullet if it's genuinely non-obvious
- **Done when:** a concrete stopping point for the block

No alternatives list, no backlog dump, no restating what Step 1–3 found. One task, straight to the bullets.

### Step 5 — Read-only
Don't edit README.md or notes/STUDY_PLAN.md progress markers, and don't add "today" notes anywhere. `git log` and the next commit are the source of truth for what got done. This skill only reads state. It does not record it.
