# Token-lean local gates. Agents: run `make ci` before `git push`.
.PHONY: check ci

PYTHON ?= python3
TESTS ?= tests

check:
	@echo "check: compile gate + tests"
	@$(PYTHON) -m compileall -q .agents/hooks $(TESTS)
	@echo "check: pytest"
	@set +e; \
	$(PYTHON) -m pytest -q $(TESTS); \
	ec=$$?; \
	set -e; \
	if [ $$ec -eq 5 ]; then \
		echo "check: failed closed — pytest collected zero tests" >&2; \
		exit 1; \
	fi; \
	exit $$ec

ci:
	@set -eu; \
	common=$$(git rev-parse --git-common-dir); \
	case $$common in /*) ;; *) common=$$(pwd)/$$common ;; esac; \
	stamp="$$common/ci-passed"; \
	head=$$(git rev-parse HEAD); \
	if [ -f "$$stamp" ] && [ "$$(cat "$$stamp")" = "$$head" ]; then \
		echo "ci: skip (already passed for $$head)"; \
		exit 0; \
	fi; \
	tmp=$$(mktemp -d); \
	wt="$$tmp/repo"; \
	cleanup() { git worktree remove --force "$$wt" 2>/dev/null || true; rm -rf "$$tmp"; }; \
	trap cleanup EXIT INT TERM; \
	git worktree add --quiet --detach "$$wt" "$$head"; \
	$(MAKE) -C "$$wt" check; \
	printf '%s\n' "$$head" > "$$stamp"; \
	echo "ci: passed for $$head"
