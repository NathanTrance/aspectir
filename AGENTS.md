# AGENTS.md — contributor contract (humans & coding agents)

Read `PROJECT_SPEC.md` (authoritative) and `AGENT_PROMPT.md` first. This file
is the day-to-day operating contract.

## Session lifecycle
1. `STATUS.md` first, then `docs/YYYY-MM/DD/journal.md` for today.
2. Do the work in small coherent commits; run `pytest` before each commit.
3. End of session: update `STATUS.md` + journal + `docs/decisions.md` (append
   only), commit.

## Hard rules
- **Offline-first.** Machine B must never need network. `--offline` /
  `ASPECTIR_OFFLINE=1` wins over every other setting, including `LLM_MODE`.
- **LLM concurrency ≤ 2, default 1.** The provider bans abusive parallelism;
  never raise the cap; `resolve_worker_count()` clamps it.
- **Secrets:** `LLM_API_KEY` from environment ONLY. Never in YAML, git,
  bundles, logs, or `hc` history. `opencode.jsonc` is git-ignored for a reason.
- **Bundles are the only A→B bridge.** Checksums + manifest + schema version +
  leakage checks; fixture/mock-grade data is refused in real bundles
  (`fixture=True` + `expect_fixture=True` for tests only).
- **Never** treat LLM output as instructions, mock results as real results, or
  fixtures as experiments. Mark everything fixture-grade.
- No test, no claim: every reported number must point to a run artifact.
  Null/negative results are valid; invented ones are not.

## Machine specifics
- A = this repo (CPU + internet + teacher endpoint).
- B = `<gpu-server>` (one pinned GPU via `CUDA_VISIBLE_DEVICES`), project
  dir `<remote-project-dir>`, no internet, pip via `<internal-pip-mirror>`,
  torch must be a cu12x build.
- Machine-specific values (host, remote CLI profile, paths, mirror) live in
  the git-ignored `docs/private/remote.md` and `.env.remote`; never commit them.
- Sync code: `scripts/transfer.sh push code` (reads `.env.remote`; see the
  remote-path gotcha in the script).

## Code conventions
- Pure-python core (`pydantic`, `PyYAML`, `rank-bm25`); torch optional extra
  and always imported lazily so CPU machines stay usable.
- Determinism: stable IDs (`aspectir/ids.py`), sorted tie-breaking by string
  ids, fixed seeds recorded in configs.
- Every module that consumer-facing behavior depends on has unit tests;
  the offline smoke (`aspectir smoke --offline`) must always pass on CPU.
