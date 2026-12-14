# Setup

Two machines, two roles. Full context: `PROJECT_SPEC.md` §10, `AGENTS.md`.

## Machine A — data preparation + teacher API (this repo)

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"          # core: pydantic, PyYAML, rank-bm25, pytest
python -m pytest                 # 88 tests, offline, no network
python -m aspectir smoke --offline
```

Teacher access (authorized, concurrency ≤ 1, budgets default ZERO):

```bash
cp .env.api.example .env         # then fill LLM_API_KEY / LLM_BASE_URL
LLM_MODE=live LLM_MAX_REQUESTS=5 LLM_CONCURRENCY=1 \
LLM_BASE_URL=... LLM_API_KEY=... python -m aspectir llm-plan
# same env for: llm-run, llm-status, probe-api (budget-gated: probe needs ≥1)
```

Pilot evidence (2026-12-13): 5/5 jobs, 10 validated items, budget pause at cap,
idempotent reruns from SQLite cache. See `docs/2026-12/13/journal.md`.

Model prefetch (needed before any P1 GPU work):

```bash
PREFETCH_YES=1 scripts/prefetch.sh       # ~20 GB into ./models/
```

## Machine B — offline GPU training (`<gpu-server>`)

No internet. pip works via `<internal-pip-mirror>` ONLY. cu12x torch ONLY.
Pin the assigned GPU with `CUDA_VISIBLE_DEVICES` always. Host, CLI profile and
paths are in the git-ignored `docs/private/remote.md` and `.env.remote`;
`<remote-exec>` below stands for the cluster's remote-exec command.

```bash
# from machine A:
scripts/transfer.sh push code     # remote CLI rsync (reads .env.remote)

<remote-exec> '
  cd <remote-project-dir>
  python3 -m venv .venv
  .venv/bin/pip install pydantic PyYAML rank-bm25 pytest
  .venv/bin/pip install -e .
'
# verified 2026-12-13: full pytest suite + offline smoke pass on B with
# metrics identical to machine A (deterministic cross-machine execution)

<remote-exec> 'cd <remote-project-dir> && \
  ASPECTIR_OFFLINE=1 .venv/bin/python -m pytest -q'
```

GPU extras (P1+, after torch wheel verified cu12x):

```bash
.venv/bin/pip install "torch==2.9.1" --index-url <mirror resolves default>  # verify torch.version.cuda startswith "12"
.venv/bin/pip install transformers peft sentence-transformers
```

## Dataset bundles (the ONLY A→B data bridge)

```bash
python -m aspectir export-dataset               # A: pack + manifest + sha256
scripts/transfer.sh push bundle                 # rsync to B
<remote-exec> 'cd <remote-project-dir> && ASPECTIR_OFFLINE=1 \
  .venv/bin/python -m aspectir import-dataset --path ...'   # (P1 wiring)
```

Bundles verify: checksums, schema version, split purity, qrel coverage,
train/test leakage — and refuse fixture/mock-grade payloads in real bundles.
