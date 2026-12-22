"""Command implementations. All logging via `aspectir` logger; errors via
AspectIRError subclasses so exit codes stay honest."""

from __future__ import annotations

import json
import logging
import os
import platform
import shutil
from pathlib import Path

from aspectir import __version__
from aspectir.bundle import BundleFiles, build_manifest, export_bundle, import_bundle
from aspectir.config import AspectIRConfig, require_live_prerequisites
from aspectir.errors import BlockedError, ConfigError, FailedError
from aspectir.io_utils import canonical_json, now_iso, read_trec_run
from aspectir.llm.base import TaskKind
from aspectir.llm.client import OpenAICompatClient
from aspectir.llm.mock import MockProvider
from aspectir.llm.queue import JobQueue, provider_identity
from aspectir.llm.runner import RunStats, run_queue
from aspectir.llm.tasks import TaskBudget, plan_paraphrase_jobs
from aspectir.offline import network_guard
from aspectir.pipeline import prepare_stage, retrieve_stage

log = logging.getLogger("aspectir.cmd")

FIXTURES = Path(__file__).resolve().parents[3] / "tests/fixtures"


def dispatch(args, cfg: AspectIRConfig) -> int:
    handlers = {
        "doctor": cmd_doctor, "smoke": cmd_smoke, "prepare": cmd_prepare,
        "retrieve": cmd_retrieve, "retrieve-dense": cmd_retrieve_dense,
        "evaluate": cmd_evaluate,
        "export-dataset": cmd_export_dataset, "import-dataset": cmd_import_dataset,
        "train": cmd_train, "probe-api": cmd_probe_api,
        "llm-plan": cmd_llm_plan, "llm-run": cmd_llm_run, "llm-status": cmd_llm_status,
        "opinion-eval": cmd_opinion_eval, "rerank": cmd_rerank, "rerank-qwen": cmd_rerank_qwen,
        "mine-negatives": cmd_mine_negatives,
    }
    return handlers[args.cmd](args, cfg)


# ---------------------------------------------------------------- doctor
def cmd_doctor(args, cfg: AspectIRConfig) -> int:
    rows: dict = {
        "aspectir_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
    }
    try:
        import pydantic
        import yaml

        rows["pydantic"] = pydantic.VERSION
        rows["pyyaml"] = yaml.__version__
    except Exception:
        rows["pydantic"] = "missing"
    torch = _torch_info()
    rows.update(torch)
    for path_name in ("data_dir", "prepared_dir", "runs_dir", "cache_dir"):
        p = Path(getattr(cfg, path_name) if isinstance(getattr(cfg, path_name), str) else "")
        rows[f"dir:{path_name}"] = f"{'exists' if p.exists() else 'missing'} {p}"
    usage = shutil.disk_usage(Path.cwd())
    rows["disk_free_gb"] = round(usage.free / 1e9, 1)
    rows["offline"] = cfg.offline
    rows["offline_flags"] = {k: v for k, v in os.environ.items() if k.endswith("_OFFLINE") or k == "LLM_MODE"}
    rows["llm_mode"] = cfg.llm.mode
    rows["llm_concurrency"] = cfg.llm.concurrency
    rows["llm_provider_identity"] = provider_identity(cfg.llm.base_url) if cfg.llm.base_url else "<unconfigured>"
    print(json.dumps(rows, indent=2, default=str))
    if not torch.get("torch_installed"):
        log.info("torch not installed (core extra absent) — expected on CPU-only prep machines")
    elif torch.get("torch_cuda_available") is False:
        log.info("torch present but CUDA unavailable (CPU-only machine A: expected)")
    return 0


def _torch_info() -> dict:
    info: dict = {"torch_installed": False}
    try:
        import torch

        info.update({
            "torch_installed": True,
            "torch_version": torch.__version__,
            "torch_cuda_available": torch.cuda.is_available(),
            "torch_cuda_devices": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        })
    except ImportError:
        pass
    return info


# ---------------------------------------------------------------- smoke
def cmd_smoke(args, cfg: AspectIRConfig) -> int:
    """Fixture-grade end-to-end run under the network guard. Artifacts are
    labeled FIXTURE and never enter real bundles."""
    import tempfile

    from aspectir.config import CorpusConfig
    from aspectir.pipeline import load_prepared_split
    from aspectir.datasets import audit_splits

    fixtures = FIXTURES
    if not fixtures.exists():
        raise BlockedError(f"fixtures not found at {fixtures}", next_command="run from repo root")

    checks: list[tuple[str, str]] = []
    with tempfile.TemporaryDirectory(prefix="aspectir-smoke-") as tmp, network_guard("smoke"):
        tmp = Path(tmp)
        prepared = tmp / "prepared"
        corpora = [
            CorpusConfig(name="mams_acsa", adapter="mams", domain="restaurant",
                         path="mams/fixture_train.xml"),
            CorpusConfig(name="mams_acsa", adapter="mams", domain="restaurant",
                         path="mams/fixture_test.xml"),
        ]
        outcome = prepare_stage(corpora, data_root=str(fixtures), prepared_dir=prepared)
        outcome_ok = any(o["qrels"] > 0 for o in outcome["outcomes"])
        checks.append(("prepare", "ok" if outcome_ok else "FAILED"))

        docs, anns, queries, qrels = load_prepared_split(prepared, "mams_acsa", "test")
        checks.append(("benchmark", f"{len(docs)} docs, {len(queries)} queries, {len(qrels)} qrels"))

        run_dir = tmp / "run"
        stats = retrieve_stage(prepared_dir=prepared, dataset="mams_acsa", split="test",
                               out_dir=run_dir)
        checks.append(("retrieve+evaluate", f"macro={stats['macro']}"))

        from aspectir.evaluation.metrics import evaluate_run
        from aspectir.schemas import Query

        run = {q: dict(read_trec_run(run_dir / "run.trec").get(q, {}))
               for q in read_trec_run(run_dir / "run.trec")}
        qmap: dict[str, dict[str, int]] = {}
        for qid, did, rel in qrels:
            qmap.setdefault(qid, {})[did] = rel
        m = evaluate_run(run, qmap, ks=(10, min(100, len(docs))))
        # golden check is a PLUMBING check, not a BM25 quality claim: for the
        # food+&service- need, at least one variant must top-1 a relevant doc.
        # (Interesting fixture evidence: "Great food but poor service." actually
        # retrieves the ambience doc first — rare-token "great" beats polarity
        # words. That lexical gap is precisely what this project studies.)
        core_q = [q for q in queries
                  if q.type == "two_aspect_conflict" and q.need_id == "restaurant:food+&service-"]
        top1_ok = (
            any(_rank_first_hit(run.get(q.query_id, {}), qmap.get(q.query_id, {})) for q in core_q)
            if core_q else True
        )
        n_conflict = sum(1 for q in queries if q.type == "two_aspect_conflict")
        checks.append(("golden", f"{n_conflict} conflict queries; food+&service- top1 {'ok' if top1_ok else 'FAILED'}"))

        # training group numerics (numpy)
        from aspectir.training.loss import grouped_contrastive_loss, loss_decreases_sanity
        checks.append(("loss-sanity", "ok" if loss_decreases_sanity() else "FAILED"))

        # bundle export/import round trip (fixture)
        files = BundleFiles()
        for split_dir in sorted(prepared.rglob("qrels.tsv")):
            sd = split_dir.parent
            rel = sd.relative_to(prepared)
            for f in sd.iterdir():
                files.add_path(f"corpora/{rel}/{f.name}", f)
        manifest = build_manifest(files, version="v0-smoke", stats={"fixture": True},
                                  validation_report={"smoke": True}, provenance={}, fixture=True)
        bundle_path = export_bundle(tmp / "bundle.tar.gz", manifest, files, allow_fixture=True)
        rep = import_bundle(bundle_path, tmp / "imported", expect_fixture=True)
        checks.append(("bundle-roundtrip", f"{len(rep.extracted)} files verified"))

        # offline rejection: live mode under offline must raise
        try:
            bad = cfg.model_copy(deep=True)
            bad = bad.model_copy(update={"llm": bad.llm.model_copy(update={"mode": "live", "api_key": "x", "base_url": "http://192.0.2.1/v1"})})
            require_live_prerequisites(bad)
            checks.append(("offline-guard", "FAILED(no-raise)"))
        except ConfigError:
            checks.append(("offline-guard", "ok(rejected live)"))

    for name, status in checks:
        log.info("SMOKE %-22s %s", name, status)
    failed = [n for n, s in checks if "FAILED" in s]
    if failed:
        raise FailedError(f"smoke failures: {failed}")
    log.info("SMOKE PASS — all artifacts FIXTURE-grade")
    return 0


def _rank_first_hit(scores: dict[str, float], qrel: dict[str, int]) -> bool:
    if not scores or not qrel:
        return False
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return ranked and qrel.get(ranked[0][0], 0) > 0


# ---------------------------------------------------------------- prepare
def cmd_prepare(args, cfg: AspectIRConfig) -> int:
    if not cfg.corpora:
        raise BlockedError("config has no corpora; pass --config configs/smoke.yaml",
                           next_command="python -m aspectir prepare --config configs/smoke.yaml")
    outcome = prepare_stage(cfg.corpora, data_root=cfg.data_dir, prepared_dir=cfg.prepared_dir)
    log.info("prepared: %s", json.dumps(outcome["outcomes"], default=str)[:2000])
    return 0


# ---------------------------------------------------------------- retrieve
def cmd_retrieve_dense(args, cfg: AspectIRConfig) -> int:
    from aspectir.evaluation.metrics import evaluate_run
    from aspectir.io_utils import read_qrels_tsv, read_trec_run, write_trec_run
    from aspectir.pipeline import load_prepared_split
    from aspectir.retrieval import (
        SentenceTransformerEncoder,
        build_dense_index,
        detect_qwen,
        rrf_fuse,
    )

    dataset = cfg.corpora[0].name if cfg.corpora else "mams_acsa"
    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        raise BlockedError(f"model dir not found: {model_dir}", next_command="scripts/prefetch.sh")
    docs, _, queries, qrels = load_prepared_split(cfg.prepared_dir, dataset, args.split)

    if args.adapter:
        from aspectir.retrieval import PEFTEmbedder

        encoder = PEFTEmbedder(args.model_dir, args.adapter,
                               qwen_query_instruction=detect_qwen(args.model_dir),
                               device="cuda" if _torch_info().get("torch_cuda_available") else "cpu")
    else:
        encoder = SentenceTransformerEncoder(
            args.model_dir, qwen_query_instruction=detect_qwen(model_dir), batch_size=32)
    index = build_dense_index(docs, encoder)
    run: dict[str, list[tuple[str, float]]] = {}
    q_vecs = encoder.encode_queries([q.text for q in queries])
    for q, v in zip(queries, q_vecs):
        run[q.query_id] = index.search(v)

    label = f"dense-{encoder.name}-{args.split}"
    if args.hybrid_with:
        first = {qid: dict(s) for qid, s in read_trec_run(args.hybrid_with).items()}
        fused = rrf_fuse([first, {qid: dict(s) for qid, s in run.items()}])
        run = {qid: sorted(s.items(), key=lambda kv: (-kv[1], kv[0])) for qid, s in fused.items()}
        label = f"hybrid-{encoder.name}-{args.split}"

    out = Path(args.out) if args.out else Path(cfg.runs_dir) / label.replace(f"-{args.split}", "") / args.split
    out.mkdir(parents=True, exist_ok=True)
    write_trec_run(out / "run.trec", run, tag=label)
    qrels_map: dict[str, dict[str, int]] = {}
    for qid, did, rel in read_qrels_tsv(Path(cfg.prepared_dir) / dataset / args.split / "qrels.tsv"):
        qrels_map.setdefault(qid, {})[did] = rel
    m = evaluate_run({qid: dict(s) for qid, s in run.items()}, qrels_map,
                     ks=(10, min(100, len(docs))))
    (out / "metrics.json").write_text(json.dumps(m.as_dict(), indent=2), encoding="utf-8")
    log.info("%s %s: ndcg@10=%.4f -> %s", label, args.split, m.macro.get("ndcg@10", 0.0), out)
    return 0


def cmd_retrieve(args, cfg: AspectIRConfig) -> int:
    dataset = cfg.corpora[0].name if cfg.corpora else "mams_acsa"
    # evaluate every prepared split of the first corpus
    prepared = Path(cfg.prepared_dir) / dataset
    if not prepared.exists():
        raise BlockedError(f"nothing prepared under {prepared}",
                           next_command="python -m aspectir prepare --config configs/baseline.yaml")
    ran = []
    for split_dir in sorted(p for p in prepared.iterdir() if p.is_dir()):
        stats = retrieve_stage(prepared_dir=cfg.prepared_dir, dataset=dataset,
                               split=split_dir.name, out_dir=Path(cfg.runs_dir) / "bm25" / split_dir.name,
                               k1=cfg.retrieval.bm25_k1, b=cfg.retrieval.bm25_b)
        ran.append((split_dir.name, stats["macro"].get("ndcg@10"), stats["num_queries"]))
        log.info("retrieve %s/%s: docs=%d queries=%d ndcg@10=%.4f",
                 dataset, split_dir.name, stats["num_documents"], stats["num_queries"],
                 stats["macro"].get("ndcg@10", float("nan")))
    if not ran:
        raise FailedError(f"no split directories found under {prepared}")
    return 0


# ---------------------------------------------------------------- evaluate
def cmd_evaluate(args, cfg: AspectIRConfig) -> int:
    raise BlockedError("evaluate reads a stored run; wire after retrieve stage",
                       next_command="python -m aspectir retrieve --config configs/baseline.yaml")


# ---------------------------------------------------------------- bundles
def cmd_export_dataset(args, cfg: AspectIRConfig) -> int:
    version = f"v_{now_iso().replace(':', '').replace('-', '')}"
    out = Path("data") / f"aspectir_dataset_{version}.tar.gz"
    prepared = Path(cfg.prepared_dir)
    files = BundleFiles()
    for p in sorted(prepared.rglob("*")):
        if p.is_file():
            files.add_path(str(p.relative_to(prepared)), p)
    if not files.entries:
        raise BlockedError(f"nothing prepared under {prepared}",
                           next_command="python -m aspectir prepare --config configs/baseline.yaml")
    manifest = build_manifest(files, version=version, stats={"files": len(files.entries)},
                              provenance={"config_fingerprint": "redacted"})
    path = export_bundle(out, manifest, files)
    log.info("bundle written: %s (%d files, %.2f MB)", path, len(files.entries), path.stat().st_size / 1e6)
    return 0


def cmd_import_dataset(args, cfg: AspectIRConfig) -> int:
    path = Path(args.path)
    if not path.exists():
        raise BlockedError(f"bundle not found: {path}",
                           next_command="scripts/transfer.sh push bundle")
    dest = Path(args.dest) if args.dest else Path(cfg.data_dir) / "imported"
    rep = import_bundle(path, dest, expect_fixture=args.expect_fixture)
    log.info("imported bundle %s: %d files, checks=%s",
             rep.manifest.get("bundle_version"), len(rep.extracted),
             json.dumps(rep.checks))
    return 0


# ---------------------------------------------------------------- train
def cmd_train(args, cfg: AspectIRConfig) -> int:
    from aspectir.io_utils import read_jsonl, sha256_file
    from aspectir.training.trainer import train

    dataset = cfg.corpora[0].name if cfg.corpora else "mams_acsa"
    groups_path = Path(cfg.prepared_dir) / dataset / "train" / cfg.training.groups_file
    if not groups_path.exists():
        raise BlockedError(f"training groups missing: {groups_path}",
                           next_command="python -m aspectir mine-negatives --style t1|t2")
    if cfg.training.model_path and not Path(cfg.training.model_path).exists():
        raise BlockedError(f"model path missing: {cfg.training.model_path}",
                           next_command="scripts/prefetch.sh")

    corpus: dict[str, str] = {}
    for split_dir in sorted(Path(cfg.prepared_dir).glob(f"{dataset}/*/corpus.jsonl")):
        for rec in read_jsonl(split_dir):
            corpus[rec["doc_id"]] = rec["text"]
    queries_by_id: dict[str, str] = {}
    for rec in read_jsonl(Path(cfg.prepared_dir) / dataset / "train" / "queries.jsonl"):
        queries_by_id[rec["query_id"]] = rec["text"]

    run_id = args.run_id or f"{dataset}-s{cfg.training.seeds[0] if cfg.training.seeds else 42}-{now_iso().replace(':', '').replace('-', '')}"
    n_steps = 20 if args.pilot else None
    result = train(
        cfg=cfg.training, run_id=run_id, prepared_dir=cfg.prepared_dir, dataset=dataset,
        corpus=corpus, queries_by_id=queries_by_id,
        seed=cfg.training.seeds[0] if cfg.training.seeds else 42,
        dry_run=args.dry_run, run_dir=Path(cfg.runs_dir) / "train" / run_id,
        max_steps=n_steps,
    )
    log.info("train: %s", json.dumps(result, default=str))
    return 0


# ---------------------------------------------------------------- llm
def _open_queue(cfg: AspectIRConfig) -> JobQueue:
    qpath = Path(cfg.cache_dir) / "llm_queue.sqlite"
    qpath.parent.mkdir(parents=True, exist_ok=True)
    return JobQueue(qpath)


def cmd_llm_plan(args, cfg: AspectIRConfig) -> int:
    """Plan teacher paraphrase jobs. Priority: real benchmark needs from the
    prepared dev split (constraints + aliases only — never review text/qrels);
    falls back to a lexicon single-aspect sweep when nothing is prepared."""
    if cfg.llm.mode == "disabled":
        raise BlockedError("LLM_MODE=disabled", next_command="LLM_MODE=mock python -m aspectir llm-plan")
    import json as _json
    from pathlib import Path as _Path

    from aspectir.benchmark.lexicon import AspectLexicon
    from aspectir.llm.tasks import plan_paraphrase_jobs

    domain = cfg.corpora[0].domain if cfg.corpora else "restaurant"
    lexicon = AspectLexicon.load(domain)

    plans: list[dict] = []
    queries_path = _Path(cfg.prepared_dir) / (cfg.corpora[0].name if cfg.corpora else "mams_acsa") / "dev" / "queries.jsonl"
    if queries_path.exists():
        needs: dict[str, list[dict]] = {}
        for line in queries_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                q = _json.loads(line)
                needs.setdefault(q["need_id"], q["constraints"])
        for need_id, constraints in sorted(needs.items()):
            plans.append({
                "need_id": need_id, "domain": domain, "constraints": constraints,
                "aliases": {c["aspect"]: lexicon.aliases(c["aspect"]) for c in constraints},
            })
        source = f"benchmark needs ({queries_path})"
    else:
        for aspect in lexicon.aspects:
            for sent in ("positive", "negative"):
                mark = {"positive": "+", "negative": "-"}[sent]
                plans.append({
                    "need_id": f"{domain}:{aspect}{mark}", "domain": domain,
                    "constraints": [{"aspect": aspect, "sentiment": sent}],
                    "aliases": {aspect: lexicon.aliases(aspect)},
                })
        source = "lexicon fallback sweep"

    limit = cfg.llm.batch_size if cfg.llm.batch_size > 0 else len(plans)
    jobs = plan_paraphrase_jobs(plans[:limit])
    queue = _open_queue(cfg)
    provider = "mock" if cfg.llm.mode == "mock" else provider_identity(cfg.llm.base_url)
    n_new = n_hit = 0
    for j in jobs:
        _, rhash, hit = queue.submit(
            kind=j["kind"], messages=j["messages"], params={"temperature": 0.2},
            input_payload=j["input"], provider=provider, model=cfg.llm.model,
            prompt_version=j["kind"].prompt_version,
        )
        n_hit += int(hit)
        n_new += int(not hit)
    log.info("planned %d jobs from %s (%d new, %d cache hits) provider=%s model=%s",
             len(jobs), source, n_new, n_hit, provider, cfg.llm.model)
    queue.close()
    return 0


def cmd_llm_run(args, cfg: AspectIRConfig) -> int:
    if cfg.llm.mode == "disabled":
        raise BlockedError("LLM_MODE=disabled",
                           next_command="LLM_MODE=mock python -m aspectir llm-run")
    if cfg.llm.mode == "live" and cfg.offline:
        require_live_prerequisites(cfg)  # offline+live → ConfigError, never a network call
    queue = _open_queue(cfg)
    statuses = queue.status()["jobs"]
    if statuses.get("pending", 0) == 0:
        log.info("queue empty")
        queue.close()
        return 0
    if cfg.llm.mode == "live":
        require_live_prerequisites(cfg)

    provider = None
    if cfg.llm.mode == "live":
        provider = OpenAICompatClient(cfg.llm.base_url, cfg.llm.model, cfg.llm.api_key,
                                      timeout=cfg.llm.timeout_seconds,
                                      max_retries=cfg.llm.max_retries)
    else:
        provider = MockProvider()

    budget = TaskBudget(max_requests=cfg.llm.max_requests,
                        max_input_tokens=cfg.llm.max_input_tokens,
                        max_output_tokens=cfg.llm.max_output_tokens)
    stats = run_queue(queue, provider, mode=cfg.llm.mode,  # type: ignore[arg-type]
                      budget=budget, concurrency=cfg.llm.concurrency,
                      max_attempts=cfg.llm.max_retries)
    log.info("llm-run: %s", json.dumps(stats.as_dict()))
    queue.close()
    if stats.auth_stopped:
        raise FailedError("provider auth/config failure — inspect llm-status")
    if stats.failed:
        log.warning("%d jobs failed permanently", stats.failed)
    return 0


def cmd_llm_status(args, cfg: AspectIRConfig) -> int:
    queue = _open_queue(cfg)
    print(json.dumps(queue.status(), indent=2))
    queue.close()
    return 0


def cmd_probe_api(args, cfg: AspectIRConfig) -> int:
    require_live_prerequisites(cfg)
    client = OpenAICompatClient(cfg.llm.base_url, cfg.llm.model, cfg.llm.api_key,
                                timeout=cfg.llm.timeout_seconds)
    result = client.capability_probe()
    log.info("probe: %s", json.dumps(result))
    return 0


# ---------------------------------------------------------------- negatives
def cmd_mine_negatives(args, cfg: AspectIRConfig) -> int:
    """T1: conventional top-BM25 non-positives (topical-only quota, score order).
    T2: taxonomy quotas. Identical positive groups + known-positive filtering."""
    from aspectir.io_utils import write_jsonl
    from aspectir.negatives import mine_negative_groups
    from aspectir.pipeline import load_prepared_split, mine_groups_for_split
    from aspectir.retrieval import BM25Retriever
    from aspectir.training import build_training_groups
    from aspectir.datasets.audit import NEAR_DUP_JACCARD  # noqa: F401 (doc reference)
    from aspectir.schemas import NegativeType

    dataset = args.dataset or (cfg.corpora[0].name if cfg.corpora else "mams_acsa")
    docs, anns, queries, qrels_rows = load_prepared_split(cfg.prepared_dir, dataset, "train")
    qrels: dict[str, list[str]] = {}
    for qid, did, rel in qrels_rows:
        if rel > 0:
            qrels.setdefault(qid, []).append(did)

    retriever = BM25Retriever(docs, k1=cfg.retrieval.bm25_k1, b=cfg.retrieval.bm25_b)
    candidate_scores = {q.query_id: retriever.search(q.text, top_k=100) for q in queries}
    ann_by_doc = {a.doc_id: a for a in anns}

    if args.style == "t1":
        quotas: dict[str, int] = {"polarity_reversal": 0, "partial_satisfaction": 0,
                                  "aspect_substitution": 0, "annotation_missing": 0, "topical": 4}
    elif args.style == "t2":
        quotas = {t: 1 for t in ("polarity_reversal", "partial_satisfaction",
                                 "aspect_substitution", "annotation_missing", "topical")}
    elif args.style == "t2-hard":
        # taxonomy diversity BUT only among the hardest candidates: tests the
        # difficulty-dilution hypothesis behind T1 > T2 (D-017).
        quotas = {t: 1 for t in ("polarity_reversal", "partial_satisfaction",
                                 "aspect_substitution", "annotation_missing", "topical")}
    elif args.style == "a1":  # drop polarity-reversal quota, replace with topical
        quotas = {"polarity_reversal": 0, "partial_satisfaction": 1,
                  "aspect_substitution": 1, "annotation_missing": 1, "topical": 2}
    elif args.style == "a2":  # drop partial-satisfaction quota
        quotas = {"polarity_reversal": 1, "partial_satisfaction": 0,
                  "aspect_substitution": 1, "annotation_missing": 1, "topical": 2}
    else:  # a3: drop aspect-substitution quota
        quotas = {"polarity_reversal": 1, "partial_satisfaction": 1,
                  "aspect_substitution": 0, "annotation_missing": 1, "topical": 2}

    top_n = args.hard_top_n if args.style == "t2-hard" else None
    if top_n is not None:
        candidate_scores = {qid: lst[:top_n] for qid, lst in candidate_scores.items()}

    all_groups = []
    draws = max(1, args.groups_per_query)
    for d in range(draws):
        rotated_scores = {
            qid: lst[d * 7 :] + lst[: d * 7]  # deterministic rotation → fresh negative draws
            for qid, lst in candidate_scores.items()
        }
        mined, _report = mine_negative_groups(
            queries=queries, qrels=qrels, annotations_by_doc=ann_by_doc,
            candidate_scores=rotated_scores, quotas=quotas,  # type: ignore[arg-type]
        )
        mined_by_qid = {g.query_id: g for g in mined}
        groups, _ = build_training_groups(queries, qrels, mined_by_qid)
        if d > 0:  # cycle positives: swap in a different known positive per draw
            new_groups = []
            for g in groups:
                alts = sorted(set(qrels.get(g.query_id, [])) - {g.positive_doc_id})
                if alts:
                    new_groups.append(g.model_copy(
                        update={"positive_doc_id": alts[(d - 1) % len(alts)]}))
                else:
                    new_groups.append(g)
            groups = new_groups
        all_groups.extend(groups)

    # dedupe identical groups (same query/positive/negative set)
    seen: set[str] = set()
    unique_groups = []
    for g in all_groups:
        key = g.model_dump_json()
        if key not in seen:
            seen.add(key)
            unique_groups.append(g)

    out_name = args.out or f"groups_{args.style.replace('-', '_')}.jsonl"
    out_path = Path(cfg.prepared_dir) / dataset / "train" / out_name
    write_jsonl(out_path, [g.model_dump() for g in unique_groups])
    total_negs = sum(len(g.negatives) for g in unique_groups)
    log.info("%s groups: %d (draws=%d, dedup %d) negs/group=%.2f -> %s",
             args.style.upper(), len(unique_groups), draws,
             len(all_groups) - len(unique_groups), total_negs / max(1, len(unique_groups)),
             out_path)
    return 0


# ---------------------------------------------------------------- opinion
def cmd_opinion_eval(args, cfg: AspectIRConfig) -> int:
    from aspectir.benchmark.lexicon import AspectLexicon
    from aspectir.opinion.eval import add_implicit_slice, evaluate_opinion_pairs
    from aspectir.opinion.extractor import LocalNLIScorer, score_documents
    from aspectir.pipeline import load_prepared_split

    dataset = cfg.corpora[0].name if cfg.corpora else "mams_acsa"
    docs, anns, queries, _ = load_prepared_split(cfg.prepared_dir, dataset, args.split)
    lexicon = AspectLexicon.load(cfg.corpora[0].domain if cfg.corpora else "restaurant")

    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        raise BlockedError(f"NLI model dir not found: {model_dir}",
                           next_command="scripts/prefetch.sh")
    log.info("scoring %d docs x %d aspects x 3 sentiments (hypothesis bank %s)",
             len(docs), len(lexicon.aspects), "decl-v1")
    scorer = LocalNLIScorer(model_dir, batch_size=64)
    grid = score_documents(docs_text={d.doc_id: d.text for d in docs},
                           aspects=list(lexicon.aspects),
                           sentiments=["positive", "negative", "neutral"],
                           scorer=scorer)

    predicted: dict[str, list[tuple[str, str]]] = {}
    for d in docs:
        pairs = [(a, s) for a in lexicon.aspects for s in ("positive", "negative", "neutral")
                 if (grid.get(d.doc_id, a, s) or 0.0) >= args.threshold]
        predicted[d.doc_id] = pairs

    gold = {a.doc_id: a for a in anns}
    report = evaluate_opinion_pairs(gold, predicted)
    report = add_implicit_slice(report, gold, predicted)
    payload = report.as_dict() | {"split": args.split, "dataset": dataset,
                                  "threshold": args.threshold, "model_dir": str(model_dir)}
    out = Path(args.out) if args.out else Path(cfg.runs_dir) / "opinion" / f"{dataset}_{args.split}_pairs.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    grid_path = out.with_name(out.stem + "_grid.json")
    grid.save(grid_path)
    log.info("opinion pair F1: micro=%.4f macro=%.4f coverage=%.3f -> %s",
             report.micro_f1, report.macro_f1, report.coverage, out)
    log.info("implicit-doc slice: %s", report.slices.get("implicit_docs"))
    return 0


def cmd_rerank_qwen(args, cfg: AspectIRConfig) -> int:
    """B5 generic reranker baseline — same pool discipline as O* comparisons."""
    from aspectir.io_utils import read_qrels_tsv, read_trec_run
    from aspectir.pipeline import load_prepared_split
    from aspectir.reranking import rerank_run

    dataset = cfg.corpora[0].name if cfg.corpora else "mams_acsa"
    docs, anns, queries, qrels_rows = load_prepared_split(cfg.prepared_dir, dataset, args.split)
    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        raise BlockedError(f"reranker model not found: {model_dir}", next_command="scripts/prefetch.sh")
    first = read_trec_run(args.run)

    result = rerank_run(
        model_dir=model_dir,
        first_stage_run=first,
        query_texts={q.query_id: q.text for q in queries},
        doc_texts={d.doc_id: d.text for d in docs},
        top_k=args.top_k, device=args.device, batch_size=args.batch_size,
        adapter_dir=args.adapter,
        dtype=args.dtype,
    )
    run = {qid: sorted(s.items(), key=lambda kv: (-kv[1], kv[0])) for qid, s in result.scores.items()}

    from aspectir.evaluation.metrics import evaluate_run
    from aspectir.io_utils import write_trec_run

    qrels_map: dict[str, dict[str, int]] = {}
    for qid, did, rel in qrels_rows:
        qrels_map.setdefault(qid, {})[did] = rel
    m = evaluate_run({qid: dict(s) for qid, s in result.scores.items()}, qrels_map,
                     ks=(10, min(100, len(docs))))
    name = f"qwen-rerank-{Path(model_dir).name}" + ("-ft" if args.adapter else "") + f"-{args.split}"
    out = Path(args.out) if args.out else Path(cfg.runs_dir) / "qwen_rerank" / Path(model_dir).name / args.split
    out.mkdir(parents=True, exist_ok=True)
    write_trec_run(out / "run.trec", run, tag=name)
    (out / "metrics.json").write_text(json.dumps(m.as_dict(), indent=2), encoding="utf-8")
    log.info("%s: %d pairs, ndcg@10=%.4f -> %s", name, result.num_pairs,
             m.macro.get("ndcg@10", 0.0), out)
    return 0


def cmd_rerank(args, cfg: AspectIRConfig) -> int:
    if args.grid is None:
        raise BlockedError("rerank requires --grid (opinion score grid)",
                           next_command="python -m aspectir opinion-eval --split dev --model-dir ...")
    from aspectir.benchmark.lexicon import AspectLexicon
    from aspectir.opinion.extractor import DocOpinionScores
    from aspectir.pipeline import load_prepared_split
    from aspectir.reranking.stage import evaluate_rerank, rerank_stage

    dataset = cfg.corpora[0].name if cfg.corpora else "mams_acsa"
    docs, anns, queries, qrels = load_prepared_split(cfg.prepared_dir, dataset, args.split)
    lexicon = AspectLexicon.load(cfg.corpora[0].domain if cfg.corpora else "restaurant")

    from aspectir.io_utils import read_trec_run

    first = {qid: dict(scores) for qid, scores in read_trec_run(args.run).items()}
    grid = DocOpinionScores.load(args.grid)
    if grid.fixture_grade:
        log.warning("FIXTURE-GRADE opinion grid — results are not real evidence")
    result = rerank_stage(first_stage_run=first, queries=queries, grid=grid,
                          lexicon=lexicon, lam=args.lam, agg=args.agg,
                          track=args.track,  # type: ignore[arg-type]
                          normalization=getattr(args, "normalization", "minmax"))
    qrels_map: dict[str, dict[str, int]] = {}
    for qid, did, rel in qrels:
        qrels_map.setdefault(qid, {})[did] = rel
    payload = evaluate_rerank(result, qrels_map, ks=(10, min(100, len(docs))))
    out = Path(args.out) if args.out else Path(cfg.runs_dir) / "rerank" / f"{dataset}_{args.split}_lam{args.lam}_{args.agg}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log.info("rerank(%s lam=%.2f agg=%s norm=%s): ndcg@10=%.4f parse_failures=%d -> %s",
             args.track, args.lam, args.agg, payload["normalization"],
             payload["macro"].get("ndcg@10", 0.0),
             payload["parse_failures"], out)
    return 0
