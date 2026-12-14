"""Prepare/benchmark/retrieve/mine pipeline stages shared by CLI + smoke.

Prepared layout (machine A → bundle → machine B):

  prepared_dir/
    <dataset>/<split>/corpus.jsonl
    <dataset>/<split>/annotations.jsonl
    <dataset>/<split>/queries.jsonl
    <dataset>/<split>/qrels.tsv
    <dataset>/<split>/groups.jsonl          (train only)
    <dataset>/<split>/stats.json
    audit.json
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aspectir.benchmark import build_benchmark
from aspectir.benchmark.lexicon import AspectLexicon
from aspectir.datasets import ACOSAdapter, MAMSAdapter, audit_splits
from aspectir.datasets.base import IngestResult
from aspectir.evaluation.metrics import evaluate_run
from aspectir.io_utils import (
    canonical_json,
    write_jsonl,
    write_qrels_tsv,
    write_trec_run,
)
from aspectir.negatives import mine_negative_groups
from aspectir.retrieval import BM25Retriever
from aspectir.schemas import Split
from aspectir.training import build_training_groups

log = logging.getLogger(__name__)

ADAPTERS = {"mams": MAMSAdapter, "acos": ACOSAdapter}


@dataclass
class PrepareOutcome:
    dataset: str
    split: Split
    documents: int = 0
    queries: int = 0
    qrels: int = 0
    groups: int = 0
    warnings: list[str] = field(default_factory=list)


def ingest_corpus(cfg_corpus: Any, data_root: str | Path) -> IngestResult:
    lexicon = AspectLexicon.load(cfg_corpus.domain)
    adapter_cls = ADAPTERS.get(cfg_corpus.adapter)
    if adapter_cls is None:
        raise ValueError(f"unknown adapter {cfg_corpus.adapter!r}")
    adapter = adapter_cls(domain=cfg_corpus.domain, lexicon=lexicon,
                          dataset_name=cfg_corpus.name)
    path = Path(cfg_corpus.path)
    if not path.is_absolute():
        path = Path(data_root) / path
    if not path.exists():
        raise FileNotFoundError(f"corpus file not found: {path}")
    return adapter.ingest(path)


def ingest_all(corpora_cfgs: list[Any], data_root: str | Path) -> list[IngestResult]:
    # collect per-file results
    results: dict[str, list[IngestResult]] = {}
    for cc in corpora_cfgs:
        r = ingest_corpus(cc, data_root)
        results.setdefault(cc.name, []).append(r)
    merged: list[IngestResult] = []
    for name, parts in results.items():
        base = parts[0]
        for p in parts[1:]:
            base.corpus.extend(p.corpus)
            base.annotations.extend(p.annotations)
            base.warnings.extend(p.warnings)
            if base.source_revision and p.source_revision and base.source_revision != p.source_revision:
                base.source_revision = ";".join(sorted({base.source_revision, p.source_revision}))
        merged.append(base)
    return merged


def write_prepared_split(out_root: Path, bench, groups=None, extra_stats: dict | None = None) -> PrepareOutcome:
    split_dir = out_root / bench.dataset / bench.split
    split_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(split_dir / "corpus.jsonl", [d.model_dump() for d in bench.documents])
    write_jsonl(split_dir / "annotations.jsonl", [a.model_dump() for a in bench.annotations])
    write_jsonl(split_dir / "queries.jsonl", [q.model_dump() for q in bench.queries])
    write_qrels_tsv(split_dir / "qrels.tsv", bench.qrels)

    groups_payload: list[dict] = []
    if groups:
        groups_payload = [g.model_dump() for g in groups]
        write_jsonl(split_dir / "groups.jsonl", groups_payload)

    stats = {
        "dataset": bench.dataset,
        "split": bench.split,
        "documents": len(bench.documents),
        "annotated_documents": len(bench.annotations),
        "queries": len(bench.queries),
        "needs": len({q.need_id for q in bench.queries}),
        "qrel_pairs": len(bench.qrels),
        "excluded_needs_zero_positives": len(bench.excluded_needs),
        "sparsity_notes": bench.sparsity_notes,
    }
    if extra_stats:
        stats.update(extra_stats)
    (split_dir / "stats.json").write_text(canonical_json(stats), encoding="utf-8")
    return PrepareOutcome(
        dataset=bench.dataset,
        split=bench.split,  # type: ignore[arg-type]
        documents=stats["documents"],
        queries=stats["queries"],
        qrels=stats["qrel_pairs"],
        groups=len(groups_payload),
    )


def prepare_stage(
    corpora_cfgs: list[Any],
    *,
    data_root: str | Path,
    prepared_dir: str | Path,
    min_positives: int = 1,
) -> dict[str, Any]:
    prepared_dir = Path(prepared_dir)
    results = ingest_all(corpora_cfgs, data_root)
    outcomes: list[dict[str, Any]] = []
    audit_total: dict[str, Any] = {}

    for res in results:
        corpus, annotations, audit = audit_splits(res.corpus, res.annotations, dataset=res.dataset)
        audit_total[res.dataset] = audit.as_dict()
        lexicon = AspectLexicon.load(res.domain)

        by_split: dict[str, list[int]] = {}
        for i, d in enumerate(corpus):
            by_split.setdefault(d.split, []).append(i)

        for split, idxs in by_split.items():
            docs = [corpus[i] for i in idxs]
            anns = [a for a in annotations if a.doc_id in {d.doc_id for d in docs}]
            bench = build_benchmark(
                dataset=res.dataset, domain=res.domain, split=split,  # type: ignore[arg-type]
                documents=docs, annotations=anns, lexicon=lexicon,
                min_positives=min_positives,
            )
            groups = None
            if split == "train":
                groups, mrep = mine_groups_for_split(bench, anns, lexicon)
                outcomes_extra = {"negative_mining": mrep.as_dict()}
            else:
                outcomes_extra = {}
            outcome = write_prepared_split(prepared_dir, bench, groups=groups, extra_stats=outcomes_extra)
            outcome.warnings = res.warnings
            outcomes.append({
                "dataset": outcome.dataset, "split": outcome.split,
                "documents": outcome.documents, "queries": outcome.queries,
                "qrels": outcome.qrels, "groups": outcome.groups,
                "warnings": res.warnings,
            })

    (prepared_dir / "audit.json").write_text(canonical_json(audit_total), encoding="utf-8")
    return {"outcomes": outcomes, "audit": audit_total}


def mine_groups_for_split(bench, annotations, lexicon):
    ann_by_doc = {a.doc_id: a for a in annotations}
    retriever = BM25Retriever(bench.documents)

    qrels_by_query: dict[str, list[str]] = {}
    for qid, did, rel in bench.qrels:
        if rel > 0:
            qrels_by_query.setdefault(qid, []).append(did)

    candidate_scores: dict[str, list[tuple[str, float]]] = {}
    for q in bench.queries:
        ranked = retriever.search(q.text, top_k=100)
        candidate_scores[q.query_id] = [t for t in ranked]

    mined, report = mine_negative_groups(
        queries=bench.queries,
        qrels=qrels_by_query,
        annotations_by_doc=ann_by_doc,
        candidate_scores=candidate_scores,
    )
    mined_by_qid = {g.query_id: g for g in mined}
    groups, _ = build_training_groups(bench.queries, qrels_by_query, mined_by_qid)
    return groups, report


def load_prepared_split(prepared_dir: str | Path, dataset: str, split: str):
    from aspectir.io_utils import read_jsonl, read_qrels_tsv, read_trec_run  # local import symmetry
    from aspectir.schemas import DocAnnotations, Document, Query

    d = Path(prepared_dir) / dataset / split
    docs = [Document.model_validate(r) for r in read_jsonl(d / "corpus.jsonl")]
    anns = [DocAnnotations.model_validate(r) for r in read_jsonl(d / "annotations.jsonl")]
    queries = [Query.model_validate(r) for r in read_jsonl(d / "queries.jsonl")]
    qrels = read_qrels_tsv(d / "qrels.tsv")
    return docs, anns, queries, qrels


def retrieve_stage(
    *,
    prepared_dir: str | Path,
    dataset: str,
    split: str,
    out_dir: str | Path,
    k1: float = 1.5,
    b: float = 0.75,
) -> dict[str, Any]:
    docs, _, queries, qrels = load_prepared_split(prepared_dir, dataset, split)
    retriever = BM25Retriever(docs, k1=k1, b=b)
    run: dict[str, list[tuple[str, float]]] = {}
    for q in queries:
        rank_list = retriever.search(q.text)
        run[q.query_id] = rank_list
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_trec_run(out_dir / "run.trec", run, tag=f"bm25-{dataset}-{split}")

    qrels_map: dict[str, dict[str, int]] = {}
    for qid, did, rel in qrels:
        qrels_map.setdefault(qid, {})[did] = rel

    metrics = evaluate_run({qid: dict(scores) for qid, scores in run.items()}, qrels_map,
                           ks=(10, min(100, max(1, len(docs)))))
    (out_dir / "metrics.json").write_text(canonical_json(metrics.as_dict()), encoding="utf-8")
    return {"num_documents": len(docs), "num_queries": len(queries), "macro": metrics.macro,
            "small_pool_queries": metrics.num_queries and len(metrics.small_pool_queries)}
