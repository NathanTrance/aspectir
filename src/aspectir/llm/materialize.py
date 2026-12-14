"""Materialize validated teacher paraphrases into a labeled query track.

Emits `queries_llm.jsonl`: teacher paraphrases as a SEPARATE track with their
own query ids under the SAME need ids. Never mixed into the deterministic
benchmark; qrels derive only from gold annotations + constraints.
"""

from __future__ import annotations

from aspectir.ids import need_id_for
from aspectir.llm.base import TaskKind
from aspectir.llm.queue import JobQueue
from aspectir.schemas import Constraint, Query, Split


def materialize_paraphrases(queue: JobQueue, *, split: Split = "dev") -> list[Query]:
    jobs = queue.done_jobs(TaskKind.query_paraphrase)
    out: list[Query] = []
    per_need: dict[str, int] = {}
    for job in jobs:
        result = job.get("response") or {}
        if result.get("fixture_grade"):
            continue  # mock outputs never enter the teacher track
        cons = [Constraint.model_validate(c) for c in job["input"]["constraints"]]
        need_id = need_id_for("restaurant", cons)
        n_prior = per_need.get(need_id, 0)
        for j, item in enumerate(result.get("items", [])):
            if len(cons) == 2:
                kind = ("two_aspect_conflict" if len({c.sentiment for c in cons}) > 1
                        else "two_aspect_same")
            else:
                kind = "single_aspect_polarity" if cons[0].sentiment else "aspect_only"
            out.append(Query(
                query_id=f"qllm:{split}:{len(out):04d}",
                need_id=need_id,
                dataset="mams_acsa",
                split=split,
                text=item["text"],
                constraints=cons,
                type=kind,  # type: ignore[arg-type]
                variant=f"teacher_paraphrase_{n_prior + j}",
                provenance="teacher/deepseek-v4.1-flash/decl-prompt-v1",
            ))
        per_need[need_id] = n_prior + len(result.get("items", []))
    return out
