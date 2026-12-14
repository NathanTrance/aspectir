"""Training group assembly: queries + qrels + mined negatives → pairs.jsonl).

False-negative protection: a document known positive for ANY variant of the
same need is excluded from the negative pool (positives are matched per need,
not per paraphrase).
"""

from __future__ import annotations

from dataclasses import dataclass

from aspectir.schemas import Query, TrainingGroup


@dataclass
class GroupBuildReport:
    groups: int = 0
    total_negatives: int = 0
    removed_false_negatives: int = 0

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def build_training_groups(
    queries: list[Query],
    qrels: dict[str, list[str]],
    mined: dict[str, TrainingGroup],  # query_id -> group
) -> tuple[list[TrainingGroup], GroupBuildReport]:
    positives_by_need: dict[str, set[str]] = {}
    for q in queries:
        positives_by_need.setdefault(q.need_id, set()).update(qrels.get(q.query_id, []))

    report = GroupBuildReport()
    groups: list[TrainingGroup] = []

    for q in queries:
        group = mined.get(q.query_id)
        if group is None:
            continue
        forbidden = positives_by_need.get(q.need_id, set()) | {group.positive_doc_id}
        kept = [n for n in group.negatives if n.doc_id not in forbidden]
        report.removed_false_negatives += len(group.negatives) - len(kept)
        report.groups += 1
        report.total_negatives += len(kept)
        groups.append(TrainingGroup(
            query_id=q.query_id, positive_doc_id=group.positive_doc_id, negatives=kept,
        ))
    return groups, report
