"""Structured hard-negative mining (PROJECT_SPEC §7).

Taxonomy with deterministic precedence for ambiguous candidates:
  1. polarity_reversal   — every required aspect annotated, ZERO pairs
                           satisfied, ≥1 aspect explicitly opposed.
  2. partial_satisfaction— some (but not all) requested pairs satisfied.
  3. aspect_substitution — no pairs satisfied, not reversal; ≥1 required
                           aspect absent entirely, AND some *other* aspect
                           carries the polarity requested for the missing one.
  4. annotation_missing  — required aspect annotated but requested opinion
                           neither satisfied nor explicitly opposed
                           (e.g. neutral), or annotation absent while topic
                           is lexically close.
  5. topical             — everything else eligible (near-topic candidates).

One-constraint queries can never be partial_satisfaction.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from aspectir.schemas import (
    Constraint,
    DocAnnotations,
    Negative,
    NegativeType,
    Query,
    TrainingGroup,
)

_PRECEDENCE: tuple[NegativeType, ...] = (
    "polarity_reversal",
    "partial_satisfaction",
    "aspect_substitution",
    "annotation_missing",
    "topical",
)

_OPPOSITE = {"positive": "negative", "negative": "positive"}


@dataclass
class Candidate:
    doc_id: str
    score: float


@dataclass
class MiningReport:
    distribution: dict[str, int] = field(default_factory=dict)
    quota_relaxations: list[str] = field(default_factory=list)
    excluded_known_positives: int = 0
    coverage: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "distribution": self.distribution,
            "quota_relaxations": self.quota_relaxations,
            "excluded_known_positives": self.excluded_known_positives,
            "coverage": self.coverage,
        }


def classify_candidate(
    constraints: list[Constraint], ann: DocAnnotations
) -> NegativeType:
    pairs = [(c.aspect, c.sentiment) for c in constraints]
    aspects = {a for a, _ in pairs}

    satisfied = {
        (a, s) for a, s in pairs
        if s is not None and s in ann.polarities_for(a)
    }
    aspect_only_satisfied = {
        (a, s) for a, s in pairs if s is None and ann.polarities_for(a)
    }
    satisfied |= aspect_only_satisfied

    annotated_aspects = ann.aspects()
    # only positive/negative have an opposite; neutral is neither satisfied nor opposed
    explicitly_opposed = any(
        s in ("positive", "negative") and _OPPOSITE[s] in ann.polarities_for(a)
        for a, s in pairs
    )
    all_aspects_annotated = aspects <= annotated_aspects

    if not satisfied and all_aspects_annotated and explicitly_opposed:
        return "polarity_reversal"
    if 0 < len(satisfied) < len(pairs):
        return "partial_satisfaction"
    if not satisfied:
        missing = aspects - annotated_aspects
        if missing:
            # aspect substitution keeps the query's shape: for multi-aspect
            # queries at least one requested aspect must still be annotated
            # (food+&service- vs service-+ambience+). A doc missing EVERY
            # requested aspect is topical, not substitution. Single-aspect
            # queries: any other aspect carrying the wanted polarity counts.
            all_missing = missing == aspects
            if not (all_missing and len(pairs) > 1):
                wanted_pols = {s for a, s in pairs if a in missing and s is not None}
                other_aspects = annotated_aspects - aspects
                if any(
                    pol in ann.polarities_for(other)
                    for other in other_aspects
                    for pol in wanted_pols
                ):
                    return "aspect_substitution"
        # required aspects (or topic) present but opinions absent/mismatched
        if annotated_aspects & aspects:
            for a in aspects:
                pols = ann.polarities_for(a)
                if pols and pols <= {"neutral"}:
                    return "annotation_missing"
        return "annotation_missing" if annotated_aspects & aspects else "topical"
    return "topical"


def mine_negative_groups(
    *,
    queries: list[Query],
    qrels: dict[str, list[str]],  # query_id -> positive doc_ids (ALL known)
    annotations_by_doc: dict[str, DocAnnotations],
    candidate_scores: dict[str, list[tuple[str, float]]],  # query_id -> [(doc_id, score)] desc
    quotas: dict[NegativeType, int] | None = None,
    fallback_topical: int = 2,
) -> tuple[list[TrainingGroup], MiningReport]:
    """Build training groups with structured negatives.

    Known positives (for the query across ALL needs/paraphrases) are filtered
    out of every candidate pool first — including items that are another
    query's positive under the same need signature.
    """
    quotas = quotas or {
        "polarity_reversal": 1,
        "partial_satisfaction": 1,
        "aspect_substitution": 1,
        "annotation_missing": 1,
        "topical": 1,
    }
    report = MiningReport()
    groups: list[TrainingGroup] = []

    # positives per NEED (a doc positive for any variant is a false negative
    # for every variant of that need)
    positives_by_need: dict[str, set[str]] = {}
    for q in queries:
        positives_by_need.setdefault(q.need_id, set()).update(qrels.get(q.query_id, []))

    for q in queries:
        if not qrels.get(q.query_id):
            continue
        positive = sorted(qrels[q.query_id])[0]
        ann_pos = annotations_by_doc.get(positive)
        if ann_pos is None:
            continue

        forbidden = positives_by_need[q.need_id]
        cands = candidate_scores.get(q.query_id, [])
        pool = [(d, s) for d, s in cands if d not in forbidden]
        report.excluded_known_positives += len(cands) - len(pool)

        picked: list[tuple[NegativeType, str]] = []
        counts: dict[str, int] = {t: 0 for t in _PRECEDENCE}
        for doc_id, score in sorted(pool, key=lambda x: (-x[1], x[0])):
            ann = annotations_by_doc.get(doc_id)
            if ann is None:
                continue
            ntype = classify_candidate(q.constraints, ann)
            label: NegativeType = ntype  # mutually exclusive by construction
            if counts[label] < quotas.get(label, 0):
                counts[label] += 1
                picked.append((label, doc_id))
            if all(counts.get(t, 0) >= quotas.get(t, 0) for t in quotas):
                break

        # fill unused budget with best remaining topical negatives
        seen = {d for _, d in picked}
        if len(picked) < sum(quotas.values()) and fallback_topical > 0:
            for doc_id, score in sorted(pool, key=lambda x: (-x[1], x[0])):
                if len(picked) >= sum(quotas.values()) or fallback_topical <= 0:
                    break
                if doc_id in seen:
                    continue
                picked.append(("topical", doc_id))
                seen.add(doc_id)
                fallback_topical -= 1
            if any(counts[t] == 0 for t in _PRECEDENCE if quotas.get(t)):
                report.quota_relaxations.append(
                    f"{q.query_id}: some negative types unavailable; filled with topical"
                )

        for t, c in counts.items():
            report.distribution[t] = report.distribution.get(t, 0) + c

        groups.append(TrainingGroup(
            query_id=q.query_id,
            positive_doc_id=positive,
            negatives=[Negative(doc_id=d, type=t, source="real") for t, d in picked],
        ))

    total = sum(report.distribution.values()) or 1
    report.coverage = {t: round(report.distribution.get(t, 0) / total, 4) for t in _PRECEDENCE}
    return groups, report
