"""Deterministic ontology parser: natural-language query -> constraints.

Scope (honest): parses template-style aspect-sentiment queries built by THIS
project's template_v1 renderer plus common paraphrase patterns over lexicon
aliases. If parsing fails, callers must fall back to first-stage ranking and
REPORT the failure — never silently use gold constraints.

Coverage on our own template set is expected 100%; on free paraphrases it is
measured and reported (parser exact set-match metric, spec §8).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from aspectir.benchmark.lexicon import AspectLexicon
from aspectir.schemas import Constraint, Query

_POS = r"(positive|great|good|excellent|delicious|praising|praised|fantastic|amazing|friendly|wonderful|nice|decent|impressive)"
_NEG = r"(negative|poor|bad|terrible|bland|rude|criticized|poorly|horrendous|awful|disappointing)"
_NEU = r"(neutral|average|okay|ok|so-so)"


@dataclass
class ParseResult:
    constraints: list[Constraint] = field(default_factory=list)
    ok: bool = False
    pattern: str = ""


@dataclass
class ParserStats:
    total: int = 0
    exact: int = 0
    failed: int = 0
    failures: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"total": self.total, "exact": self.exact, "failed": self.failed,
                "failure_examples": self.failures[:10]}


def _alias_pattern(lexicon: AspectLexicon) -> re.Pattern[str]:
    aliases = sorted(
        {a for aspect in lexicon.aspects for a in lexicon.aliases(aspect)},
        key=len, reverse=True,
    )
    return re.compile(r"\b(" + "|".join(re.escape(a) for a in aliases) + r")\b", re.IGNORECASE)


def _pos_in_text(text: str, aspect: str, lo: int, hi: int, lexicon: AspectLexicon) -> bool:
    """True if any alias of `aspect` occurs inside text[lo:hi]."""
    span = text[lo:hi].lower()
    return any(a in span for a in lexicon.aliases(aspect))


def parse_query(text: str, lexicon: AspectLexicon) -> ParseResult:
    """Greedy left-to-right: sentiment word binds to the NEAREST following or
    preceding aspect alias; bare alias => aspect-only constraint."""
    alias_re = _alias_pattern(lexicon)
    sent_re = re.compile(rf"\b(?P<pol>{_POS}|{_NEG}|{_NEU})\b", re.IGNORECASE)

    aspects: list[tuple[int, str]] = [(m.start(), lexicon.canonical(m.group(0).lower()))
                                      for m in alias_re.finditer(text)]
    sentiments: list[tuple[int, str]] = []
    for m in sent_re.finditer(text):
        word = m.group("pol").lower()
        pol = ("positive" if re.fullmatch(_POS, word) else
               "negative" if re.fullmatch(_NEG, word) else "neutral")
        sentiments.append((m.start(), pol))

    if not aspects:
        return ParseResult(ok=False)

    taken_aspects: set[int] = set()
    constraints: list[Constraint] = []
    for a_pos, aspect in aspects:
        # nearest unclaimed sentiment word
        best = None
        best_dist = None
        for s_pos, pol in sentiments:
            dist = abs(s_pos - a_pos)
            if best_dist is None or dist < best_dist:
                best, best_dist = (s_pos, pol), dist
        if best is not None and best_dist is not None and best_dist <= 40:
            s_pos, pol = best
            sentiments = [s for s in sentiments if s[0] != s_pos]
            constraints.append(Constraint(aspect=aspect, sentiment=pol))
        else:
            constraints.append(Constraint(aspect=aspect, sentiment=None))

    # de-dup identical (aspect, sentiment)
    seen: set[tuple[str, str | None]] = set()
    unique: list[Constraint] = []
    for c in constraints:
        if (c.aspect, c.sentiment) not in seen:
            seen.add((c.aspect, c.sentiment))
            unique.append(c)
    # 'both A and B' correlative: exactly one shared sentiment word propagates
    # to every aspect-only constraint inside the correlative span (covers the
    # template_v1 same-polarity variant "Reviews praising both X and Y.").
    both_re = re.compile(r"\bboth\b(.*)\band\b(.*)", re.IGNORECASE | re.DOTALL)
    m = both_re.search(text)
    if m is not None:
        bound_pols = {c.sentiment for c in unique if c.sentiment is not None}
        if len(bound_pols) == 1:
            shared = bound_pols.pop()
            span_lo, span_hi = m.start(), m.end(2)
            unique = [
                (Constraint(aspect=c.aspect, sentiment=shared)
                 if c.sentiment is None and _pos_in_text(text, c.aspect, span_lo, span_hi, lexicon)
                 else c)
                for c in unique
            ]

    if len(unique) != len({c.aspect for c in unique}):
        return ParseResult(ok=False)  # ambiguous double-aspect parse
    return ParseResult(constraints=unique, ok=True, pattern="alias+nearest-sentiment")


def evaluate_parser(queries: list[Query], lexicon: AspectLexicon) -> ParserStats:
    """Exact set-match of parsed constraints against gold query constraints."""
    stats = ParserStats()
    for q in queries:
        stats.total += 1
        parsed = parse_query(q.text, lexicon)
        want = {(c.aspect, c.sentiment) for c in q.constraints}
        got = {(c.aspect, c.sentiment) for c in parsed.constraints}
        if parsed.ok and want == got:
            stats.exact += 1
        else:
            stats.failed += 1
            if len(stats.failures) < 10:
                stats.failures.append(q.query_id)
    return stats
