"""ACOS TSV adapter (Restaurant-ACOS / Laptop-ACOS) — VERIFIED format.

Real format (github.com/NUSTM/ACOS, data/*/X_quad_{train,dev,test}.tsv):

  sentence TAB quad [TAB quad]...
  quad := aspect_span category sentiment opinion_span
    - spans are TOKEN indices "start,end" ("-1,-1" = implicit/absent)
    - sentiment ints: 0=negative, 1=neutral, 2=positive
    - categories are SemEval-style facets: FOOD#QUALITY, SUPPORT#PRICE ...

Span strings are preserved verbatim in RawSpan/DocAnnotations fields and are
TOKEN indices, not character offsets (unlike MAMS) — do not mix them in any
offset-based processing. Source revision = file SHA-256.
"""

from __future__ import annotations

from pathlib import Path

from aspectir.benchmark.lexicon import AspectLexicon
from aspectir.datasets.base import IngestResult, split_from_name
from aspectir.ids import source_group_for, text_hash
from aspectir.io_utils import sha256_file
from aspectir.schemas import DocAnnotations, Document, Opinion

_POLARITY = {0: "negative", 1: "neutral", 2: "positive",  # ACOS Readme, verified
             "0": "negative", "1": "neutral", "2": "positive"}

_SPAN_SPLIT = "\t"


class ACOSAdapter:
    dataset = "acos"

    def __init__(self, domain: str, lexicon: AspectLexicon, dataset_name: str | None = None):
        self.domain = domain
        self.lexicon = lexicon
        self.dataset = dataset_name or f"acos_{domain}"

    def ingest(self, path: str | Path, split: str | None = None) -> IngestResult:
        path = Path(path)
        split = split_from_name(split or _guess_split(path.name))
        result = IngestResult(dataset=self.dataset, domain=self.domain, split=split,
                              source_revision=f"sha256:{sha256_file(path)}")

        seen_ids: set[str] = set()
        with open(path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                parts = line.split(_SPAN_SPLIT)
                if len(parts) < 2:
                    result.extend_warning(f"line {line_no}: no quads, skipped")
                    continue
                text = parts[0].strip()
                if not text:
                    result.extend_warning(f"line {line_no}: empty sentence, skipped")
                    continue

                sid = text_hash(text)
                doc_id = f"{self.dataset}:{split}:{sid}"
                if doc_id in seen_ids:
                    result.extend_warning(f"line {line_no}: duplicate sentence; kept first")
                    continue
                seen_ids.add(doc_id)

                opinions: list[Opinion] = []
                unmapped: list[str] = []
                for qi, quad_raw in enumerate(parts[1:]):
                    fields = quad_raw.split()
                    if len(fields) != 4:
                        result.extend_warning(f"{doc_id}: malformed quad {quad_raw!r}, skipped")
                        continue
                    asp_span, category, sent_raw, opn_span = fields
                    pol = _POLARITY.get(sent_raw)
                    if pol is None:
                        result.extend_warning(
                            f"{doc_id}: unknown sentiment {sent_raw!r}, skipped quad")
                        continue
                    implicit_asp = asp_span == "-1,-1"
                    implicit_opn = opn_span == "-1,-1"
                    canonical = self.lexicon.canonical(category)
                    if canonical is None:
                        unmapped.append(category)
                    opinions.append(Opinion(
                        aspect=canonical or None,
                        category_raw=category,
                        sentiment=pol,  # type: ignore[arg-type]
                        # token-index spans, preserved verbatim (NOT char offsets)
                        aspect_span=asp_span if not implicit_asp else None,
                        opinion_span=opn_span if not implicit_opn else None,
                        implicit_aspect=implicit_asp or None,
                        implicit_opinion=implicit_opn or None,
                    ))
                if not opinions:
                    result.extend_warning(f"{doc_id}: zero valid quads")
                for u in sorted(set(unmapped)):
                    result.extend_warning(f"{doc_id}: unmapped category {u!r} kept raw")

                aspects_pol: dict[str, set[str]] = {}
                for o in opinions:
                    if o.aspect:
                        aspects_pol.setdefault(o.aspect, set()).add(o.sentiment)
                ambiguous = any({"positive", "negative"} <= pols for pols in aspects_pol.values())

                result.corpus.append(Document(
                    doc_id=doc_id, dataset=self.dataset, domain=self.domain, split=split,
                    text=text, source_group=source_group_for(self.dataset, sid),
                ))
                result.annotations.append(DocAnnotations(
                    doc_id=doc_id, opinions=opinions, ambiguous=ambiguous,
                ))
        return result


def _guess_split(filename: str) -> str:
    n = filename.lower()
    for cand in ("train", "val", "dev", "valid", "test"):
        if cand in n:
            return cand
    raise ValueError(f"cannot infer split from filename {filename!r}; pass split= explicitly")
