"""MAMS-ACSA XML adapter.

Expected per-split XML (modeled on github.com/siat-nlp/MAMS-for-ABSA):

  <Sentences>
    <sentence id="827">
      <text>The food was delicious ...</text>
      <aspectTerms>
        <aspectTerm term="food" polarity="positive" from="4" to="8"/>
      </aspectTerms>
      <aspectCategories>
        <aspectCategory category="food" polarity="positive"/>
      </aspectCategories>
    </sentence>
  </Sentences>

The sentence-level ``aspectCategories`` are authoritative for (aspect,
polarity); ``aspectTerms`` are preserved verbatim in ``raw_terms`` (with
offsets) without inventing term→category mappings. FORMAT ASSUMPTIONS ARE
FLAGGED UNVERIFIED until the real snapshot is downloaded and hash-checked (P1).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from aspectir.benchmark.lexicon import AspectLexicon
from aspectir.datasets.base import IngestResult, split_from_name
from aspectir.ids import source_group_for, text_hash
from aspectir.io_utils import sha256_file
from aspectir.schemas import DocAnnotations, Document, Opinion, RawSpan

_POLARITY = {"positive": "positive", "negative": "negative", "neutral": "neutral"}


def _pol(value: str) -> str:
    v = value.strip().lower()
    if v not in _POLARITY:
        raise ValueError(f"unexpected polarity {value!r} (expected positive/negative/neutral)")
    return _POLARITY[v]


class MAMSAdapter:
    dataset = "mams_acsa"

    def __init__(self, domain: str, lexicon: AspectLexicon, dataset_name: str = "mams_acsa"):
        self.domain = domain
        self.lexicon = lexicon
        self.dataset = dataset_name

    def ingest(self, path: str | Path, split: str | None = None) -> IngestResult:
        path = Path(path)
        split = split_from_name(split or _guess_split(path.name))
        result = IngestResult(dataset=self.dataset, domain=self.domain, split=split,
                              source_revision=f"sha256:{sha256_file(path)}")

        root = ET.parse(str(path)).getroot()
        seen_ids: set[str] = set()
        for ordinal, sent in enumerate(root.iter("sentence"), start=1):
            text_el = sent.find("text")
            if text_el is None or not (text_el.text or "").strip():
                result.extend_warning(f"sentence #{ordinal}: missing <text>, skipped")
                continue
            text = text_el.text.strip()
            sid = (sent.get("id") or "").strip() or text_hash(text)

            doc_id = f"{self.dataset}:{split}:{sid}"
            if doc_id in seen_ids:
                result.extend_warning(f"duplicate sentence id {sid!r}; kept first")
                continue
            seen_ids.add(doc_id)

            opinions: list[Opinion] = []
            unmapped: list[str] = []
            for cat in sent.iter("aspectCategory"):
                raw = (cat.get("category") or "").strip()
                if not raw:
                    continue
                canonical = self.lexicon.canonical(raw)
                if canonical is None:
                    unmapped.append(raw)
                opinions.append(Opinion(aspect=canonical or None, category_raw=raw,
                                        sentiment=_pol(cat.get("polarity", ""))))
            raw_terms = [
                RawSpan(term=(t.get("term") or "").strip(), polarity=_pol(t.get("polarity", "")),
                        start=int(t.get("from")) if t.get("from") else None,
                        end=int(t.get("to")) if t.get("to") else None)
                for t in sent.iter("aspectTerm")
            ]

            aspects_pol: dict[str, set[str]] = {}
            for o in opinions:
                if o.aspect:
                    aspects_pol.setdefault(o.aspect, set()).add(o.sentiment)
            ambiguous = any(
                {"positive", "negative"} <= pols for pols in aspects_pol.values()
            )
            for u in sorted(set(unmapped)):
                result.extend_warning(f"{doc_id}: unmapped category {u!r} kept raw")

            result.corpus.append(Document(
                doc_id=doc_id, dataset=self.dataset, domain=self.domain, split=split,
                text=text, source_group=source_group_for(self.dataset, str(sid)),
            ))
            result.annotations.append(DocAnnotations(
                doc_id=doc_id, opinions=opinions, raw_terms=raw_terms, ambiguous=ambiguous,
            ))
        return result


def _guess_split(filename: str) -> str:
    n = filename.lower()
    for cand in ("train", "val", "dev", "valid", "test"):
        if cand in n:
            return cand
    raise ValueError(f"cannot infer split from filename {filename!r}; pass split= explicitly")
