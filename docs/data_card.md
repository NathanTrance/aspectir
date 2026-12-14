# Data card

All raw files are immutable, git-ignored (`data/raw/`), SHA-256-pinned in
`data/prepared*/**/stats.json` + `audit.json` via adapter `source_revision`.

## MAMS-ACSA (restaurant) — VERIFIED INGESTED

- Source: https://github.com/siat-nlp/MAMS-for-ABSA (`master`, data/MAMS-ACSA/raw/)
- License: repository LICENSE (Apache-2.0 family per repo) — verify before redistribution.
- Format: sentence-level XML; categories: food/service/staff/place/menu/price/ambience/miscellaneous; polarities pos/neu/neg. No sentence ids (we hash text), no aspect terms in ACSA files.
- Splits: train 3,149 / val→dev 400 / test 400 sentences (3,949 total; 0 unmapped categories; duplicates removed where exact-matching across splits — audit.json).
- Benchmark (deterministic templates, binary AND qrels): train 160 needs/320 queries/31,220 qrels; dev 99/198/3,884; test 99/198/3,958.
- BM25 baseline nDCG@10: train 0.0699 · dev 0.1616 · test 0.1670 (B1 baseline, tokenizer `alnum-v1`).

## Restaurant-ACOS (rest16) — VERIFIED INGESTED

- Source: https://github.com/NUSTM/ACOS (main, data/Restaurant-ACOS/rest16_quad_*.tsv)
- Format: TSV quads `aspect_span category sentiment opinion_span`; token spans `[start,end)`; sentiment 0=neg/1=neu/2=pos (per repo Readme + empirical check); `-1,-1` = implicit.
- Splits: train 1,512 / dev 171 / test 580 sentences (duplicate sentences kept-first, warnings logged).
- Benchmark: train 53 needs/106 queries/8,192 qrels; dev 40/80/952; test 45/90/3,004.
- BM25 nDCG@10: dev 0.2511 · test 0.1750.

## Laptop-ACOS — VERIFIED INGESTED (held-out transfer domain)

- Source: NUSTM/ACOS main, data/Laptop-ACOS/laptop_quad_*.tsv; same format as rest16.
- Splits: train 2,894 / dev 325 / test 814. Benchmark: train 149/298/13,662; dev 66/132/1,468; test 93/186/3,794.
- BM25 nDCG@10: dev 0.2287 · test 0.2112. NO laptop labels used for any restaurant-side tuning.

## Lexicons (versioned, in-package)

- `restaurant.json` v2 — MAMS-native categories; Restaurant-ACOS facets map RESTAURANT→place, DRINKS→drinks, LOCATION→place (facet-before-# rule).
- `laptop.json` v2 — SemEval-2014 laptop facets.
- Mapping is exact-alias > facet; NO substring containment (removed after alias 'fan' matched 'FANCY_FEATURE'); unmapped categories stay `category_raw` with warnings.

## Caveats

- Label-derived qrels are proxy judgments (missing annotation ≠ semantic absence) — spec §6.
- ACOS spans are token indices (NOT char offsets like MAMS) — never mix in offset-aware code.
- Duplicate-sentence policy inside a split: kept-first + warning; across splits: exact-normalized-text duplicates removed from TRAIN side only (audit.json records).
- Counts above are measured from the pinned snapshots on 2026-12-13.
