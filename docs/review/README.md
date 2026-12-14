# Qrel audit — human verification of the derived benchmark

**Your task (~30–45 min):** open `qrel_audit_sheet.csv` in a spreadsheet,
**hide the `derived_label` column first**, then for each of the 120 rows judge:
*does the document satisfy ALL constraints of the query?*

- `1` — yes: every (aspect, polarity) constraint is expressed in the sentence
- `0` — no: at least one constraint is missing or has the wrong/absent polarity
- `U` — unsure / genuinely ambiguous

Rules of thumb: aspect-only constraints ("any") need the aspect *judged*,
not merely mentioned ("the menu lists prices" ≠ judged price opinion);
neutral ≠ positive; two-aspect queries are AND — partial satisfaction is 0.

Fill `your_judgment` (comment column optional). Then:

```bash
python scripts/audit_kappa.py docs/review/qrel_audit_sheet.csv
```

prints raw agreement + Cohen's κ and writes `docs/review/audit_result.json`
for the data card / report. Your judgments are the human ground truth; the
derived labels are what the pipeline assumed. Disagreement rows are the
interesting part — they quantify the label-derived-qrels caveat honestly.

Sampling: 120 items, stratified by query type (conflict 45 / same 25 /
single 15+15 / aspect-only 20), 55 derived-relevant + 65 derived-non-relevant
(non-relevant drawn from docs outside the qrel set for each query).
