# Score the Constraint, Not the Topic — course report (ACL format)

Web Mining course project report for `aspectir`, in ACL two-column format.

## Layout

```
main.tex                 preamble, title, \input of every chapter
chapters/0_abstract.tex  ... 8_limitations.tex (main text), 9_appendix.tex
figures/                 solr_demo_*.png (demo screenshots); fig_forest.pdf, fig_lambda.pdf (generated, used by the long version)
generated/               stats.json/.md, signature_slices.json (generated)
scripts/                 compute_stats.py, signature_slices.py, make_figures.py
refs.bib, acl.sty, acl_natbib.bst
compile.sh / compile.bat latexmk build + cross-reference check
```

## Rebuild the numbers and figures (repository root)

```bash
python paper/aspectir/scripts/compute_stats.py          # tables, CIs, permutation tests, Holm, MDE
python -m aspectir prepare --config configs/baseline.yaml   # rebuilds data/prepared from public MAMS files
python paper/aspectir/scripts/signature_slices.py --prepared data/prepared   # seen/unseen slice
python paper/aspectir/scripts/make_figures.py
```

`compute_stats.py` and `make_figures.py` need only `results/raw_metrics/`.
`signature_slices.py` also needs the prepared benchmark. It refuses to run if the
rebuilt query ids or per-query BM25 scores differ from the archived runs.

## Build the PDF

```bash
cd paper/aspectir && bash compile.sh      # or compile.bat on Windows
```

## Sources of numbers not in results/raw_metrics

- Transfer to Laptop-ACOS / Restaurant-ACOS (lower half of Table 5): `docs/decisions.md` D-020.
- Free-wording results (Section 6.4): `docs/decisions.md` D-016.
- decl-v2 hypothesis-bank selection and the 0.993 → 0.006 binding example: D-012.
