# Journal — 2026-12-14

## Done
- **ACL-format report** in `paper/aspectir/` (15 pages; `bash compile.sh`). Stats and figures come from scripts that read `results/raw_metrics/`:
  - `compute_stats.py`: bootstrap, sign-flip test, Holm, W/T/L, MDE;
  - `signature_slices.py`: needs a rebuilt `data/prepared`, which it verifies against the archived runs;
  - `make_figures.py`.
- **Independent audit** of every number in the paper. The fixes are recorded in D-024.
- **Slides and report updated to match the paper.**
  - The slides are rebuilt in place as `Progress_Report_AspectIR.pptx` (15 slides, `validate.py --original` passes). The temporary `_updated` copy was text-identical and is removed.
  - `docs/report.md` is rewritten as a markdown mirror of the paper.
  - `docs/slides_outline.md` is rewritten as a slide-by-slide map of the 15-slide deck, with paper references and likely questions.
  - The shared Claude Doc report is synced to the paper (rev 25): corrected CIs, topical/typed naming, the template defect, a ticked fix list and the new next steps.
  - The author is shown as the full name only, pending final author details.

- **Public repo** `NathanTrance/aspectir` created. Infrastructure identifiers are redacted (D-025). The real values are in the git-ignored `docs/private/` and `.env.remote`. The run files under `results/raw_metrics/` are tracked. A Windows-only bundle-path bug is fixed, so pytest passes (104, 1 skipped) along with the offline smoke test.
- **Hardware setup hidden** from the paper (the Fig. 2 lanes and §5), from `docs/report.md` and from the long deck.
- **5-minute deck** `Progress_Update_5min.pptx`, built by `scripts/build_slides_short.py`. It has 6 slides: title, task and benchmark, approach, results, learned and next, thanks.

## Open
- Fix the "praising" template (`benchmark/build.py`) and re-run (a new benchmark version).
- Signature-disjoint 5-fold CV evaluation (handoff prompt in the session plan).
- Human qrel audit → kappa (`scripts/audit_kappa.py`).
