#!/usr/bin/env bash
# compile.sh -- build the paper with latexmk and verify cross-references.
# Usage: bash compile.sh        (from this folder)
# Windows cmd / PowerShell: run compile.bat instead (same build, same checks).
set -euo pipefail

JOB=main

echo "==> Compiling ${JOB}.tex with latexmk"
latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error "$JOB" > /dev/null || {
  echo "ERROR: latexmk failed -- see ${JOB}.log" >&2
  exit 1
}

echo "==> Verifying cross-references in ${JOB}.log"
fail=0

if grep -q 'LaTeX Warning:.*Reference.*undefined' "${JOB}.log" || \
   grep -q 'LaTeX Warning:.*Citation.*undefined' "${JOB}.log"; then
  echo "ERROR: undefined references and/or citations:" >&2
  grep -E 'LaTeX Warning:.*(Reference|Citation).*undefined' "${JOB}.log" >&2
  fail=1
fi

if grep -q 'There were undefined references' "${JOB}.log"; then
  echo "ERROR: last pass reports unresolved references" >&2
  fail=1
fi

# literal "??" in the typeset PDF (unresolved refs render as ??)
if command -v pdftotext >/dev/null 2>&1; then
  if pdftotext "${JOB}.pdf" - 2>/dev/null | grep -Eq '\?\?'; then
    echo "ERROR: found literal '??' in ${JOB}.pdf" >&2
    fail=1
  fi
fi

if [ "$fail" -ne 0 ]; then
  echo "==> Cross-reference check FAILED -- fix the refs above and re-run" >&2
  exit 1
fi

echo "==> ${JOB}.pdf built successfully; all cross-references resolved"
