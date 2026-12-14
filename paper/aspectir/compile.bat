@echo off
rem compile.bat -- build the paper with latexmk and verify cross-references.
rem Usage: compile.bat        (from this folder; requires TeX Live on PATH)
rem POSIX shells / WSL / Git Bash: run compile.sh instead.
setlocal

set JOB=main

echo ==^> Compiling %JOB%.tex with latexmk
latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error %JOB%.tex
if errorlevel 1 (
    echo ERROR: latexmk failed -- see %JOB%.log
    exit /b 1
)

echo ==^> Verifying cross-references in %JOB%.log
findstr /c:"Reference" %JOB%.log | findstr /c:"undefined" > nul
if not errorlevel 1 goto :undefined
findstr /c:"Citation" %JOB%.log | findstr /c:"undefined" > nul
if not errorlevel 1 goto :undefined
findstr /c:"There were undefined references" %JOB%.log > nul
if not errorlevel 1 goto :undefined

echo ==^> %JOB%.pdf built successfully; all cross-references resolved
exit /b 0

:undefined
echo ERROR: undefined references and/or citations:
findstr /c:"undefined" %JOB%.log
echo ==^> Cross-reference check FAILED -- fix the refs above and re-run
exit /b 1
