"""AspectIR CLI. `aspectir --help` for the command list.

Exit codes: 0 SUCCESS · 2 usage/config · 3 BLOCKED · 4 FAILED.
Offline is enforced structurally: with --offline / ASPECTIR_OFFLINE=1 the LLM
may not be live and a network guard is installed for offline smoke runs.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from aspectir import __version__
from aspectir.config import AspectIRConfig, load_config, require_live_prerequisites
from aspectir.errors import AspectIRError
from aspectir.io_utils import canonical_json, now_iso

log = logging.getLogger("aspectir")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aspectir", description="AspectIR research CLI")
    p.add_argument("--version", action="version", version=f"aspectir {__version__}")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    def cfg_arg(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--config", type=str, default=None)
        sp.add_argument("--offline", action="store_true")
        sp.add_argument("--env-file", type=str, default=None)

    def add(name: str, help_: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help_)
        cfg_arg(sp)
        return sp

    add("doctor", "local environment report (no network by default)")
    add("smoke", "offline fixture smoke: ingest→benchmark→retrieve→evaluate→mine→bundle→import")
    add("probe-api", "provider capability probe (1 request, requires explicit live config)")
    add("prepare", "ingest + audit + benchmark + negative mining → prepared_dir")
    add("retrieve", "BM25 retrieval over a prepared split")

    sp = sub.add_parser("retrieve-dense", help="dense (+optional hybrid RRF) retrieval")
    cfg_arg(sp)
    sp.add_argument("--split", default="dev")
    sp.add_argument("--model-dir", required=True)
    sp.add_argument("--adapter", default=None, help="LoRA adapter dir (T1/T2 eval)")
    sp.add_argument("--hybrid-with", default=None, help="TREC run to RRF-fuse with (e.g. runs/bm25/dev/run.trec)")
    sp.add_argument("--out", default=None)
    add("evaluate", "aggregate metrics for a stored run")
    add("export-dataset", "pack prepared data into a versioned bundle")
    sp = sub.add_parser("import-dataset", help="verify + unpack a bundle")
    cfg_arg(sp)
    sp.add_argument("--path", required=True, help="bundle tar.gz path")
    sp.add_argument("--dest", default=None, help="destination dir (default: data/imported/<version>)")
    sp.add_argument("--expect-fixture", action="store_true")

    sp = add("train", "training entry point (P2)")
    sp.add_argument("--dry-run", action="store_true")
    sp.add_argument("--resume", default=None)
    sp.add_argument("--pilot", action="store_true", help="20-step pilot run")
    sp.add_argument("--run-id", default=None, help="deterministic run id (default: auto timestamped)")

    add("llm-plan", "plan teacher jobs for a task")
    add("llm-run", "execute queued teacher jobs (mode/budget-gated)")
    add("llm-status", "queue + cache + usage report")

    sp = sub.add_parser("mine-negatives", help="build training groups (t1 | t2 | t2-hard | a1 | a2 | a3)")
    cfg_arg(sp)
    sp.add_argument("--style", choices=["t1", "t2", "t2-hard", "a1", "a2", "a3"], default="t2")
    sp.add_argument("--dataset", default=None)
    sp.add_argument("--out", default=None, help="groups file name (default groups_<style>.jsonl)")
    sp.add_argument("--groups-per-query", type=int, default=1,
                    help="deterministic draws per query (rotated candidate pools, cycled positives)")
    sp.add_argument("--hard-top-n", type=int, default=10,
                    help="t2-hard: restrict candidates to top-N before quota picks")
    sp.add_argument("--train-retrieve", action="store_true",
                    help="run train-split BM25 for candidate scores (default: reuse stored run)")

    sp = sub.add_parser("opinion-eval", help="NLI opinion extraction + pair F1 on a split")
    cfg_arg(sp)
    sp.add_argument("--split", default="dev")
    sp.add_argument("--model-dir", required=True)
    sp.add_argument("--threshold", type=float, default=0.5)
    sp.add_argument("--out", default=None)

    sp = sub.add_parser("rerank", help="opinion-aware reranking over a first-stage run")
    cfg_arg(sp)
    sp.add_argument("--split", default="dev")
    sp.add_argument("--run", required=True, help="TREC run file of stage 1")
    sp.add_argument("--grid", default=None, help="DocOpinionScores json")
    sp.add_argument("--lam", type=float, default=0.5)
    sp.add_argument("--agg", choices=["mean", "product", "min"], default="mean")
    sp.add_argument("--normalization", choices=["minmax", "raw"], default="minmax",
                    help="score normalization before fusion (raw for fine-tuned NLI scores)")
    sp.add_argument("--track", choices=["natural_language", "structured_input"],
                    default="natural_language")
    sp.add_argument("--out", default=None)

    sp = sub.add_parser("rerank-qwen", help="generic Qwen3-Reranker baseline (B5)")
    cfg_arg(sp)
    sp.add_argument("--split", default="dev")
    sp.add_argument("--run", required=True)
    sp.add_argument("--model-dir", required=True)
    sp.add_argument("--top-k", type=int, default=100)
    sp.add_argument("--device", default="cpu")
    sp.add_argument("--batch-size", type=int, default=16)
    sp.add_argument("--adapter", default=None, help="LoRA adapter dir (fine-tuned reranker, D-028)")
    sp.add_argument("--dtype", choices=["auto", "float16", "float32", "bfloat16"], default="auto",
                    help="weight dtype (use float32/float16 on GPUs without bfloat16)")
    sp.add_argument("--out", default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        cfg = load_config(args.config, offline_flag=args.offline, env_file=args.env_file)
        from aspectir.cli.commands import dispatch

        return dispatch(args, cfg)
    except AspectIRError as e:
        log.error("[%s] %s", getattr(e, "status", "FAILED"), e)
        if getattr(e, "next_command", None):
            log.info("next command: %s", e.next_command)
        return e.exit_code
    except FileNotFoundError as e:
        log.error("[BLOCKED] %s", e)
        return 3
    except KeyboardInterrupt:
        log.error("interrupted")
        return 130


if __name__ == "__main__":
    sys.exit(main())
