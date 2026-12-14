"""Benchmark: constraint signature enumeration, deterministic query
templates, and AND-matched qrels (PROJECT_SPEC §6)."""

from aspectir.benchmark.build import (  # noqa: F401
    TEMPLATE_VERSION,
    build_benchmark,
    enumerate_signatures,
    satisfies_all,
    signature_queries,
)
