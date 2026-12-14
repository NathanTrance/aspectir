"""Queue runner: bounded worker pool, budgets, auth-stop, per-item validation.

Concurrency contract: default 1 worker; HARD CEILING 2. The provider may ban
clients that hammer with many parallel connections — never raise this.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from aspectir.config import LLM_CONCURRENCY_DEFAULT, LLM_CONCURRENCY_MAX
from aspectir.errors import ConfigError, FailedError
from aspectir.llm.base import AuthStop, LLMMode, ProviderAdapter, TaskKind, TransientError, Usage
from aspectir.llm.queue import JobQueue, provider_identity
from aspectir.llm.tasks import TaskBudget, TaskResult, validate_task_output

log = logging.getLogger(__name__)


@dataclass
class RunStats:
    done: int = 0
    failed: int = 0
    cache_hits: int = 0
    auth_stopped: bool = False
    budget_pause: bool = False
    items_total: int = 0
    items_rejected: int = 0
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "done": self.done, "failed": self.failed, "cache_hits": self.cache_hits,
            "auth_stopped": self.auth_stopped, "budget_pause": self.budget_pause,
            "items_total": self.items_total, "items_rejected": self.items_rejected,
            "errors": self.errors[:20],
        }


def resolve_worker_count(requested: int | None, mode: LLMMode) -> int:
    """Clamp concurrency to [1, 2]. Mock/replay can be 1 (no point parallel)."""
    base = requested or LLM_CONCURRENCY_DEFAULT
    if base > LLM_CONCURRENCY_MAX:
        log.warning("requested LLM_CONCURRENCY=%d is above the hard cap of %d "
                    "(provider ban risk); clamped to %d", base, LLM_CONCURRENCY_MAX,
                    LLM_CONCURRENCY_MAX)
        base = LLM_CONCURRENCY_MAX
    return max(1, min(base, LLM_CONCURRENCY_MAX))


def run_queue(
    queue: JobQueue,
    adapter: ProviderAdapter | None,
    *,
    mode: LLMMode,
    budget: TaskBudget,
    max_attempts: int = 3,
    concurrency: int | None = None,
    stop_event: threading.Event | None = None,
    on_job_done: Callable[[dict[str, Any]], None] | None = None,
) -> RunStats:
    if mode == "disabled":
        raise ConfigError("LLM_MODE=disabled: nothing to run")
    if mode == "live" and adapter is None:
        raise ConfigError("live mode requires a provider adapter")

    workers = resolve_worker_count(concurrency, mode)
    stats = RunStats()
    stats_lock = threading.Lock()
    auth_event = threading.Event()
    stop_event = stop_event or threading.Event()
    queue.recover_stale()

    def usage_snapshot() -> tuple[int, int, int]:
        st = queue.status()
        u = st["usage"]
        return u["requests"], u["input_tokens"], u["output_tokens"]

    def budget_ok() -> bool:
        r, i, o = usage_snapshot()
        ok = budget.allows(requests=r, input_tokens=i, output_tokens=o)
        if not ok:
            stats.budget_pause = True
        return ok

    def worker() -> None:
        while not stop_event.is_set() and not auth_event.is_set():
            if not budget_ok():
                return
            job = queue.claim(lease_seconds=600.0, worker=threading.current_thread().name)
            if job is None:
                return
            kind = TaskKind(job["task"])
            try:
                if mode == "mock":
                    from aspectir.llm.prompts import build_messages

                    msgs = build_messages(kind, job["input"])
                    resp = adapter.complete(msgs, params={**job["params"], "task_kind": kind.value},
                                             response_format_json=True)
                    result = validate_task_output(kind, job["input"], resp.content, fixture_grade=True)
                elif mode == "replay":
                    queue.fail(job["id"], "replay miss: no cached response", status="failed")
                    with stats_lock:
                        stats.failed += 1
                    continue
                else:  # live
                    from aspectir.llm.prompts import build_messages

                    msgs = build_messages(kind, job["input"])
                    resp = adapter.complete(msgs, params=job["params"], response_format_json=True)
                    result = validate_task_output(kind, job["input"], resp.content)
                queue.complete(job["id"], result.model_dump(), resp.usage)
                with stats_lock:
                    stats.done += 1
                    stats.items_total += len(result.items)
                    stats.items_rejected += len(result.issues)
                if on_job_done:
                    on_job_done(job)
            except AuthStop as e:
                queue.auth_stop_all(str(e))
                auth_event.set()
                with stats_lock:
                    stats.auth_stopped = True
                    stats.errors.append(f"auth_stop: {e}")
                return
            except (TransientError, FailedError, ConfigError, ValueError) as e:
                retries_exhausted = job["attempts"] >= max_attempts
                queue.fail(job["id"], f"{type(e).__name__}: {e}",
                           status="failed" if retries_exhausted else "pending")
                with stats_lock:
                    if retries_exhausted:
                        stats.failed += 1
                        stats.errors.append(str(e))
                if isinstance(e, TransientError) and not retries_exhausted:
                    time.sleep(min(2.0 * job["attempts"], 30.0))
        # loop end

    threads = [threading.Thread(target=worker, name=f"llm-worker-{i}", daemon=True)
               for i in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    qstat = queue.status()
    with stats_lock:
        stats.cache_hits = qstat["jobs"].get("done", 0) - stats.done if stats.done else 0
    return stats


__all__ = ["run_queue", "resolve_worker_count", "RunStats", "usage_from", "provider_identity"]


def usage_from(u: dict[str, Any] | None) -> Usage:
    if not u:
        return Usage(unknown=True)
    return Usage(input_tokens=int(u.get("input_tokens", 0)),
                 output_tokens=int(u.get("output_tokens", 0)),
                 unknown=bool(u.get("unknown")))
