"""Durable SQLite job queue + response cache for teacher tasks.

Never stores credentials. Request hashes cover provider identity (scheme+host
ONLY), model, prompt version, canonical messages, params, input hash.
"""

from __future__ import annotations

import json
import sqlite3
import time
import threading
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from aspectir.io_utils import canonical_json, sha256_text
from aspectir.llm.base import TaskKind, Usage

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    input_hash TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    params_json TEXT NOT NULL,
    input_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',  -- pending|leased|done|failed|rejected|auth_stopped
    attempts INTEGER NOT NULL DEFAULT 0,
    lease_until REAL,
    worker TEXT,
    response_json TEXT,
    usage_json TEXT,
    error TEXT,
    created REAL NOT NULL,
    updated REAL NOT NULL,
    UNIQUE (task, request_hash)
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
CREATE TABLE IF NOT EXISTS cache (
    request_hash TEXT PRIMARY KEY,
    task TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    response_json TEXT NOT NULL,
    usage_json TEXT NOT NULL,
    created REAL NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_cache_request ON cache(request_hash);
CREATE TABLE IF NOT EXISTS ledger (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated REAL NOT NULL
);
"""


def provider_identity(base_url: str) -> str:
    """Credential-free provider identity: scheme://host (no path, no key)."""
    if not base_url:
        return "mock"
    parts = urlsplit(base_url if "://" in base_url else f"http://{base_url}")
    return f"{parts.scheme}://{parts.netloc}"


def request_hash(
    *,
    provider: str,
    model: str,
    prompt_version: str,
    messages: list[dict[str, str]],
    params: dict[str, Any],
    input_hash: str,
) -> str:
    payload = {
        "provider": provider,
        "model": model,
        "prompt_version": prompt_version,
        "messages": messages,
        "params": _canon_params(params),
        "input_hash": input_hash,
    }
    return sha256_text(canonical_json(payload))


def _canon_params(params: dict[str, Any]) -> dict[str, Any]:
    allow = ("temperature", "max_tokens", "seed")
    return {k: params[k] for k in allow if k in params}


class JobQueue:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # -- submission ---------------------------------------------------
    def submit(
        self,
        *,
        kind: TaskKind,
        messages: list[dict[str, str]],
        params: dict[str, Any],
        input_payload: dict[str, Any],
        provider: str,
        model: str,
        prompt_version: str,
    ) -> tuple[int, str, bool]:
        """Returns (job_id, request_hash, cache_hit)."""
        input_hash = sha256_text(canonical_json(input_payload))
        rhash = request_hash(
            provider=provider, model=model, prompt_version=prompt_version,
            messages=messages, params=params, input_hash=input_hash,
        )
        with self._lock:
            try:
                self._conn.execute(
                    "INSERT INTO jobs (task, prompt_version, input_hash, request_hash, provider,"
                    " model, params_json, input_json, status, created, updated)"
                    " VALUES (?,?,?,?,?,?,?,?, 'pending', ?, ?)",
                    (kind.value, prompt_version, input_hash, rhash, provider, model,
                     canonical_json(_canon_params(params)), canonical_json(input_payload),
                     time.time(), time.time()),
                )
            except sqlite3.IntegrityError:
                pass  # already queued under identical request spec
            row = self._conn.execute(
                "SELECT id, status FROM jobs WHERE task=? AND request_hash=?",
                (kind.value, rhash),
            ).fetchone()
            job_id, status = row
            hit = self._conn.execute(
                "SELECT 1 FROM cache WHERE request_hash=?", (rhash,)
            ).fetchone()
            if hit and status == "pending":
                self._conn.execute(
                    "UPDATE jobs SET status='done', response_json=("
                    " SELECT response_json FROM cache WHERE request_hash=?), usage_json=("
                    " SELECT usage_json FROM cache WHERE request_hash=?), updated=?"
                    " WHERE id=?",
                    (rhash, rhash, time.time(), job_id),
                )
                cache_hit = True
            else:
                cache_hit = status == "done"
            self._conn.commit()
        return job_id, rhash, cache_hit

    # -- leasing -------------------------------------------------------
    def claim(self, *, lease_seconds: float = 600.0, worker: str | None = None) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE status='pending' ORDER BY id LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            job = self._row_to_job(row)
            self._conn.execute(
                "UPDATE jobs SET status='leased', lease_until=?, worker=?, attempts=attempts+1,"
                " updated=? WHERE id=?",
                (time.time() + lease_seconds, worker or uuid.uuid4().hex[:8], time.time(), job["id"]),
            )
            self._conn.commit()
            job["status"], job["attempts"] = "leased", job["attempts"] + 1
            return job

    def recover_stale(self, *, lease_seconds: float = 600.0) -> int:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE jobs SET status='pending', lease_until=NULL, updated=?"
                " WHERE status='leased' AND lease_until < ?",
                (time.time(), time.time()),
            )
            self._conn.commit()
            return cur.rowcount

    # -- completion ----------------------------------------------------
    def complete(self, job_id: int, response: dict[str, Any], usage: Usage | None) -> None:
        with self._lock:
            now = time.time()
            self._conn.execute(
                "UPDATE jobs SET status='done', response_json=?, usage_json=?, error=NULL,"
                " lease_until=NULL, updated=? WHERE id=?",
                (canonical_json(response), canonical_json(usage.as_dict() if usage else {}), now, job_id),
            )
            row = self._conn.execute(
                "SELECT request_hash, task, provider, model, prompt_version FROM jobs WHERE id=?",
                (job_id,),
            ).fetchone()
            if row:
                self._conn.execute(
                    "INSERT OR REPLACE INTO cache (request_hash, task, provider, model,"
                    " prompt_version, response_json, usage_json, created) VALUES (?,?,?,?,?,?,?,?)",
                    (row[0], row[1], row[2], row[3], row[4],
                     canonical_json(response), canonical_json(usage.as_dict() if usage else {}), now),
                )
            self._conn.commit()

    def fail(self, job_id: int, error: str, *, status: str = "failed") -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE jobs SET status=?, error=?, lease_until=NULL, updated=? WHERE id=?",
                (status, error[:500], time.time(), job_id),
            )
            self._conn.commit()

    def auth_stop_all(self, reason: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE jobs SET status='auth_stopped', error=?, updated=? WHERE status IN"
                " ('pending','leased')",
                (reason[:500], time.time()),
            )
            self._conn.commit()

    # -- reporting -------------------------------------------------------
    def status(self) -> dict[str, Any]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) FROM jobs GROUP BY status"
            ).fetchall()
            usage = self._conn.execute(
                "SELECT usage_json FROM jobs WHERE status='done'"
            ).fetchall()
        counts = {s: c for s, c in rows}
        tot_in = tot_out = unknown = 0
        for (u_json,) in usage:
            u = json.loads(u_json or "{}")
            tot_in += int(u.get("input_tokens", 0))
            tot_out += int(u.get("output_tokens", 0))
            unknown += 1 if u.get("unknown") else 0
        return {
            "jobs": counts,
            "cache_entries": self._cache_size(),
            "usage": {"input_tokens": tot_in, "output_tokens": tot_out, "unknown_responses": unknown,
                      "requests": counts.get("done", 0)},
        }

    def done_jobs(self, task: TaskKind | None = None) -> list[dict[str, Any]]:
        q = "SELECT * FROM jobs WHERE status='done'"
        args: tuple[Any, ...] = ()
        if task is not None:
            q += " AND task=?"
            args = (task.value,)
        with self._lock:
            rows = self._conn.execute(q + " ORDER BY id", args).fetchall()
        return [self._row_to_job(r) for r in rows]

    def _cache_size(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]

    def _row_to_job(self, row: tuple[Any, ...]) -> dict[str, Any]:
        cols = [c[1] for c in self._conn.execute("PRAGMA table_info(jobs)").fetchall()]
        job = dict(zip(cols, row))
        job["input"] = json.loads(job.pop("input_json") or "{}")
        job["params"] = json.loads(job.pop("params_json") or "{}")
        job["response"] = json.loads(job["response_json"]) if job.get("response_json") else None
        job["usage"] = json.loads(job["usage_json"]) if job.get("usage_json") else None
        return job

    def close(self) -> None:
        self._conn.close()
