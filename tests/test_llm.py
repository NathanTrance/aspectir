import json
import time

import pytest

from aspectir.llm.base import AuthStop, TaskKind, TransientError
from aspectir.llm.client import OpenAICompatClient
from aspectir.llm.mock import MockProvider
from aspectir.llm.prompts import build_messages
from aspectir.llm.queue import JobQueue, provider_identity
from aspectir.llm.runner import resolve_worker_count, run_queue
from aspectir.llm.tasks import TaskBudget, validate_task_output


def _queue(tmp_path):
    return JobQueue(tmp_path / "q.sqlite")


def _submit_paraphrase(q, aspect="food", sentiment="positive", model="m1"):
    payload = {"constraints": [{"aspect": aspect, "sentiment": sentiment}],
               "aliases": {"food": ["food", "meal"]}}
    msgs = build_messages(TaskKind.query_paraphrase, payload)
    return q.submit(kind=TaskKind.query_paraphrase, messages=msgs, params={"temperature": 0.2},
                    input_payload=payload, provider="mock", model=model,
                    prompt_version=TaskKind.query_paraphrase.prompt_version)


def test_submit_dedupe_and_cache_hit(tmp_path):
    q = _queue(tmp_path)
    j1, h1, hit1 = _submit_paraphrase(q)
    assert hit1 is False
    # complete it, then an identical resubmit must be a cache hit (no new API call)
    run_queue(q, MockProvider(), mode="mock", budget=TaskBudget(), concurrency=1)
    j2, h2, hit2 = _submit_paraphrase(q)
    assert h1 == h2 and j1 == j2
    assert hit2 is True
    # different input → different hash
    _, h3, _ = _submit_paraphrase(q, aspect="service")
    assert h3 != h1
    q.close()


def test_provider_identity_omits_path_and_creds():
    ident = provider_identity("http://localhost:8000/model-as-a-service/v1")
    assert ident == "http://localhost:8000"
    assert "model-as-a-service" not in ident


def test_request_hash_never_contains_key(tmp_path):
    q = _queue(tmp_path)
    _, rhash, _ = _submit_paraphrase(q, model="deepseek-ai/DeepSeek-V4.1-Flash")
    status = q.status()
    assert "sk-" not in json.dumps(status)
    q.close()


def test_mock_run_end_to_end_fixture_tag(tmp_path):
    q = _queue(tmp_path)
    _submit_paraphrase(q)
    _submit_paraphrase(q, aspect="service", sentiment="negative")
    stats = run_queue(q, MockProvider(), mode="mock", budget=TaskBudget(), concurrency=1)
    assert stats.done == 2 and stats.failed == 0
    done = q.done_jobs(TaskKind.query_paraphrase)
    assert all(d["response"]["fixture_grade"] for d in done)
    assert done[0]["response"]["items"], "validated variants persisted"
    q.close()


def test_validation_rejects_constraint_drift():
    payload = {"constraints": [{"aspect": "food", "sentiment": "positive"}], "aliases": {}}
    drifted = json.dumps({"variants": [
        {"text": "great food", "declared_constraints": [{"aspect": "food", "sentiment": "negative"}]},
    ]})
    res = validate_task_output(TaskKind.query_paraphrase, payload, drifted)
    assert not res.ok or not res.items  # drift rejected
    assert any("drift" in i.reason for i in res.issues)


def test_validation_rejects_missing_polarity_words():
    payload = {"constraints": [{"aspect": "food", "sentiment": "negative"}], "aliases": {}}
    content = json.dumps({"variants": [
        {"text": "lorem ipsum dolor", "declared_constraints": payload["constraints"]},
    ]})
    res = validate_task_output(TaskKind.query_paraphrase, payload, content)
    assert not res.items


def test_replay_miss_fails_without_network(tmp_path):
    q = _queue(tmp_path)
    _submit_paraphrase(q)
    stats = run_queue(q, None, mode="replay", budget=TaskBudget())
    assert stats.failed == 1 and stats.done == 0
    q.close()


def test_budget_pauses(tmp_path):
    q = _queue(tmp_path)
    _submit_paraphrase(q)
    _submit_paraphrase(q, aspect="service")
    _submit_paraphrase(q, aspect="ambience")
    stats = run_queue(q, MockProvider(), mode="mock",
                      budget=TaskBudget(max_requests=1), concurrency=1)
    assert stats.budget_pause or stats.done <= 1
    remaining = q.status()["jobs"]
    assert remaining.get("pending", 0) + remaining.get("done", 0) == 3
    q.close()


def test_auth_stop_halts_queue(tmp_path):
    class AuthFail:
        name = "x"

        def complete(self, *a, **k):
            raise AuthStop(401, "bad key")

    q = _queue(tmp_path)
    _submit_paraphrase(q)
    _submit_paraphrase(q, aspect="service")
    stats = run_queue(q, AuthFail(), mode="live", budget=TaskBudget())
    assert stats.auth_stopped
    counts = q.status()["jobs"]
    assert counts.get("auth_stopped", 0) >= 1 and counts.get("done", 0) == 0
    q.close()


def test_concurrency_clamp():
    assert resolve_worker_count(None, "live") == 1
    assert resolve_worker_count(1, "live") == 1
    assert resolve_worker_count(8, "live") == 2, "hard ceiling 2 (provider ban risk)"
    assert resolve_worker_count(2, "mock") == 2


def _fake_transport(script):
    calls = {"n": 0}

    def transport(req, timeout):
        step = script[min(calls["n"], len(script) - 1)]
        calls["n"] += 1
        if callable(step):
            return step()
        return step

    return transport, calls


class _Resp:
    def __init__(self, body):
        self._body = body

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _ok_body(content="{}"):
    return _Resp(json.dumps({
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 7},
    }).encode())


def test_client_retries_transient_then_succeeds(monkeypatch):
    import urllib.error

    attempts = {"n": 0}

    def transport(req, timeout):
        attempts["n"] += 1
        if attempts["n"] <= 2:
            raise urllib.error.HTTPError(req.full_url, 429, "rate limited", None, io.BytesIO(b"slow down"))
        return _ok_body('{"ok": true}')

    monkeypatch.setattr(time, "sleep", lambda s: None)
    client = OpenAICompatClient("http://10.255.255.1:1/v1", "m", "sk-SECRET",
                                timeout=1, max_retries=3, transport=transport)
    resp = client.chat([{"role": "user", "content": "hi"}], params={})
    assert resp.usage.input_tokens == 5
    assert attempts["n"] == 3


def test_client_auth_stop_no_key_leak():
    import urllib.error

    def transport(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 401, "denied", None,
                                     io.BytesIO(b"bad sk-SECRET key"))

    client = OpenAICompatClient("http://10.255.255.1:1/v1", "m", "sk-SECRET",
                                timeout=1, max_retries=3, transport=transport)
    with pytest.raises(AuthStop) as ei:
        client.chat([{"role": "user", "content": "hi"}], params={})
    assert "sk-SECRET" not in str(ei.value)


def test_client_gives_up_transient():
    import urllib.error

    def transport(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 503, "unavail", None, io.BytesIO(b"meh"))

    client = OpenAICompatClient("http://10.255.255.1:1/v1", "m", "k",
                                timeout=1, max_retries=2, transport=transport)
    with pytest.raises(TransientError):
        client.chat([{"role": "user", "content": "hi"}], params={})


import io  # noqa: E402
