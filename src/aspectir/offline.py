"""Offline-mode resolution and the in-process network guard.

ASPECTIR_OFFLINE=1 / --offline wins over every other setting. When offline is
active, any outbound socket use raises OfflineViolationError. Flags alone are
not a firewall, so the guard is also installed in tests and offline CLI runs to
*prove* no network path is taken.
"""

from __future__ import annotations

import os
import socket
from contextlib import contextmanager

from aspectir.errors import OfflineViolationError

OFFLINE_ENV_VARS = ("ASPECTIR_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


def env_flag(name: str, env: dict[str, str] | None = None) -> bool:
    env = env if env is not None else dict(os.environ)
    return env.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def resolve_offline(*, cli_flag: bool = False, config_value: bool = False,
                    env: dict[str, str] | None = None) -> bool:
    """Precedence: CLI flag > ASPECTIR_OFFLINE env > config."""
    env = env if env is not None else dict(os.environ)
    if cli_flag:
        return True
    if env.get("ASPECTIR_OFFLINE", "").strip():
        return env_flag("ASPECTIR_OFFLINE", env)
    return bool(config_value)


def offline_action_requires_disabled_llm(llm_mode: str) -> None:
    if llm_mode == "live":
        raise OfflineViolationError(
            "offline mode forbids LLM_MODE=live; set LLM_MODE=disabled|mock|replay"
        )


@contextmanager
def network_guard(scope: str = "offline-run"):
    """Block every outbound socket connection for the duration of the context.

    Loopback connections are allowed (in-process LLM test servers / SQLite do
    not use sockets, but some libs probe localhost); external connects raise.
    """

    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex

    def _check(address):
        host = None
        try:
            host = address[0]
        except Exception:
            host = str(address)
        if isinstance(host, str) and host in ("127.0.0.1", "::1", "localhost", ""):
            return
        raise OfflineViolationError(
            f"outbound network operation blocked during {scope} "
            f"(attempted connect to {host!r})"
        )

    def guarded_connect(self, address):
        _check(address)
        return original_connect(self, address)

    def guarded_connect_ex(self, address):
        _check(address)
        return original_connect_ex(self, address)

    socket.socket.connect = guarded_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = guarded_connect_ex  # type: ignore[method-assign]
    try:
        yield
    finally:
        socket.socket.connect = original_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = original_connect_ex  # type: ignore[method-assign]
