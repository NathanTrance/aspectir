import socket

import pytest


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    """PROVE no test performs outbound network access.

    Loopback connects are permitted (local fixture servers); anything else
    fails loudly.
    """

    def _is_loopback(address) -> bool:
        try:
            host = address[0]
        except Exception:
            host = str(address)
        return isinstance(host, str) and host in ("127.0.0.1", "::1", "localhost", "", "0.0.0.0")

    def guard_connect(self, address, *args, **kwargs):
        if _is_loopback(address):
            return original_connect(self, address, *args, **kwargs)
        raise AssertionError(f"network access attempted during tests: {address!r}")

    def guard_connect_ex(self, address, *args, **kwargs):
        if _is_loopback(address):
            return original_connect_ex(self, address, *args, **kwargs)
        raise AssertionError(f"network access attempted during tests: {address!r}")

    def guard_getaddrinfo(host, *args, **kwargs):
        if _is_loopback(host):
            return original_getaddrinfo(host, *args, **kwargs)
        raise AssertionError(f"DNS lookup attempted during tests: {host!r}")

    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    original_getaddrinfo = socket.getaddrinfo
    monkeypatch.setattr(socket.socket, "connect", guard_connect, raising=True)
    monkeypatch.setattr(socket.socket, "connect_ex", guard_connect_ex, raising=True)
    monkeypatch.setattr(socket, "getaddrinfo", guard_getaddrinfo, raising=True)
    yield


@pytest.fixture
def fixtures_dir():
    from pathlib import Path

    p = Path(__file__).parent / "fixtures"
    assert p.exists()
    return p
