import socket

import pytest

from aspectir.config import ConfigError, load_config
from aspectir.errors import OfflineViolationError
from aspectir.offline import network_guard, resolve_offline


def test_guard_blocks_external_allows_loopback():
    with network_guard("test"):
        with pytest.raises(OfflineViolationError):
            s = socket.socket()
            try:
                s.connect(("93.184.216.34", 80))
            finally:
                s.close()
        # loopback permitted
        s = socket.socket()
        try:
            s.connect(("127.0.0.1", 9))
        except (ConnectionRefusedError, OfflineViolationError) as e:
            assert not isinstance(e, OfflineViolationError), "loopback must not be blocked by guard"
        finally:
            s.close()


def test_guard_restores_sockets():
    original = socket.socket.connect
    with network_guard("t"):
        pass
    assert socket.socket.connect == original


def test_offline_precedence(tmp_path):
    assert resolve_offline(cli_flag=True, config_value=False) is True
    assert resolve_offline(config_value=True, env={}) is True
    assert resolve_offline(cli_flag=False, config_value=False,
                           env={"ASPECTIR_OFFLINE": "1"}) is True
    assert resolve_offline(cli_flag=False, config_value=True,
                           env={"ASPECTIR_OFFLINE": "0"}) is False


def test_live_and_offline_mutually_exclusive():
    cfg = load_config(None, offline_flag=True,
                      env={"LLM_MODE": "live", "LLM_BASE_URL": "http://x/v1", "LLM_API_KEY": "k",
                           "LLM_MAX_REQUESTS": "5"})
    assert cfg.offline is True
    from aspectir.config import require_live_prerequisites

    with pytest.raises(ConfigError, match="offline"):
        require_live_prerequisites(cfg)


def test_secrets_only_from_env_never_yaml(tmp_path):
    y = tmp_path / "c.yaml"
    y.write_text("llm:\n  api_key: sk-LEAK\n  mode: mock\n")
    cfg = load_config(y, env={})
    assert cfg.llm.api_key == "", "yaml-level api_key must be ignored"
    cfg2 = load_config(y, env={"LLM_API_KEY": "sk-ENV"})
    assert cfg2.llm.api_key == "sk-ENV"
    assert "sk-" not in str(cfg2.redacted()["llm"]["api_key"])


def test_concurrency_env_clamp():
    cfg = load_config(None, env={"LLM_CONCURRENCY": "16"})
    assert cfg.llm.concurrency == 2
    cfg1 = load_config(None, env={"LLM_CONCURRENCY": "0"})
    assert cfg1.llm.concurrency == 1
