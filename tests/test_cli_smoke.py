import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).parent.parent


def _run(args, env_extra=None):
    import os

    env = dict(os.environ)
    env.update(env_extra or {})
    return subprocess.run([sys.executable, "-m", "aspectir", *args],
                          cwd=str(REPO), capture_output=True, text=True, env=env)


def test_cli_smoke():
    r = _run(["smoke", "--offline"])
    assert r.returncode == 0, r.stdout + r.stderr


def test_cli_doctor():
    r = _run(["doctor", "--offline"])
    assert r.returncode == 0, r.stderr
    assert "torch_installed" in r.stdout


def test_cli_rejects_live_under_offline():
    r = _run(["llm-run", "--offline"], env_extra={"LLM_MODE": "live"})
    assert r.returncode != 0
