"""Tests for scripts/bootstrap.py mirror selection and pip env isolation."""

import importlib.util
import os
from pathlib import Path
import sys


def _load_bootstrap():
    path = Path(__file__).resolve().parents[1] / "scripts" / "bootstrap.py"
    spec = importlib.util.spec_from_file_location("nba2k_bootstrap", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_select_working_mirror_falls_back_to_direct_mode():
    bs = _load_bootstrap()

    def _fake_probe(url: str, *, bypass_proxy: bool = False):
        # Simulate broken proxy on all mirrors, direct Aliyun works.
        if bypass_proxy and "aliyun" in url:
            return True, "HTTP 200"
        return False, "proxy error"

    choice, failures = bs.select_working_mirror(prober=_fake_probe)
    assert choice is not None
    assert "aliyun" in choice.index_url
    assert choice.bypass_proxy is True
    assert len(failures) >= len(bs.PYPI_MIRRORS)


def test_build_pip_env_overrides_global_pip_ini_and_clears_proxy_when_direct():
    bs = _load_bootstrap()
    choice = bs.MirrorChoice("阿里云 [直连]", "https://mirrors.aliyun.com/pypi/simple/", bypass_proxy=True)
    env = bs.build_pip_env(
        choice,
        base_env={
            "HTTPS_PROXY": "http://127.0.0.1:7890",
            "HTTP_PROXY": "http://127.0.0.1:7890",
            "PIP_EXTRA_INDEX_URL": "https://broken.example/simple",
        },
    )
    assert env["PIP_CONFIG_FILE"] == os.devnull
    assert env["PIP_INDEX_URL"] == "https://mirrors.aliyun.com/pypi/simple/"
    assert "PIP_EXTRA_INDEX_URL" not in env
    assert "HTTPS_PROXY" not in env
    assert "HTTP_PROXY" not in env
    assert env["NO_PROXY"] == "*"
