"""Exercise the private-endpoint policy before transport or model calls."""
from unittest.mock import Mock

import pytest


ENDPOINT = "https://inference.example.local:8443/v1"


@pytest.fixture
def private_request(node, inputs, monkeypatch):
    for name in ("SULPHUR_API_BASE_URL", "SULPHUR_ALLOWED_HOSTS", "VLLM_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    send = Mock(return_value="A garden at dawn.")
    monkeypatch.setattr(node, "_call_with_fallback", send)
    return inputs | {"api_provider": "openai_compatible", "api_base_url": ENDPOINT}, send


@pytest.mark.parametrize("url", ["", ENDPOINT])
def test_configuration_guidance_precedes_transport(node, private_request, url):
    request, send = private_request
    with pytest.raises(ValueError) as exc:
        node.enhance_with_api(**(request | {"api_base_url": url}))
    for field in ("api_base_url", "SULPHUR_API_BASE_URL", "SULPHUR_ALLOWED_HOSTS"):
        assert field in str(exc.value)
    send.assert_not_called()


@pytest.mark.parametrize("setting", ["SULPHUR_API_BASE_URL", "SULPHUR_ALLOWED_HOSTS"])
def test_administrator_settings(node, private_request, monkeypatch, setting):
    request, send = private_request
    if setting == "SULPHUR_API_BASE_URL":
        monkeypatch.setenv(setting, ENDPOINT)
        request["api_base_url"] = ""
    else:
        monkeypatch.setenv(setting, "inference.example.local:8443")
    node.enhance_with_api(**request)
    send.assert_called_once()
    assert send.call_args.args[2] == ENDPOINT


def test_scoped_entry_does_not_allow_another_port(node, private_request, monkeypatch):
    request, send = private_request
    monkeypatch.setenv("SULPHUR_ALLOWED_HOSTS", "inference.example.local:9443")
    with pytest.raises(ValueError):
        node.enhance_with_api(**request)
    send.assert_not_called()
