import importlib.util
from pathlib import Path
import sys
import types

import pytest


@pytest.fixture(scope="session")
def nodes():
    """Load the actual plugin; only the unrelated Comfy server routes are absent."""
    root = Path(__file__).resolve().parents[1]
    package = types.ModuleType("sulphur_under_test")
    package.__path__ = [str(root)]
    sys.modules[package.__name__] = package
    spec = importlib.util.spec_from_file_location(
        "sulphur_under_test.sulphur_nodes", root / "sulphur_nodes.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def node(nodes, monkeypatch):
    instance = nodes.SulphurAPIVisionPromptEnhancer()
    monkeypatch.setattr(instance, "_get_stored_key", lambda provider: "")
    monkeypatch.setattr(instance, "_set_stored_key", lambda *args: None)
    return instance


@pytest.fixture(autouse=True)
def local_test_endpoints(monkeypatch):
    monkeypatch.setenv("SULPHUR_API_BASE_URL", "https://sulphur.test/v1")
    monkeypatch.setenv("SULPHUR_ALLOWED_HOSTS", "sulphur.test")


@pytest.fixture
def inputs(nodes):
    cls = nodes.SulphurAPIVisionPromptEnhancer
    spec = cls.INPUT_TYPES()
    result = {}
    for group in ("required", "optional"):
        for name, definition in spec.get(group, {}).items():
            if len(definition) > 1 and "default" in definition[1]:
                result[name] = definition[1]["default"]
            elif isinstance(definition[0], list):
                result[name] = definition[0][0]
            elif definition[0] == "COMBO":
                result[name] = definition[1]["options"][0]
    result.update(api_key="none", system_prompt="Describe the supplied reference media.",
                  user_prompt="A quiet garden scene.", fallback_model="none")
    return result
