"""Text-only requests through the real V3 node and urllib transport."""

from io import BytesIO
import json
import urllib.request

import pytest
import torch


ANSWER = "A slow camera move through a quiet garden at sunrise."


@pytest.fixture
def requests_sent(nodes, monkeypatch):
    requests = []

    def urlopen(request, timeout):
        payload = json.loads(request.data)
        requests.append(payload)
        if "messages" in payload:
            response = {"choices": [{"message": {"content": ANSWER}}]}
        else:
            response = {"candidates": [{"content": {"parts": [{"text": ANSWER}]}}]}
        return BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(urllib.request.OpenerDirector, "open",
                        lambda self, request, timeout: urlopen(request, timeout))
    monkeypatch.setattr(nodes.SulphurAPIVisionPromptEnhancer, "_get_stored_key", lambda *a: "")
    monkeypatch.setattr(nodes.SulphurAPIVisionPromptEnhancer, "_set_stored_key", lambda *a: None)
    return requests


@pytest.mark.parametrize("provider", ["openai_compatible", "gemini"])
@pytest.mark.parametrize("media", [
    {},
    {"image": None, "ref_images": {}, "ref_videos": {}, "ref_audios": {}},
    {"ref_images": {"ref_image_0": None}, "ref_videos": {"ref_video_0": None}},
    {"media_bundle": {"type": "MINIMAX_H3_OMNI_MEDIA_BUNDLE", "version": 1, "items": []}},
])
def test_no_media_sends_only_text(nodes, node, inputs, requests_sent, provider, media):
    result = node.enhance_with_api(**(inputs | media | {"api_provider": provider}))
    assert result == (ANSWER,)
    assert len(requests_sent) == 1
    payload = requests_sent[0]
    if provider == "openai_compatible":
        assert payload["messages"][1]["content"] == inputs["user_prompt"]
    else:
        assert payload["contents"][0]["parts"] == [{"text": inputs["user_prompt"]}]


@pytest.mark.parametrize("system", ["", "   ", "widget_default"])
def test_text_only_uses_t2v_default(nodes, node, inputs, requests_sent, system):
    if system == "widget_default":
        system = nodes.SulphurAPIVisionPromptEnhancer._legacy_input_types()["required"]["system_prompt"][1]["default"]
    node.enhance_with_api(**(inputs | {"system_prompt": system, "enable_thinking": False}))
    actual = requests_sent[0]["messages"][0]["content"]
    assert "text-to-video" in actual.lower()
    assert "No reference media" in actual
    assert "20 seconds" in actual
    assert "<Picture" not in actual


def test_custom_template_is_preserved_without_image_metadata_probe(nodes, node, inputs, requests_sent):
    system = "OUTPUT — fill in this template: Segment 1: A continuous garden shot."
    node.enhance_with_api(**(inputs | {"system_prompt": system, "enable_thinking": False}))
    assert len(requests_sent) == 1
    assert requests_sent[0]["messages"][0]["content"] == system
    assert requests_sent[0]["messages"][1]["content"] == inputs["user_prompt"]


def test_text_only_can_execute_through_v3(nodes, inputs, requests_sent):
    from comfy_api.latest import _io
    from comfy_api.internal import make_locked_method_func

    cls = nodes.SulphurAPIVisionPromptEnhancer
    flat = inputs | {"system_prompt": ""}
    assert "image" not in cls.INPUT_TYPES()["required"]
    _, _, v3_data = _io.get_finalized_class_inputs(cls.INPUT_TYPES(), flat)
    v3_data["hidden_inputs"] = {}
    nested = _io.build_nested_inputs(flat, v3_data)
    execute = make_locked_method_func(cls, cls.FUNCTION, cls.PREPARE_CLASS_CLONE(v3_data))
    assert execute(**nested).result == (ANSWER,)
    user = requests_sent[0]["messages"][1]["content"]
    assert user == inputs["user_prompt"]


@pytest.mark.parametrize("prompt", ["", "  \t\n", None])
@pytest.mark.parametrize("media", [
    {},
    {"ref_images": {"ref_image_0": None}},
    {"media_bundle": {"type": "MINIMAX_H3_OMNI_MEDIA_BUNDLE", "version": 1, "items": []}},
])
def test_blank_user_prompt_without_media_fails_before_request(
    node, inputs, requests_sent, prompt, media,
):
    with pytest.raises(ValueError, match="user_prompt"):
        node.enhance_with_api(**(inputs | media | {"user_prompt": prompt}))
    assert requests_sent == []


@pytest.mark.parametrize("prompt", ["", "  \t\n"])
@pytest.mark.parametrize("provider", ["openai_compatible", "gemini"])
def test_image_with_blank_user_prompt_keeps_existing_behavior(node, inputs, requests_sent, prompt, provider):
    result = node.enhance_with_api(**(inputs | {
        "api_provider": provider, "user_prompt": prompt,
        "image": torch.zeros((1, 8, 8, 3)),
    }))
    assert result == (ANSWER,)
    if provider == "openai_compatible":
        parts = requests_sent[0]["messages"][1]["content"]
        assert parts[0]["type"] == "image_url"
        assert parts[1] == {"type": "text", "text": prompt}
    else:
        parts = requests_sent[0]["contents"][0]["parts"]
        assert "inline_data" in parts[0]
        assert parts[1] == {"text": prompt}


def test_image_keeps_existing_default_and_request_layout(nodes, node, inputs, requests_sent):
    node.enhance_with_api(**(inputs | {
        "image": torch.zeros((1, 8, 8, 3)), "system_prompt": "", "enable_thinking": False,
    }))
    payload = requests_sent[0]
    assert payload["messages"][0]["content"] == nodes.DEFAULT_VISION_SYSTEM_PROMPT_SIMPLE_I2V
    assert [p["type"] for p in payload["messages"][1]["content"]] == ["image_url", "text"]


@pytest.mark.parametrize("media,error", [
    ({"media_bundle": {}}, "version 1"),
    ({"ref_images": {"wrong_slot": None}}, "Invalid"),
    ({"ref_video_audios": {"ref_video_audio_0": {}}}, "no matching"),
])
def test_invalid_media_is_not_silently_treated_as_text_only(node, inputs, requests_sent, media, error):
    with pytest.raises(ValueError, match=error):
        node.enhance_with_api(**(inputs | media))
    assert requests_sent == []
