"""Exercise real Sulphur retry/fallback logic at the urllib HTTP boundary."""

from fractions import Fraction
from io import BytesIO
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock
import urllib.error
import urllib.request

import pytest
import torch


ANSWER = "A quiet garden with the supplied reference images, video and audio."
MAIN_MODEL = "gemma4-31b-heretic-nvfp4"
FALLBACK_MODEL = "deepseek-v41-flash-uncensored"
LEGACY_FALLBACK_MODEL = "qwen3.6-27b-heretic-v2-mtp-nvfp4"


def response(text=ANSWER):
    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}


def http_error(status, code="upstream_error"):
    return urllib.error.HTTPError(
        "https://sulphur.test/v1/chat/completions", status, "test failure", {},
        BytesIO(json.dumps({"error": {"code": code}}).encode()),
    )


@pytest.fixture
def http_boundary(monkeypatch, nodes):
    """Patch the socket boundary only; retry and fallback remain unmodified."""
    requests, delays, outcomes = [], [], []
    available_models = [FALLBACK_MODEL]

    def urlopen(request, timeout):
        record = SimpleNamespace(
            method=request.get_method(), url=request.full_url,
            data=request.data, timeout=timeout,
            payload=json.loads(request.data) if request.data else None,
        )
        requests.append(record)
        if record.method == "GET":
            assert record.url == "https://sulphur.test/v1/models"
            return BytesIO(json.dumps({"data": [
                {"id": model} for model in available_models
            ]}).encode())
        assert outcomes, "Unexpected extra HTTP attempt"
        outcome = outcomes.pop(0)
        if callable(outcome):
            outcome = outcome(record.payload)
        if isinstance(outcome, Exception):
            raise outcome
        return BytesIO(json.dumps(outcome).encode())

    monkeypatch.setattr(urllib.request.OpenerDirector, "open",
                        lambda self, request, timeout: urlopen(request, timeout))
    monkeypatch.setattr(nodes.time, "sleep", delays.append)
    return SimpleNamespace(
        requests=requests, delays=delays, outcomes=outcomes,
        available_models=available_models,
    )


@pytest.fixture
def multimodal_inputs(nodes, inputs, monkeypatch):
    """Real JPEG encoding and metadata reads; audio samples are inaccessible."""
    from comfy_api.latest import InputImpl, Types

    media_module = sys.modules[nodes.prepare_media.__module__]
    image_encoder = Mock(wraps=media_module.encode_image)
    audio_metadata = Mock(wraps=media_module.audio_duration)
    monkeypatch.setattr(media_module, "encode_image", image_encoder)
    monkeypatch.setattr(media_module, "audio_duration", audio_metadata)

    # Meta tensors expose shape only. Any attempt to read/copy/encode waveform
    # samples fails, including on a retry, metadata probe, or fallback model.
    soundtrack = {"waveform": torch.empty((1, 2, 240), device="meta"), "sample_rate": 24000}
    music = {"waveform": torch.empty((1, 1, 480), device="meta"), "sample_rate": 24000}
    frames = torch.linspace(0.1, 0.8, 8).view(8, 1, 1, 1).expand(8, 12, 16, 3)
    video = InputImpl.VideoFromComponents(Types.VideoComponents(
        images=frames, frame_rate=Fraction(4), audio=soundtrack,
    ))
    get_components = Mock(wraps=video.get_components)
    monkeypatch.setattr(video, "get_components", get_components)

    kwargs = inputs | {
        "api_provider": "openai_compatible",
        "api_base_url": "https://sulphur.test/v1",
        "model_name": MAIN_MODEL,
        "fallback_model": "auto",
        "system_prompt": "Describe every supplied reference media item.",
        "user_prompt": "Use <Picture 1>, <Picture 2>, <Video 1>, <Audio 1> and <Audio 2>.",
        "max_tokens": 777, "temperature": 0.31, "top_p": 0.61,
        "top_k": 17, "frequency_penalty": 0.23,
        "enable_thinking": True,
        "ref_images": {
            "ref_image_0": torch.full((1, 12, 16, 3), 0.05),
            "ref_image_1": torch.full((1, 12, 16, 3), 0.95),
        },
        "media_bundle": {
            "type": "MINIMAX_H3_OMNI_MEDIA_BUNDLE", "version": 1,
            "items": [
                {"kind": "video", "label": "<Video 1>", "value": video},
                {"kind": "audio", "label": "<Audio 1>", "value": soundtrack},
                {"kind": "audio", "label": "<Audio 2>", "value": music},
            ],
            "manifest": "<Audio 1> = original audio paired with <Video 1>\n<Audio 2> = standalone audio",
            "generation_seconds": 5.0, "width": 16, "height": 12,
        },
    }
    return SimpleNamespace(
        kwargs=kwargs, image_encoder=image_encoder, audio_metadata=audio_metadata,
        audio_inputs=(soundtrack, music),
        get_components=get_components,
    )


def assert_prepared_once(media):
    # Two pictures and four video previews; read each audio duration once.
    assert media.image_encoder.call_count == 6
    assert media.audio_metadata.call_count == 2
    assert media.audio_metadata.call_args_list[0].args[0] is media.audio_inputs[0]
    assert media.audio_metadata.call_args_list[1].args[0] is media.audio_inputs[1]
    media.get_components.assert_called_once_with()


def test_model_dropdowns_offer_only_gemma_and_selected_vision_fallback(nodes):
    assert set(nodes.MODEL_CHOICES) == {MAIN_MODEL, FALLBACK_MODEL}
    assert set(nodes.FALLBACK_CHOICES) == {"auto", "none", MAIN_MODEL, FALLBACK_MODEL}
    assert nodes._resolve_fallback(MAIN_MODEL, "auto") == FALLBACK_MODEL
    assert nodes._resolve_fallback(FALLBACK_MODEL, "auto") == MAIN_MODEL


@pytest.mark.parametrize("choice,pinned", [
    (LEGACY_FALLBACK_MODEL, ""),
    ("auto", LEGACY_FALLBACK_MODEL),
])
def test_legacy_qwen_fallback_routes_all_media_to_selected_model(
    nodes, node, multimodal_inputs, http_boundary, monkeypatch, choice, pinned,
):
    monkeypatch.setattr(nodes, "FALLBACK_MODEL_ENV", pinned)
    http_boundary.outcomes.extend([response("<think>unfinished</think>"), response()])
    assert node.enhance_with_api(**(multimodal_inputs.kwargs | {"fallback_model": choice})) == (ANSWER,)
    posts = http_boundary.requests
    assert [request.payload["model"] for request in posts] == [MAIN_MODEL, FALLBACK_MODEL]
    assert_complete_openai_media(posts[1].payload)
    assert posts[1].payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert nodes._resolve_fallback(FALLBACK_MODEL, choice) is None


def test_saved_qwen_widget_values_validate_without_accepting_unknown_models(nodes):
    cls = nodes.SulphurAPIVisionPromptEnhancer
    assert cls.validate_inputs(MAIN_MODEL, LEGACY_FALLBACK_MODEL) is True
    assert cls.validate_inputs(LEGACY_FALLBACK_MODEL, "auto") is True
    assert cls.validate_inputs(MAIN_MODEL, "auto") is True
    assert cls.validate_inputs("misspelled-model", "auto") is not True
    assert cls.validate_inputs(MAIN_MODEL, "misspelled-fallback") is not True


def test_linked_model_widgets_can_validate_before_upstream_values_exist(nodes):
    # ComfyUI passes None for linked widgets while validating the graph.
    assert nodes.SulphurAPIVisionPromptEnhancer.validate_inputs(None, None) is True


def test_saved_qwen_main_and_metadata_probe_send_only_selected_vision_model(
    node, multimodal_inputs, http_boundary,
):
    http_boundary.outcomes.extend([
        response("LANGUAGE: English\nSTYLE: photorealistic"), response(),
    ])
    kwargs = multimodal_inputs.kwargs | {
        "model_name": LEGACY_FALLBACK_MODEL,
        "system_prompt": "OUTPUT — fill in this template: LANGUAGE: ... STYLE: ... Segment 1: ...",
    }
    assert node.enhance_with_api(**kwargs) == (ANSWER,)
    assert [r.payload["model"] for r in http_boundary.requests] == [FALLBACK_MODEL] * 2
    assert all(r.payload["chat_template_kwargs"] == {"enable_thinking": False}
               for r in http_boundary.requests)


def test_saved_qwen_main_does_not_retry_replacement_as_its_own_fallback(
    nodes, node, multimodal_inputs, http_boundary,
):
    http_boundary.outcomes.append(response("<think>unfinished</think>"))
    kwargs = multimodal_inputs.kwargs | {
        "model_name": LEGACY_FALLBACK_MODEL, "fallback_model": FALLBACK_MODEL,
    }
    with pytest.raises(RuntimeError, match="empty"):
        node.enhance_with_api(**kwargs)
    assert [r.payload["model"] for r in http_boundary.requests] == [FALLBACK_MODEL]
    assert nodes._resolve_fallback(LEGACY_FALLBACK_MODEL, FALLBACK_MODEL) is None


def test_direct_http_builder_remaps_retired_qwen_name(node, http_boundary):
    http_boundary.outcomes.append(response())
    assert node._call_openai_compatible(
        "none", LEGACY_FALLBACK_MODEL, "https://sulphur.test/v1",
        "Expand the brief.", "A quiet garden.", None, enable_thinking=True,
    ) == ANSWER
    assert http_boundary.requests[0].payload["model"] == FALLBACK_MODEL
    assert http_boundary.requests[0].payload["chat_template_kwargs"] == {"enable_thinking": False}


def assert_audio_manifest(manifest):
    assert "<Audio 1> = original audio paired with <Video 1>; duration=0.010s" in manifest
    assert "<Audio 2> = standalone audio; duration=0.020s" in manifest
    assert "Use these exact <Picture N>, <Video N>, <Audio N> labels in the prompt." in manifest


def assert_complete_openai_media(payload):
    parts = payload["messages"][1]["content"]
    images = [part["image_url"]["url"] for part in parts if part["type"] == "image_url"]
    assert len(images) == len(set(images)) == 6
    assert {part["type"] for part in parts} == {"image_url", "text"}
    manifest = parts[0]["text"]
    for label in ("<Picture 1>", "<Picture 2>", "<Video 1>", "<Audio 1>", "<Audio 2>"):
        assert label in manifest
    assert_audio_manifest(manifest)
    assert any(part.get("text") == "<Video 1> at 1.500s" for part in parts)
    return parts


def test_transient_retries_replay_identical_media_without_encoding_again(
    node, multimodal_inputs, http_boundary,
):
    http_boundary.outcomes.extend([
        http_error(429), http_error(503), urllib.error.URLError("connection reset"), response(),
    ])

    assert node.enhance_with_api(**multimodal_inputs.kwargs) == (ANSWER,)

    requests = http_boundary.requests
    assert len(requests) == 4
    assert {request.payload["model"] for request in requests} == {MAIN_MODEL}
    assert all(request.data == requests[0].data for request in requests)
    assert http_boundary.delays == [2.0, 4.0, 8.0]
    assert_complete_openai_media(requests[0].payload)
    assert_prepared_once(multimodal_inputs)


def test_text_only_retry_and_model_fallback_keep_plain_text(node, inputs, http_boundary):
    http_boundary.outcomes.extend([
        *(http_error(503) for _ in range(4)), response("A quiet garden at sunrise."),
    ])
    result = node.enhance_with_api(**(inputs | {
        "api_base_url": "https://sulphur.test/v1",
        "model_name": MAIN_MODEL, "fallback_model": FALLBACK_MODEL,
    }))
    assert result == ("A quiet garden at sunrise.",)
    posts = [request for request in http_boundary.requests if request.method == "POST"]
    assert len(posts) == 5
    assert [r.payload["model"] for r in posts] == [MAIN_MODEL] * 4 + [FALLBACK_MODEL]
    assert all(r.payload["messages"][1]["content"] == inputs["user_prompt"] for r in posts)
    assert http_boundary.delays == [2.0, 4.0, 8.0]


def test_fallback_after_retry_exhaustion_keeps_all_media_and_uses_own_profile(
    nodes, node, multimodal_inputs, http_boundary,
):
    http_boundary.outcomes.extend([
        *(http_error(503) for _ in range(4)), http_error(429), response(),
    ])

    assert node.enhance_with_api(**multimodal_inputs.kwargs) == (ANSWER,)

    requests = http_boundary.requests
    assert [request.payload["model"] for request in requests] == [MAIN_MODEL] * 4 + [FALLBACK_MODEL] * 2
    media = assert_complete_openai_media(requests[0].payload)
    assert all(request.payload["messages"][1]["content"] == media for request in requests)
    assert all(request.data == requests[0].data for request in requests[:4])
    assert requests[4].data == requests[5].data
    main, fallback = requests[0].payload, requests[4].payload
    assert main["max_tokens"] == 777
    assert main["temperature"] == 0.31
    assert main["top_p"] == 0.61
    assert main["top_k"] == 17
    for setting in ("max_tokens", "temperature", "top_p", "top_k"):
        assert fallback[setting] == nodes.MODEL_PROFILES[FALLBACK_MODEL][setting]
    assert fallback["chat_template_kwargs"] == {"enable_thinking": False}
    assert main["messages"][0]["content"].startswith("<|think|>")
    assert not fallback["messages"][0]["content"].startswith("<|think|>")
    assert 99 < requests[0].timeout <= nodes.API_TOTAL_BUDGET
    assert 59 < requests[4].timeout <= nodes.API_FALLBACK_BUDGET
    assert http_boundary.delays == [2.0, 4.0, 8.0, 2.0]
    assert_prepared_once(multimodal_inputs)


@pytest.mark.parametrize("status", [400, 401])
def test_permanent_http_error_never_retries_or_uses_fallback(
    status, nodes, node, multimodal_inputs, http_boundary,
):
    http_boundary.outcomes.append(http_error(status, "invalid_request"))

    with pytest.raises(nodes.PermanentAPIError, match=f"HTTP {status}") as error:
        node.enhance_with_api(**multimodal_inputs.kwargs)

    assert error.value.status == status
    assert len(http_boundary.requests) == 1
    assert http_boundary.requests[0].payload["model"] == MAIN_MODEL
    assert http_boundary.delays == []
    assert_complete_openai_media(http_boundary.requests[0].payload)
    assert_prepared_once(multimodal_inputs)


@pytest.mark.parametrize("status", [404, 503])
def test_model_not_found_is_hard_failure_even_when_fallback_is_available(
    status, nodes, node, multimodal_inputs, http_boundary,
):
    http_boundary.outcomes.append(http_error(status, "model_not_found"))

    with pytest.raises(RuntimeError, match="model_not_found") as error:
        node.enhance_with_api(**multimodal_inputs.kwargs)

    assert isinstance(error.value.__cause__, nodes.ModelNotFoundError)
    assert MAIN_MODEL in str(error.value)
    assert FALLBACK_MODEL in str(error.value)
    assert [request.method for request in http_boundary.requests] == ["POST", "GET"]
    assert http_boundary.requests[0].payload["model"] == MAIN_MODEL
    assert http_boundary.delays == []
    assert_complete_openai_media(http_boundary.requests[0].payload)
    assert_prepared_once(multimodal_inputs)


def test_empty_main_answer_uses_fallback_with_identical_media(
    node, multimodal_inputs, http_boundary,
):
    http_boundary.outcomes.extend([response("<think>Only reasoning.</think>"), response()])

    assert node.enhance_with_api(**multimodal_inputs.kwargs) == (ANSWER,)

    requests = http_boundary.requests
    assert [request.payload["model"] for request in requests] == [MAIN_MODEL, FALLBACK_MODEL]
    media = assert_complete_openai_media(requests[0].payload)
    assert requests[1].payload["messages"][1]["content"] == media
    assert http_boundary.delays == []
    assert_prepared_once(multimodal_inputs)


def test_exhausted_fallback_raises_instead_of_returning_error_prompt(
    node, multimodal_inputs, http_boundary,
):
    http_boundary.outcomes.extend(http_error(503) for _ in range(8))

    with pytest.raises(RuntimeError, match=r"gave up after 4 attempt\(s\)"):
        node.enhance_with_api(**multimodal_inputs.kwargs)

    requests = http_boundary.requests
    assert [request.payload["model"] for request in requests] == [MAIN_MODEL] * 4 + [FALLBACK_MODEL] * 4
    media = assert_complete_openai_media(requests[0].payload)
    assert all(request.payload["messages"][1]["content"] == media for request in requests)
    assert http_boundary.delays == [2.0, 4.0, 8.0, 2.0, 4.0, 8.0]
    assert_prepared_once(multimodal_inputs)


def test_gemini_retries_keep_images_and_audio_metadata_without_reencoding(
    node, multimodal_inputs, http_boundary,
):
    http_boundary.outcomes.extend([
        http_error(503), {"candidates": [{"content": {"parts": [{"text": ANSWER}]}}]},
    ])
    kwargs = multimodal_inputs.kwargs | {"api_provider": "gemini", "api_key": "test-only"}

    assert node.enhance_with_api(**kwargs) == (ANSWER,)

    requests = http_boundary.requests
    assert len(requests) == 2
    assert requests[0].data == requests[1].data
    parts = requests[0].payload["contents"][0]["parts"]
    inline = [part["inline_data"] for part in parts if "inline_data" in part]
    assert len(inline) == 6
    assert {part["mime_type"] for part in inline} == {"image/jpeg"}
    assert_audio_manifest(parts[0]["text"])
    assert any(part.get("text") == "<Video 1> at 1.500s" for part in parts)
    assert http_boundary.delays == [2.0]
    assert_prepared_once(multimodal_inputs)


def test_no_audio_tower_endpoint_accepts_audio_metadata_on_first_request(
    node, multimodal_inputs, http_boundary,
):
    def vision_only_endpoint(payload):
        parts = payload["messages"][1]["content"]
        if any(part["type"] not in {"image_url", "text"} for part in parts):
            return http_error(400, "The model does not have an audio tower")
        return response()

    http_boundary.outcomes.append(vision_only_endpoint)

    assert node.enhance_with_api(**multimodal_inputs.kwargs) == (ANSWER,)

    assert len(http_boundary.requests) == 1
    assert http_boundary.requests[0].payload["model"] == MAIN_MODEL
    assert http_boundary.delays == []
    assert_complete_openai_media(http_boundary.requests[0].payload)
    assert_prepared_once(multimodal_inputs)


def test_discovery_refuses_unconfigured_local_hosts(nodes, monkeypatch):
    send = Mock()
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", send)
    assert nodes._list_endpoint_models("http://localhost", "unused") == []
    send.assert_not_called()


def test_discovery_is_bounded_and_disables_redirects(nodes, monkeypatch):
    calls = []

    def respond(opener, request, timeout):
        calls.append((opener, timeout))
        data = BytesIO(b'{"data":[{"id":"unexpected"}]}')
        data.headers = {"Content-Length": str(3 * 1024 * 1024)}
        return data

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", respond)
    assert nodes._list_endpoint_models("https://sulphur.test", "unused", timeout=4) == []
    (opener, timeout), = calls
    assert timeout == 4
    redirect = next(h for h in opener.handlers if isinstance(h, urllib.request.HTTPRedirectHandler))
    with pytest.raises(ValueError):
        redirect.redirect_request(None, None, 302, "", {}, "https://other.example/")
