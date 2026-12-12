"""Tests for H3 connected-media tag constraints, 1-shot retry, and cleanup."""

import json

import pytest
import torch


FULL_REF_SYSTEM_PROMPT = (
    "# Role & Task\n"
    "Rewrite into a standardized 6-section Full-Reference Mode prompt.\n"
    "Labels: <Picture N>, <Video N>, <Audio N>, <Subject N>.\n"
    "Example:\n"
    "<Subject 3> is the woman in <Video 1>.\n"
    "<Audio 1> is the voice-timbre reference for <Subject 3> (S1).\n"
)


def picture(value=0.5, count=1):
    return torch.full((count, 12, 16, 3), value)


def audio(value=0.2):
    return {"waveform": torch.full((1, 2, 2400), value), "sample_rate": 24000}


def mock_post_sequence(nodes, monkeypatch, outcomes):
    requests = []
    queue = list(outcomes)

    def post(url, data, headers, **kwargs):
        payload = json.loads(data)
        requests.append(payload)
        assert queue, "Unexpected extra API call"
        outcome = queue.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return {"choices": [{"message": {"content": outcome}, "finish_reason": "stop"}]}

    monkeypatch.setattr(nodes, "_post_json_with_retry", post)
    return requests


def test_prepare_media_manifest_lists_only_connected_label_families(nodes):
    media_module = __import__(nodes.prepare_media.__module__, fromlist=["prepare_media"])

    pics_only = media_module.prepare_media(ref_images={"ref_image_0": picture()})
    assert "Use these exact <Picture N> labels in the prompt." in pics_only.manifest
    assert "<Video" not in pics_only.manifest
    assert "<Audio" not in pics_only.manifest
    assert "Video preview frames" not in pics_only.manifest
    assert (pics_only.picture_count, pics_only.video_count, pics_only.audio_count) == (1, 0, 0)

    pic_and_vid = media_module.prepare_media(
        ref_images={"ref_image_0": picture()},
        ref_videos={"ref_video_0": picture(count=24)},
    )
    assert "Use these exact <Picture N>, <Video N> labels in the prompt." in pic_and_vid.manifest
    assert "Video preview frames" in pic_and_vid.manifest
    assert "<Audio" not in pic_and_vid.manifest
    assert (pic_and_vid.picture_count, pic_and_vid.video_count, pic_and_vid.audio_count) == (1, 1, 0)

    audio_only = media_module.prepare_media(ref_audios={"ref_audio_0": audio()})
    assert "Use these exact <Audio N> labels in the prompt." in audio_only.manifest
    assert "<Picture" not in audio_only.manifest
    assert "<Video" not in audio_only.manifest
    assert (audio_only.picture_count, audio_only.video_count, audio_only.audio_count) == (0, 0, 1)


def test_single_image_h3_injects_constraints_and_keeps_legacy_layout(nodes, node, inputs, monkeypatch):
    valid_output = (
        "subject_definitions:\n"
        "<Subject 1> is the woman in <Picture 1>.\n\n"
        "summary:\n[keyframe completion] <Subject 1> starts from <Picture 1>."
    )
    requests = mock_post_sequence(nodes, monkeypatch, [valid_output])
    result = node.enhance_with_api(**(inputs | {
        "image": picture(),
        "system_prompt": FULL_REF_SYSTEM_PROMPT,
        "user_prompt": "Neutral benchmark footage with quiet breathing.",
        "enable_thinking": False,
    }))
    assert result == (valid_output,)
    assert len(requests) == 1
    sys_msg = requests[0]["messages"][0]["content"]
    assert "CONNECTED MEDIA CONSTRAINTS" in sys_msg
    assert "Connected reference pictures: 1 (<Picture 1> only)" in sys_msg
    assert "Connected reference videos: 0" in sys_msg
    assert "Connected reference audios: 0" in sys_msg
    assert [p["type"] for p in requests[0]["messages"][1]["content"]] == ["image_url", "text"]


def test_single_image_h3_retries_once_when_model_leaks_video_and_audio_tags(nodes, node, inputs, monkeypatch):
    bad_first = (
        "subject_definitions:\n"
        "<Subject 1> is the woman in <Picture 1>.\n"
        "<Video 1> is the source video for the edit.\n"
        "<Audio 1> is the ambient sound track.\n\n"
        "summary:\n[video editing] Continues <Video 1> with <Audio 1>."
    )
    clean_retry = (
        "subject_definitions:\n"
        "<Subject 1> is the woman in <Picture 1>.\n\n"
        "summary:\n[keyframe completion] Starts from <Picture 1> with quiet breathing."
    )
    requests = mock_post_sequence(nodes, monkeypatch, [bad_first, clean_retry])
    result = node.enhance_with_api(**(inputs | {
        "image": picture(),
        "system_prompt": FULL_REF_SYSTEM_PROMPT,
        "user_prompt": "Neutral benchmark footage with quiet breathing.",
        "temperature": 0.7,
        "enable_thinking": False,
    }))
    assert result == (clean_retry,)
    assert len(requests) == 2
    assert requests[1]["temperature"] == pytest.approx(0.4)
    retry_user_text = requests[1]["messages"][1]["content"][1]["text"]
    assert "[MEDIA TAG CORRECTION" in retry_user_text
    assert "<Video 1>" in retry_user_text
    assert "<Audio 1>" in retry_user_text


def test_single_image_h3_sanitizes_when_retry_still_leaks_invalid_tags(nodes, node, inputs, monkeypatch):
    still_bad = (
        "subject_definitions:\n"
        "<Subject 1> is the woman in <Video 1>, wearing a blue dress.\n"
        "<Video 1> is the source video for the target video edit.\n"
        "<Audio 1> is the voice-timbre reference for <Subject 1> (S1).\n\n"
        "summary:\n"
        "[reference generation] The target video continues from <Video 1> using <Audio 1> and <Picture 2>.\n\n"
        "retention_analysis:\n"
        "<Subject 1> (appears in [Shot 1]): fully_preserved - retains appearance.\n"
        "<Video 1> (cut and pacing structure): weak_reference - pacing retained.\n"
        "<Audio 1>: reference - ambience guided.\n\n"
        "detailed_description:\n"
        "[Shot 1] Begins from <Picture 1> with motion from <Video 1> and sound from <Audio 1>."
    )
    requests = mock_post_sequence(nodes, monkeypatch, [still_bad, still_bad])
    (output,) = node.enhance_with_api(**(inputs | {
        "image": picture(),
        "system_prompt": FULL_REF_SYSTEM_PROMPT,
        "user_prompt": "Neutral benchmark footage. 音效：粗重喘息。",
        "enable_thinking": False,
    }))
    assert len(requests) == 2
    assert "<Video 1>" not in output
    assert "<Audio 1>" not in output
    assert "<Picture 2>" not in output
    assert "<Subject 1> is the woman in <Picture 1>, wearing a blue dress." in output
    assert "Begins from <Picture 1>" in output
    assert "source video for the target video edit" not in output
    assert "cut and pacing structure" not in output


def test_retry_transport_failure_falls_back_to_cleaning_first_output(nodes, node, inputs, monkeypatch):
    bad_first = (
        "subject_definitions:\n"
        "<Subject 1> is the woman in <Picture 1>.\n"
        "<Video 1> is the source video.\n\n"
        "detailed_description:\n"
        "[Shot 1] <Subject 1> continues from <Video 1>."
    )
    requests = mock_post_sequence(nodes, monkeypatch, [bad_first, RuntimeError("timeout")])
    (output,) = node.enhance_with_api(**(inputs | {
        "image": picture(),
        "system_prompt": FULL_REF_SYSTEM_PROMPT,
        "user_prompt": "Simple motion.",
        "enable_thinking": False,
    }))
    assert len(requests) == 2
    assert "<Video 1>" not in output
    assert "<Picture 1>" in output


def test_all_around_reference_preserves_user_requested_audio_without_audio_socket(
    nodes, node, inputs, monkeypatch,
):
    valid_with_audio = (
        "subject_definitions:\n"
        "<Subject 1> is the woman in <Picture 1>.\n"
        "<Audio 1> is the background music track.\n\n"
        "detailed_description:\n"
        "[Shot 1] <Subject 1> smiles as <Audio 1> plays."
    )
    requests = mock_post_sequence(nodes, monkeypatch, [valid_with_audio])
    (output,) = node.enhance_with_api(**(inputs | {
        "ref_images": {"ref_image_0": picture(), "ref_image_1": picture()},
        "system_prompt": FULL_REF_SYSTEM_PROMPT,
        "user_prompt": "参考<Picture 1>的人物，使用<Audio 1>作为背景音乐。",
        "enable_thinking": False,
    }))
    assert len(requests) == 1
    assert output == valid_with_audio
    sys_msg = requests[0]["messages"][0]["content"]
    assert "preserve only <Audio 1>" in sys_msg
    assert "Connected reference videos: 0" in sys_msg


def test_all_around_reference_digital_human_intent_preserves_audio_tag(
    nodes, node, inputs, monkeypatch,
):
    digital_human_output = (
        "subject_definitions:\n"
        "<Subject 1> is the portrait person in <Picture 1>.\n"
        "<Audio 1> is the lip-sync track for <Subject 1> (S1)."
    )
    requests = mock_post_sequence(nodes, monkeypatch, [digital_human_output])
    (output,) = node.enhance_with_api(**(inputs | {
        "ref_images": {"ref_image_0": picture()},
        "system_prompt": FULL_REF_SYSTEM_PROMPT,
        "user_prompt": "数字人口播：大家好，欢迎观看。",
        "enable_thinking": False,
    }))
    assert len(requests) == 1
    assert output == digital_human_output


def test_t2va_full_ref_blocks_all_unconnected_media_tags(nodes, node, inputs, monkeypatch):
    bad = (
        "subject_definitions:\n"
        "<Subject 1> is a forest from <Picture 1>.\n"
        "<Video 1> is the source video.\n\n"
        "detailed_description:\n[Shot 1] Wind moves through <Subject 1>."
    )
    clean = (
        "subject_definitions:\n"
        "<Subject 1> is a quiet misty pine forest.\n\n"
        "detailed_description:\n[Shot 1] Wind moves through <Subject 1>."
    )
    requests = mock_post_sequence(nodes, monkeypatch, [bad, clean])
    (output,) = node.enhance_with_api(**(inputs | {
        "system_prompt": FULL_REF_SYSTEM_PROMPT,
        "user_prompt": "A misty pine forest at dawn.",
        "enable_thinking": False,
    }))
    assert len(requests) == 2
    assert output == clean
    sys_msg = requests[0]["messages"][0]["content"]
    assert "Connected reference pictures: 0" in sys_msg
    assert "Connected reference videos: 0" in sys_msg
    assert "Connected reference audios: 0" in sys_msg


def test_connected_audio_socket_enforces_exact_audio_count(nodes, node, inputs, monkeypatch):
    bad = "Use <Audio 1> and <Audio 2>."
    clean = "Use <Audio 1>."
    requests = mock_post_sequence(nodes, monkeypatch, [bad, clean])
    (output,) = node.enhance_with_api(**(inputs | {
        "ref_audios": {"ref_audio_0": audio()},
        "system_prompt": FULL_REF_SYSTEM_PROMPT,
        "user_prompt": "Use <Audio 1>.",
        "enable_thinking": False,
    }))
    assert len(requests) == 2
    assert output == clean


def test_non_h3_single_image_workflow_is_untouched(nodes, node, inputs, monkeypatch):
    requests = mock_post_sequence(nodes, monkeypatch, ["A cinematic tracking shot."])
    (output,) = node.enhance_with_api(**(inputs | {
        "image": picture(),
        "system_prompt": "",
        "user_prompt": "She smiles slowly.",
        "enable_thinking": False,
    }))
    assert len(requests) == 1
    assert output == "A cinematic tracking shot."
    assert requests[0]["messages"][0]["content"] == nodes.DEFAULT_VISION_SYSTEM_PROMPT_SIMPLE_I2V
    assert "CONNECTED MEDIA CONSTRAINTS" not in requests[0]["messages"][0]["content"]


def test_compact_and_image_alias_tags_are_also_caught_and_cleaned(nodes, node, inputs, monkeypatch):
    bad = (
        "subject_definitions:\n"
        "<Subject 1> is from <Picture 1>.\n"
        "<Video1> is the clip.\n\n"
        "detailed_description:\n"
        "[Shot 1] Follows <Video1>, <Audio1>, and <Image 2>."
    )
    requests = mock_post_sequence(nodes, monkeypatch, [bad, bad])
    (output,) = node.enhance_with_api(**(inputs | {
        "image": picture(),
        "system_prompt": FULL_REF_SYSTEM_PROMPT,
        "user_prompt": "Simple motion.",
        "enable_thinking": False,
    }))
    assert len(requests) == 2
    assert "<Video1>" not in output
    assert "<Audio1>" not in output
    assert "<Image 2>" not in output
    assert "<Picture 1>" in output
