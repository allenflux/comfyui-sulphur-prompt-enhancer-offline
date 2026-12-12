import json

import pytest
import torch


def test_old_widgets_keep_order_values_and_new_fields_are_optional(nodes):
    cls = nodes.SulphurAPIVisionPromptEnhancer
    old = cls._legacy_input_types()
    schema = cls.GET_SCHEMA()
    assert schema.display_name == "Sulphur API Vision Prompt Enhancer (Image+API)"
    old_names = [name for defs in old.values() for name in defs if name != "image"]
    new_widgets = [item.id for item in schema.inputs if isinstance(item, nodes.io.WidgetInput)]
    assert new_widgets == old_names
    fields = {item.id: item for item in schema.inputs}
    for group, definitions in old.items():
        for name, definition in definitions.items():
            if len(definition) > 1 and "default" in definition[1]:
                assert fields[name].default == definition[1]["default"]
            if isinstance(definition[0], list):
                assert fields[name].options == definition[0]
    assert all(item.optional for item in schema.inputs if item.id not in old_names)
    assert fields["ref_videos"].template.input.io_type == "IMAGE"
    assert fields["media_bundle"].io_type == "MINIMAX_H3_OMNI_MEDIA_BUNDLE"
    assert {name: fields[name].template.max for name in
            ("ref_images", "ref_videos", "ref_video_audios", "ref_audios")} == {
                "ref_images": 16, "ref_videos": 3, "ref_video_audios": 3, "ref_audios": 3}


def test_real_v3_expansion_preserves_sparse_video_soundtrack_pair(nodes, inputs, monkeypatch):
    from comfy_api.latest import _io
    from comfy_api.internal import make_locked_method_func

    cls = nodes.SulphurAPIVisionPromptEnhancer
    cls.GET_SCHEMA()
    calls = []
    def post(url, data, headers, **kwargs):
        calls.append(json.loads(data))
        return {"choices": [{"message": {"content": "The soundtrack follows <Video 1>."}}]}
    monkeypatch.setattr(nodes, "_post_json_with_retry", post)
    monkeypatch.setattr(cls, "_get_stored_key", lambda *args: "")
    monkeypatch.setattr(cls, "_set_stored_key", lambda *args: None)
    flat = inputs | {
        "ref_images.ref_image_15": torch.zeros((1, 12, 16, 3)),
        "ref_videos.ref_video_2": torch.zeros((30, 12, 16, 3)),
        "ref_video_audios.ref_video_audio_2": {
            "waveform": torch.zeros((1, 1, 2400)), "sample_rate": 24000},
        # ComfyUI can forward this removed input from an old saved link.
        "ref_video_fps_2": 30.0,
    }
    _, _, v3_data = _io.get_finalized_class_inputs(cls.INPUT_TYPES(), flat)
    v3_data["hidden_inputs"] = {}
    nested = _io.build_nested_inputs(flat, v3_data)
    assert set(nested["ref_images"]) == {"ref_image_15"}
    assert set(nested["ref_videos"]) == {"ref_video_2"}
    assert set(nested["ref_video_audios"]) == {"ref_video_audio_2"}
    clone = cls.PREPARE_CLASS_CLONE(v3_data)
    execute = make_locked_method_func(cls, cls.FUNCTION, clone)
    result = execute(**nested)
    assert result.result == ("The soundtrack follows <Video 1>.",)
    parts = calls[0]["messages"][1]["content"]
    assert sum(p["type"] == "image_url" for p in parts) == 4
    assert "<Picture 1> = reference image" in parts[0]["text"]
    assert "<Audio 1> = original audio paired with <Video 1>" in str(parts)
    assert "1.000s" in str(parts)
    assert "1.250s, 24fps" in str(parts)


@pytest.mark.parametrize("kind,limit", [("image", 16), ("video", 3), ("audio", 3)])
def test_bundle_limit_is_checked_before_video_decode_or_request(nodes, node, inputs, monkeypatch, kind, limit):
    class NotDecoded:
        def get_components(self):
            pytest.fail("Over-limit bundle must be rejected before video decode")
    tag = {"image": "Picture", "video": "Video", "audio": "Audio"}[kind]
    media = {"type": "MINIMAX_H3_OMNI_MEDIA_BUNDLE", "version": 1,
             "items": [{"kind": kind, "label": f"<{tag} {i + 1}>", "value": NotDecoded()}
                       for i in range(limit + 1)]}
    monkeypatch.setattr(nodes, "_post_json_with_retry", lambda *a, **kw: pytest.fail("Unexpected request"))
    with pytest.raises(ValueError, match=f"{limit}"):
        node.enhance_with_api(**inputs, media_bundle=media)


def test_video_preview_count_is_bounded_with_correct_last_timestamp(nodes, node, inputs, monkeypatch):
    requests = []
    def post(url, data, headers, **kwargs):
        requests.append(json.loads(data))
        return {"choices": [{"message": {"content": "A long garden shot."}}]}
    monkeypatch.setattr(nodes, "_post_json_with_retry", post)
    node.enhance_with_api(**inputs, ref_videos={"ref_video_0": torch.zeros((2400, 4, 4, 3))})
    parts = requests[0]["messages"][1]["content"]
    assert sum(p["type"] == "image_url" for p in parts) == 30
    assert "99.958s" in str(parts)
