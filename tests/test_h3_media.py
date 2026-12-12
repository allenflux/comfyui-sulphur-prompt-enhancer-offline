import base64
from io import BytesIO
from types import SimpleNamespace

from PIL import Image
import pytest
import torch


def picture(value=0.5, count=1):
    return torch.full((count, 12, 16, 3), value)


def audio(value=0.2):
    return {"waveform": torch.full((1, 2, 2400), value), "sample_rate": 24000}


class Video:
    def __init__(self, fps=30):
        self.fps = fps
        self.reads = 0

    def get_components(self):
        self.reads += 1
        return SimpleNamespace(images=picture(count=self.fps * 2),
                               frame_rate=self.fps, audio=audio())


def bundle(items, manifest=""):
    return {"type": "MINIMAX_H3_OMNI_MEDIA_BUNDLE", "version": 1,
            "items": items, "manifest": manifest,
            "generation_seconds": 5.0, "width": 768, "height": 1344}


def capture(nodes, node, inputs, monkeypatch, **media):
    requests = []
    def post(url, data, headers, **kwargs):
        import json
        payload = json.loads(data)
        requests.append(payload)
        if "messages" in payload:
            return {"choices": [{"message": {"content": "A quiet garden."}}]}
        return {"candidates": [{"content": {"parts": [{"text": "A quiet garden."}]}}]}
    monkeypatch.setattr(nodes, "_post_json_with_retry", post)
    node.enhance_with_api(**(inputs | media))
    return requests[-1]


def test_image_is_optional_and_output_stays_string(nodes):
    cls = nodes.SulphurAPIVisionPromptEnhancer
    assert "image" not in cls.INPUT_TYPES()["required"]
    assert cls.INPUT_TYPES()["optional"]["image"][0] == "IMAGE"
    assert tuple(cls.RETURN_TYPES) == ("STRING",)
    assert tuple(cls.RETURN_NAMES) == ("enhanced_prompt",)


def test_legacy_image_request_still_works(nodes, node, inputs, monkeypatch):
    data = capture(nodes, node, inputs, monkeypatch, image=picture())
    assert [p["type"] for p in data["messages"][1]["content"]] == ["image_url", "text"]


@pytest.mark.parametrize("provider", ["openai_compatible", "gemini"])
def test_sixteen_images_are_sent_in_numeric_slot_order(nodes, node, inputs, monkeypatch, provider):
    images = [picture(i / 15) for i in range(16)]
    data = capture(nodes, node, inputs | {"api_provider": provider}, monkeypatch,
                   ref_images={f"ref_image_{i}": images[i] for i in reversed(range(16))})
    if provider == "gemini":
        parts = data["contents"][0]["parts"]
        previews = [p["inline_data"]["data"] for p in parts if "inline_data" in p]
    else:
        parts = data["messages"][1]["content"]
        previews = [p["image_url"]["url"].split(",", 1)[1] for p in parts if "image_url" in p]
    assert previews == [nodes.encode_image(image) for image in images]
    assert [p["text"] for p in parts if p.get("text", "").startswith("<Picture")] == [
        f"<Picture {i}>" for i in range(1, 17)]


def test_merged_image_limit_rejects_before_api(nodes, node, inputs, monkeypatch):
    media = bundle([{"kind": "image", "label": "<Picture 1>", "value": picture()}])
    with pytest.raises(ValueError, match="at most 16 images; received 17"):
        capture(nodes, node, inputs, monkeypatch, image=picture(), media_bundle=media,
                ref_images={f"ref_image_{i}": picture() for i in range(15)})


def test_images_are_downscaled_without_upscaling(nodes, node, inputs, monkeypatch):
    frames = torch.zeros((1, 1088, 1920, 3))
    data = capture(nodes, node, inputs, monkeypatch, ref_images={"ref_image_0": frames})
    encoded = next(p for p in data["messages"][1]["content"] if p["type"] == "image_url")
    decoded = Image.open(BytesIO(base64.b64decode(encoded["image_url"]["url"].split(",")[1])))
    assert decoded.width == 480
    assert decoded.height == 272
    assert frames.shape == (1, 1088, 1920, 3)


def test_default_video_24fps_samples_two_per_second(nodes, node, inputs, monkeypatch):
    data = capture(nodes, node, inputs, monkeypatch, ref_videos={"ref_video_0": picture(count=48)})
    parts = data["messages"][1]["content"]
    assert sum(p["type"] == "image_url" for p in parts) == 4
    assert "1.500s" in str(parts)


def test_audio_metadata_precedes_prompt_without_reading_samples(nodes, node, inputs, monkeypatch):
    # A meta tensor has shape information but no sample storage to copy/encode.
    track = {"waveform": torch.empty((1, 2, 48000), device="meta"), "sample_rate": 24000}
    data = capture(nodes, node, inputs | {"user_prompt": "Use <Audio 1> in this scene."},
                   monkeypatch, ref_audios={"ref_audio_0": track})
    parts = data["messages"][1]["content"]
    assert all(p["type"] == "text" for p in parts)
    assert "<Audio 1> = standalone audio; duration=2.000s" in parts[0]["text"]
    assert "no audio data is supplied" in parts[0]["text"]
    assert parts[-1]["text"] == "Use <Audio 1> in this scene."


def test_omni_uses_video_fps_and_remaps_paired_audio(nodes, node, inputs, monkeypatch):
    video = Video()
    media = bundle([
        {"kind": "video", "label": "<Video 1>", "value": video},
        {"kind": "audio", "label": "<Audio 1>", "value": audio(0.1)},
        {"kind": "audio", "label": "<Audio 2>", "value": audio(0.2)},
    ], "<Audio 1> = standalone audio music\n<Audio 2> = original audio paired with <Video 1>")
    data = capture(nodes, node, inputs | {"user_prompt": "Use <Audio 1> as music and <Audio 2> for <Video 1>."},
                   monkeypatch, media_bundle=media)
    parts = data["messages"][1]["content"]
    assert video.reads == 1
    assert sum(p["type"] == "image_url" for p in parts) == 4
    assert all(p["type"] in ("text", "image_url") for p in parts)
    assert "<Audio 1> = original audio paired with <Video 1>; duration=0.100s" in parts[0]["text"]
    assert "<Audio 2> = standalone audio; duration=0.100s" in parts[0]["text"]
    assert "Use <Audio 2> as music and <Audio 1> for <Video 1>." in str(parts)
    assert media["items"][1]["label"] == "<Audio 1>"


def test_orphan_soundtrack_is_rejected(nodes, node, inputs, monkeypatch):
    with pytest.raises(ValueError, match="ref_video_2"):
        capture(nodes, node, inputs, monkeypatch,
                ref_videos={"ref_video_0": picture(count=24)},
                ref_video_audios={"ref_video_audio_2": audio()})


def test_full_image_bundle_with_all_video_and_audio_slots(nodes, node, inputs, monkeypatch):
    media = bundle([{"kind": "image", "label": f"<Picture {i}>", "value": picture()}
                    for i in range(1, 17)] +
                   [{"kind": "audio", "label": f"<Audio {i}>", "value": audio()}
                    for i in range(1, 4)])
    data = capture(nodes, node, inputs, monkeypatch,
                   media_bundle=media,
                   ref_videos={f"ref_video_{i}": picture(count=24) for i in range(3)},
                   ref_video_audios={f"ref_video_audio_{i}": audio() for i in range(3)})
    parts = data["messages"][1]["content"]
    assert all(p["type"] in ("text", "image_url") for p in parts)
    for index in range(1, 7):
        assert f"<Audio {index}> =" in parts[0]["text"]
    assert parts[0]["text"].count("duration=0.100s") == 6
    assert sum(p["type"] == "image_url" for p in parts) == 22


def test_gemini_receives_image_and_text_audio_metadata(nodes, node, inputs, monkeypatch):
    data = capture(nodes, node, inputs | {"api_provider": "gemini", "api_key": "test-only"},
                   monkeypatch, ref_images={"ref_image_0": picture()}, ref_audios={"ref_audio_0": audio()})
    parts = data["contents"][0]["parts"]
    assert [p["inline_data"]["mime_type"] for p in parts if "inline_data" in p] == ["image/jpeg"]
    assert "<Audio 1> = standalone audio; duration=0.100s" in parts[0]["text"]


def test_no_material_uses_text_only_request(nodes, node, inputs, monkeypatch):
    data = capture(nodes, node, inputs, monkeypatch)
    assert data["messages"][1]["content"] == inputs["user_prompt"]


@pytest.mark.parametrize("fps", [1.0, 0.5])
def test_low_fps_omni_video_preserves_all_frames(nodes, node, inputs, monkeypatch, fps):
    video = SimpleNamespace(get_components=lambda: SimpleNamespace(
        images=picture(count=4), frame_rate=fps))
    data = capture(nodes, node, inputs, monkeypatch, media_bundle=bundle([
        {"kind": "video", "label": "<Video 1>", "value": video}]))
    parts = data["messages"][1]["content"]
    assert sum(p["type"] == "image_url" for p in parts) == 4
    assert f"{3 / fps:.3f}s" in str(parts)


def test_indented_omni_manifest_pairing(nodes, node, inputs, monkeypatch):
    media = bundle([
        {"kind": "video", "label": "<Video 1>", "value": Video()},
        {"kind": "audio", "label": "<Audio 1>", "value": audio()},
        {"kind": "audio", "label": "<Audio 2>", "value": audio()},
    ], "  <Audio 1> = standalone audio music\n  <Audio 2> = original audio paired with <Video 1>\n")
    data = capture(nodes, node, inputs | {"user_prompt": "Use <Audio 1> as music."}, monkeypatch, media_bundle=media)
    assert "Use <Audio 2> as music." in str(data)
    assert "<Audio 1> = original audio paired with <Video 1>" in str(data)


def test_decoded_video_tensors_are_released_before_next_decode(nodes, node, inputs, monkeypatch):
    import weakref
    previous = []
    class EphemeralVideo(Video):
        def get_components(self):
            assert all(ref() is None for ref in previous), "Previous decoded video is still retained"
            components = super().get_components()
            previous.append(weakref.ref(components.images))
            return components
    media = bundle([{"kind": "video", "label": f"<Video {i + 1}>", "value": EphemeralVideo()}
                    for i in range(3)])
    capture(nodes, node, inputs, monkeypatch, media_bundle=media)
