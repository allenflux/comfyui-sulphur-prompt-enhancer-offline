"""Prompt-only H3 media preparation. No dependency on Timeline Director."""

import base64
from dataclasses import dataclass
from io import BytesIO
import math
import re

import numpy as np
from PIL import Image
import torch

BUNDLE_TYPE = "MINIMAX_H3_OMNI_MEDIA_BUNDLE"
MAX_REFERENCE_IMAGES = 16
DEFAULT_VIDEO_FPS = 24.0
PREVIEW_EDGE = 480
VIDEO_SAMPLE_FPS = 2.0
MAX_VIDEO_PREVIEWS = 30
TAG = re.compile(r"<(Picture|Video|Audio) ([1-9][0-9]*)>")
MEDIA_TAG_ANY = re.compile(r"<\s*(Image|Picture|Video|Audio)\s*([0-9]+)\s*>", re.IGNORECASE)
H3_TAG_SYSTEM_RE = re.compile(
    r"<\s*(?:Picture|Video|Audio)\s+(?:[1-9][0-9]*|N|i|j|k)\s*>|Full-Reference Mode",
    re.IGNORECASE,
)
AUDIO_INTENT_RE = re.compile(
    r"(?:数字人|口播|对口型|参考音频|原声|音频文件|上传的音频|音频轨|配音参考|"
    r"\bdigital\s+human\b|\btalking\s+avatar\b|\blip[- ]?sync(?:ing|ed)?\b|"
    r"\breference\s+audio\b|\bprovided\s+audio\b|\buploaded\s+audio\b|\bsource\s+audio\b)",
    re.IGNORECASE,
)
PAIRED_AUDIO = re.compile(
    r"^(<Audio [1-9][0-9]*>)\s*=\s*original audio paired with\s*(<Video [1-9][0-9]*>)\s*$",
    re.MULTILINE,
)


def _frames(value, name):
    if (not isinstance(value, torch.Tensor) or value.ndim != 4
            or min(value.shape[:3]) < 1 or value.shape[-1] not in (1, 3, 4)):
        raise ValueError(f"{name} must be a non-empty IMAGE tensor [frames, height, width, channels].")
    return value


def encode_image(image):
    """Encode one small RGB preview, preserving the caller's original tensor."""
    frame = _frames(image, "image")[0].detach().float().cpu().numpy()
    if not np.isfinite(frame).all():
        raise ValueError("Image contains non-finite pixels.")
    pixels = np.clip(frame * 255, 0, 255).astype(np.uint8)
    if pixels.shape[-1] == 1:
        pixels = pixels[..., 0]
    preview = Image.fromarray(pixels).convert("RGB")
    preview.thumbnail((PREVIEW_EDGE, PREVIEW_EDGE), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    preview.save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def audio_duration(audio):
    """Read duration from AUDIO metadata without copying or encoding samples."""
    if not isinstance(audio, dict):
        raise ValueError("Reference audio must be an AUDIO dictionary.")
    waveform, sr = audio.get("waveform"), audio.get("sample_rate")
    if (not isinstance(waveform, torch.Tensor) or waveform.ndim != 3
            or waveform.shape[0] != 1 or waveform.shape[1] not in (1, 2)
            or waveform.shape[2] < 1):
        raise ValueError("Reference AUDIO waveform must have shape [1, 1 or 2 channels, samples].")
    if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:
        raise ValueError("Reference AUDIO sample_rate must be a positive integer.")
    return waveform.shape[-1] / sr


def _slots(values, prefix, limit):
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise ValueError(f"{prefix} inputs must be a slot dictionary.")
    result = {}
    for name, value in values.items():
        match = re.fullmatch(re.escape(prefix) + r"(0|[1-9][0-9]*)", str(name))
        if not match or int(match[1]) >= limit:
            raise ValueError(f"Invalid {prefix} slot {name}; at most {limit} slots are allowed.")
        if value is not None:
            result[int(match[1])] = value
    return dict(sorted(result.items()))


def _fps(value):
    try:
        fps = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Video fps must be a finite positive number.") from exc
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Video fps must be a finite positive number.")
    return fps


@dataclass
class Reference:
    kind: str
    value: object
    source_label: str = ""
    fps: float = DEFAULT_VIDEO_FPS
    soundtrack: object = None
    label: str = ""


@dataclass
class PreparedMedia:
    parts: list
    label_map: dict
    manifest: str
    picture_count: int = 0
    video_count: int = 0
    audio_count: int = 0

    def rewrite_text(self, text):
        # One substitution pass is essential when Audio 1 and Audio 2 swap.
        return TAG.sub(lambda match: self.label_map.get(match[0], match[0]), text or "")

    def openai_parts(self, user_prompt):
        return [
            {"type": "text", "text": self.manifest},
            *self.parts,
            {"type": "text", "text": user_prompt},
        ]

    def gemini_parts(self, user_prompt):
        result = []
        for part in self.openai_parts(user_prompt):
            if part["type"] == "text":
                result.append({"text": part["text"]})
            elif part["type"] == "image_url":
                result.append({"inline_data": {
                    "mime_type": "image/jpeg", "data": part["image_url"]["url"].split(",", 1)[1],
                }})
            else:
                raise ValueError(f"Unsupported prompt media part: {part['type']}.")
        return result


def _canonical_media_kind(kind):
    low = (kind or "").lower()
    return "Picture" if low in ("image", "picture") else low.capitalize()


@dataclass(frozen=True)
class MediaTagPolicy:
    """Allowed H3 media tag ordinals derived from actual connected inputs."""

    pictures: int
    videos: int
    audios: int
    passthrough_audio_ordinals: frozenset = frozenset()
    allow_any_audio: bool = False

    def is_valid(self, kind, ordinal):
        if ordinal < 1:
            return False
        norm = _canonical_media_kind(kind)
        if norm == "Picture":
            return ordinal <= self.pictures
        if norm == "Video":
            return ordinal <= self.videos
        if norm == "Audio":
            if self.audios > 0:
                return ordinal <= self.audios
            if self.allow_any_audio:
                return True
            return ordinal in self.passthrough_audio_ordinals
        return True


def has_h3_tag_rules(system_prompt):
    """Return True when system_prompt references H3 <Picture/Video/Audio N> rules."""
    return bool(system_prompt and H3_TAG_SYSTEM_RE.search(system_prompt))


def build_media_tag_policy(pictures, videos, audios, user_prompt=""):
    """Build the H3 media tag policy from connected input counts.

    Picture and Video counts are strictly authoritative from connected inputs.
    Audio follows connected inputs when any audio socket is connected; when no
    audio socket is wired to Sulphur (e.g. H3 all-around-reference workflows
    that pass audio straight to the downstream conditioning node), preserve
    <Audio N> tags explicitly requested or implied by reference-audio /
    digital-human intent in user_prompt.
    """
    passthrough = set()
    allow_any_audio = False
    if audios == 0 and user_prompt:
        for match in MEDIA_TAG_ANY.finditer(user_prompt):
            if match.group(1).lower() == "audio":
                ordinal = int(match.group(2))
                if ordinal >= 1:
                    passthrough.add(ordinal)
        if AUDIO_INTENT_RE.search(user_prompt):
            allow_any_audio = True
    return MediaTagPolicy(
        pictures=pictures,
        videos=videos,
        audios=audios,
        passthrough_audio_ordinals=frozenset(passthrough),
        allow_any_audio=allow_any_audio,
    )


def _format_count_rule(kind_plural, tag_name, count, extra_zero_hint=""):
    if count == 0:
        suffix = f" {extra_zero_hint}" if extra_zero_hint else ""
        return (
            f"- Connected reference {kind_plural}: 0. There is NO reference {tag_name.lower()}. "
            f"NEVER write any <{tag_name} N> tag (such as <{tag_name} 1>) anywhere in the output.{suffix}"
        )
    if count == 1:
        return (
            f"- Connected reference {kind_plural}: 1 (<{tag_name} 1> only). "
            f"NEVER write <{tag_name} 2> or any higher <{tag_name} N> tag."
        )
    return (
        f"- Connected reference {kind_plural}: {count} (<{tag_name} 1> through <{tag_name} {count}>). "
        f"NEVER write <{tag_name} {count + 1}> or any higher <{tag_name} N> tag."
    )


def format_media_tag_constraints(policy):
    """Build a strict system-prompt constraint block matching connected inputs."""
    lines = [
        "CONNECTED MEDIA CONSTRAINTS (STRICT — overrides examples in the format guide):",
        _format_count_rule("pictures", "Picture", policy.pictures),
        _format_count_rule("videos", "Video", policy.videos),
    ]
    if policy.audios > 0:
        lines.append(_format_count_rule("audios", "Audio", policy.audios))
    elif policy.allow_any_audio:
        lines.append(
            "- Reference audio is passed directly downstream; use <Audio N> only as requested by the user prompt."
        )
    elif policy.passthrough_audio_ordinals:
        tags = ", ".join(f"<Audio {n}>" for n in sorted(policy.passthrough_audio_ordinals))
        lines.append(
            f"- Reference audio is passed directly downstream; preserve only {tags} "
            "as requested by the user prompt and do not invent any other <Audio N> tag."
        )
    else:
        lines.append(_format_count_rule(
            "audios", "Audio", 0,
            extra_zero_hint="Describe natural or ambient sounds in plain prose only.",
        ))
    lines.append(
        "- Only use the connected media labels listed above. Any other media labels shown in the "
        "format guide examples are syntax illustrations only — NEVER copy unconnected tags into the output."
    )
    return "\n".join(lines)


def find_invalid_media_tags(text, policy):
    """Return ordered unique invalid <Picture/Video/Audio N> tags present in text."""
    invalid = []
    seen = set()
    for match in MEDIA_TAG_ANY.finditer(text or ""):
        kind = _canonical_media_kind(match.group(1))
        ordinal = int(match.group(2))
        if not policy.is_valid(kind, ordinal):
            label = f"<{kind} {ordinal}>"
            if label not in seen:
                seen.add(label)
                invalid.append(label)
    return invalid


def build_media_tag_retry_prompt(user_prompt, invalid_tags, policy):
    """Append a targeted correction instruction for a single retry attempt."""
    def _allowed_summary(tag_name, count):
        if count == 0:
            return f"NONE (never output any <{tag_name} N> tag)"
        if count == 1:
            return f"<{tag_name} 1> only"
        return f"<{tag_name} 1> through <{tag_name} {count}>"

    if policy.audios > 0:
        audio_summary = _allowed_summary("Audio", policy.audios)
    elif policy.allow_any_audio:
        audio_summary = "only as explicitly requested by the user prompt"
    elif policy.passthrough_audio_ordinals:
        audio_summary = ", ".join(f"<Audio {n}>" for n in sorted(policy.passthrough_audio_ordinals)) + " only"
    else:
        audio_summary = _allowed_summary("Audio", 0)

    correction = (
        "\n\n[MEDIA TAG CORRECTION — MANDATORY]\n"
        f"Your previous draft output unconnected H3 media tag(s): {', '.join(invalid_tags)}. "
        "Those inputs are NOT connected and will fail downstream validation.\n"
        "Valid tags for this request:\n"
        f"- Pictures: {_allowed_summary('Picture', policy.pictures)}\n"
        f"- Videos: {_allowed_summary('Video', policy.videos)}\n"
        f"- Audios: {audio_summary}\n"
        "Rewrite the full output cleanly in the required format using ONLY valid tags. "
        "Do not define or cite any unconnected <Picture N>, <Video N>, or <Audio N> tag in any section."
    )
    return (user_prompt or "") + correction


_STANDALONE_TAG_LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?<\s*(Image|Picture|Video|Audio)\s*([0-9]+)\s*>(?:\s*\([^)]*\))?\s*(?::|\bis\b|-|—)",
    re.IGNORECASE,
)


def sanitize_invalid_media_tags(text, policy):
    """Deterministic fallback that removes/replaces any remaining invalid H3 tags."""
    if not text:
        return text

    def _clean(drop_standalone):
        cleaned_lines = []
        for line in text.splitlines():
            if drop_standalone:
                standalone = _STANDALONE_TAG_LINE_RE.match(line)
                if standalone and not policy.is_valid(standalone.group(1), int(standalone.group(2))):
                    continue
            is_subject_def = bool(re.match(r"^\s*<Subject\s+[0-9]+>", line, re.IGNORECASE))
            has_picture_1 = bool(re.search(r"<\s*(?:Image|Picture)\s*1\s*>", line, re.IGNORECASE))

            def _replace(match):
                kind = _canonical_media_kind(match.group(1))
                ordinal = int(match.group(2))
                if policy.is_valid(kind, ordinal):
                    return match.group(0)
                if kind == "Video":
                    if is_subject_def and policy.videos == 0 and policy.pictures == 1 and not has_picture_1:
                        return "<Picture 1>"
                    return "the scene"
                if kind == "Audio":
                    return "the scene audio"
                return "the reference image" if policy.pictures > 0 else "the scene"

            new_line = MEDIA_TAG_ANY.sub(_replace, line)
            new_line = re.sub(r"[ \t]{2,}", " ", new_line).rstrip()
            cleaned_lines.append(new_line)
        result = "\n".join(cleaned_lines)
        result = re.sub(r"\n{3,}", "\n\n", result)
        return result.strip()

    cleaned = _clean(drop_standalone=True)
    return cleaned if cleaned else _clean(drop_standalone=False)


def _unpack_bundle(bundle):
    if bundle is None:
        return [], [], [], ""
    if (not isinstance(bundle, dict) or bundle.get("type") != BUNDLE_TYPE
            or bundle.get("version") != 1 or not isinstance(bundle.get("items"), list)):
        raise ValueError(f"Expected a {BUNDLE_TYPE} version 1 media bundle.")
    if len(bundle["items"]) > MAX_REFERENCE_IMAGES + 3 + 3 + 3:
        raise ValueError(f"Sulphur allows at most {MAX_REFERENCE_IMAGES} images, 3 videos, "
                         "3 soundtracks and 3 standalone audios.")
    manifest = bundle.get("manifest", "")
    if not isinstance(manifest, str):
        raise ValueError("Omni manifest must be a string.")
    groups = {"image": [], "video": [], "audio": []}
    by_label = {}
    for item in bundle["items"]:
        if not isinstance(item, dict) or item.get("kind") not in groups or item.get("value") is None:
            raise ValueError("Each omni item must contain a supported kind and a value.")
        kind, label = item["kind"], item.get("label", "")
        expected = {"image": "Picture", "video": "Video", "audio": "Audio"}[kind]
        if not isinstance(label, str) or not re.fullmatch(rf"<{expected} [1-9][0-9]*>", label):
            raise ValueError(f"Invalid omni {kind} label: {label!r}.")
        if label in by_label:
            raise ValueError(f"Duplicate omni label: {label}.")
        ref = Reference(kind, item["value"], source_label=label)
        groups[kind].append(ref)
        by_label[label] = ref
    paired = set()
    manifest_lines = [line.strip() for line in manifest.splitlines()]
    for line in manifest_lines:
        match = PAIRED_AUDIO.fullmatch(line)
        if match is None:
            if "paired with" in line and line.startswith("<Audio"):
                raise ValueError("Unsupported omni soundtrack manifest; cannot resolve video/audio pairing.")
            continue
        audio_label, video_label = match.groups()
        sound, video = by_label.get(audio_label), by_label.get(video_label)
        if sound is None or video is None or audio_label in paired or video.soundtrack is not None:
            raise ValueError(f"Invalid omni soundtrack pairing: {audio_label} -> {video_label}.")
        video.soundtrack = sound
        paired.add(audio_label)
    standalone = [a for a in groups["audio"] if a.source_label not in paired]
    return groups["image"], groups["video"], standalone, "\n".join(manifest_lines)


def prepare_media(image=None, ref_images=None, ref_videos=None, ref_video_audios=None,
                  ref_audios=None, media_bundle=None):
    """Validate and prepare references; return None when no media was supplied."""
    pictures, videos, audios, source_manifest = _unpack_bundle(media_bundle)
    image_slots = _slots(ref_images, "ref_image_", MAX_REFERENCE_IMAGES)
    video_slots = _slots(ref_videos, "ref_video_", 3)
    soundtrack_slots = _slots(ref_video_audios, "ref_video_audio_", 3)
    audio_slots = _slots(ref_audios, "ref_audio_", 3)
    if image is not None:
        # Old sulphur consumed only image[0]; preserve that legacy batch rule.
        pictures.append(Reference("image", _frames(image, "image")[:1]))
    for slot, value in image_slots.items():
        frames = _frames(value, f"ref_image_{slot}")
        if frames.shape[0] != 1:
            raise ValueError(f"ref_image_{slot} expects one picture; use individual image slots or ref_videos for a frame sequence.")
        pictures.append(Reference("image", frames))
    for slot in soundtrack_slots:
        if slot not in video_slots:
            raise ValueError(f"ref_video_audio_{slot} has no matching ref_video_{slot}.")
    for slot, value in video_slots.items():
        sound = soundtrack_slots.get(slot)
        videos.append(Reference("video", value,
                                soundtrack=Reference("audio", sound) if sound is not None else None))
    audios.extend(Reference("audio", value) for value in audio_slots.values())
    for name, refs, limit in (("images", pictures, MAX_REFERENCE_IMAGES), ("videos", videos, 3),
                              ("standalone audios", audios, 3),
                              ("video soundtracks", [v for v in videos if v.soundtrack is not None], 3)):
        if len(refs) > limit:
            raise ValueError(f"Sulphur allows at most {limit} {name}; received {len(refs)} after merging all inputs.")
    if not pictures and not videos and not audios:
        return None

    ordered, audio_index = [], 0
    for index, ref in enumerate(pictures, 1):
        ref.label = f"<Picture {index}>"
        ordered.append(ref)
    for index, ref in enumerate(videos, 1):
        ref.label = f"<Video {index}>"
        if ref.soundtrack is not None:
            audio_index += 1
            ref.soundtrack.label = f"<Audio {audio_index}>"
            ordered.append(ref.soundtrack)
        ordered.append(ref)
    for ref in audios:
        audio_index += 1
        ref.label = f"<Audio {audio_index}>"
        ordered.append(ref)

    mapping = {ref.source_label: ref.label for ref in ordered if ref.source_label}
    active_labels = []
    if pictures:
        active_labels.append("<Picture N>")
    if videos:
        active_labels.append("<Video N>")
    if audio_index:
        active_labels.append("<Audio N>")
    parts, lines = [], [
        f"H3 reference media. Use these exact {', '.join(active_labels)} labels in the prompt.",
    ]
    if videos:
        lines.append("Video preview frames share one Video label; they are not separate Picture references.")
    if any(ref.kind == "audio" for ref in ordered):
        lines.append(
            "Audio references contain metadata only; no audio data is supplied. "
            "In the output, reference audio using the listed <Audio N> labels and preserve their video pairing. "
            "Do not infer or invent audio content from these metadata."
        )
    for ref in ordered:
        if ref.kind == "image":
            frames = _frames(ref.value, ref.label)
            if frames.shape[0] != 1:
                raise ValueError(f"{ref.label} must contain one picture.")
            lines.append(f"{ref.label} = reference image")
            parts.extend([{"type": "text", "text": ref.label}, _image_part(encode_image(frames))])
        elif ref.kind == "audio":
            paired_video = next((v for v in videos if v.soundtrack is ref), None)
            role = f"original audio paired with {paired_video.label}" if paired_video else "standalone audio"
            lines.append(f"{ref.label} = {role}; duration={audio_duration(ref.value):.3f}s")
        else:
            description, previews = _video_parts(ref)
            lines.append(description)
            parts.extend(previews)
    prepared = PreparedMedia(
        parts,
        mapping,
        "\n".join(lines),
        picture_count=len(pictures),
        video_count=len(videos),
        audio_count=audio_index,
    )
    # Keep producer descriptions, but drop its separate Prompt Bridge limit and
    # generation settings; sulphur's own duration widget remains authoritative.
    descriptions = [line for line in source_manifest.splitlines() if TAG.match(line)]
    if descriptions:
        prepared.manifest += "\nSource descriptions:\n" + prepared.rewrite_text("\n".join(descriptions))
    return prepared


def _image_part(encoded):
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}}


def _video_parts(ref):
    # Keep decoded components local to one video, so the next decode does not
    # retain the previous video's full tensor. PreparedMedia holds JPEGs only.
    if isinstance(ref.value, torch.Tensor):
        frames, fps = _frames(ref.value, ref.label), ref.fps
    elif callable(getattr(ref.value, "get_components", None)):
        # Public API preserves Timeline Director's trimmed interval. Private
        # source paths would bypass that trim and may leak unrelated footage.
        components = ref.value.get_components()
        frames, fps = _frames(components.images, ref.label), _fps(components.frame_rate)
    else:
        raise ValueError(f"{ref.label} must be IMAGE frames or a VideoInput object.")
    indices = _sample_indices(frames.shape[0], fps)
    description = f"{ref.label} = video, {frames.shape[0] / fps:.3f}s, {fps:g}fps; {len(indices)} preview frames"
    parts = []
    for index in indices:
        parts.extend([{"type": "text", "text": f"{ref.label} at {index / fps:.3f}s"},
                      _image_part(encode_image(frames[index:index + 1]))])
    return description, parts


def _sample_indices(count, fps):
    step = max(1.0, fps / VIDEO_SAMPLE_FPS)
    desired = max(1, math.ceil(count / step))
    if desired > MAX_VIDEO_PREVIEWS:
        return sorted(set(round(i * (count - 1) / (MAX_VIDEO_PREVIEWS - 1)) for i in range(MAX_VIDEO_PREVIEWS)))
    return sorted(set(min(count - 1, int(i * step)) for i in range(desired)))
