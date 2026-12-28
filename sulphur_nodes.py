
# [comfyui-offline] 运行前内存预检与离线安全辅助加载
def _load_offline_mem_helper():
    import importlib.util as _iu, os as _os, sys as _sys
    _k = '_comfy_offline_mem_710f7b00b6'
    _m = _sys.modules.get(_k)
    if _m is None:
        _p = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '.', '_offline_memory.py'))
        _sp = _iu.spec_from_file_location(_k, _p)
        _m = _iu.module_from_spec(_sp)
        _sys.modules[_k] = _m
        _sp.loader.exec_module(_m)
    return _m
_om = _load_offline_mem_helper()
import os
import re
import json
import time
import base64
from io import BytesIO

import torch
import numpy as np
from PIL import Image
from comfy_api.latest import io

from .sulphur_media import (
    BUNDLE_TYPE,
    MAX_REFERENCE_IMAGES,
    PreparedMedia,
    build_media_tag_policy,
    build_media_tag_retry_prompt,
    encode_image,
    find_invalid_media_tags,
    format_media_tag_constraints,
    has_h3_tag_rules,
    prepare_media,
    sanitize_invalid_media_tags,
)

# ============================================================
# Version tag - printed at module load so you can verify in
# the ComfyUI server console which code revision is running.
# ============================================================
SULPHUR_NODE_VERSION = "1.24.7"
print(f"[Sulphur Enhancer] ===== sulphur_nodes.py v{SULPHUR_NODE_VERSION} loaded =====")

# Cinematic system prompts live in sulphur_prompts.py (no torch/comfy deps)
# so the workflow builder scripts can import them too. By using the SIMPLE_I2V
# constant as the runtime default for SulphurAPIVisionPromptEnhancer below,
# we keep that runtime default in lockstep with what the build_simple_i2v
# builder bakes into the generated JSON — manual node drops and builder-
# generated workflows now share the same starting prompt.
# SCENECUT and CONTINUOUS are also imported so the workflow builders that
# reach into this package from outside (via sys.path) can pull them. They
# are not referenced inside this file's code paths; the chain and storyboard
# builders write them straight into JSON widget values instead.
from .sulphur_prompts import (
    DEFAULT_TEXT_SYSTEM_PROMPT_T2V,
    DEFAULT_VISION_SYSTEM_PROMPT_SIMPLE_I2V,
    DEFAULT_VISION_SYSTEM_PROMPT_CINEMATIC_SCENECUT,
    DEFAULT_VISION_SYSTEM_PROMPT_CINEMATIC_CONTINUOUS,
    DEFAULT_VISION_SYSTEM_PROMPT_SIMPLE_I2V_10S,
    DEFAULT_USER_PROMPT_SIMPLE_I2V_10S,
)

def get_dynamic_system_prompt(base_prompt, duration):
    # Template-driven prompts (CINEMATIC_* SCENECUT/CONTINUOUS, SIMPLE_I2V and
    # SIMPLE_I2V_10S) already encode their own fixed timeline — a Segment/Panel
    # template or a "From 0-4s ..." phase list. Injecting anything here would
    # add contradictory temporal markers, so leave those untouched and only
    # inject a duration block for non-template (custom) prompts below.
    is_template_based = (
        "Segment 1:" in base_prompt
        or "Panel 1:" in base_prompt
        or "[ACTION]" in base_prompt
        or "OUTPUT TEMPLATE" in base_prompt
        or "fill in this template" in base_prompt
        or "ACTION TIMELINE" in base_prompt
        or "From 0\u20134s" in base_prompt or "From 0-4s" in base_prompt
    )
    if is_template_based:
        return base_prompt

    # For ANY other system prompt (e.g. a custom free-form / cinematic-prose
    # prompt): make video_duration take effect WITHOUT forcing the legacy
    # "Beat N:" block schema, which fights a continuous-prose prompt and made
    # the model emit four-not-like "Beat 1: [镜头规格]…" hybrids. We still
    # derive the same phase count (4s per phase, capped at 5 -> 20s), but tell
    # the model to weave the time phases INTO whatever structure the custom
    # prompt defines, as ONE continuous single shot — not as separate labelled
    # blocks, and not as scene cuts.
    beats = max(1, min(5, int(duration / 4)))
    seg = duration / beats
    ranges = ", ".join(
        f"{int(i*seg)}-{int((i+1)*seg)}s" for i in range(beats)
    )
    dynamic_instruction = (
        f"\n\nDURATION: The video is EXACTLY {duration} seconds long. "
        f"Distribute the action across {beats} sequential ~{int(seg)}s time "
        f"phase(s) ({ranges}), each escalating from the previous. Integrate "
        f"these time phases INTO the continuous description defined by the "
        f"format above, as ONE single uninterrupted shot. Do NOT output them "
        f"as separate 'Beat'/'Segment'/'Panel' blocks or section headers, and "
        f"do NOT introduce any scene cuts or camera cuts."
    )
    return base_prompt + dynamic_instruction

def is_default_system_prompt(prompt):
    """Return True only when the system_prompt widget is effectively EMPTY,
    meaning we should fall back to a built-in default. ANY non-trivial custom
    prompt entered in the workflow is respected verbatim — we no longer
    pattern-match legacy marker phrases, which used to silently overwrite a
    custom prompt that merely happened to contain a phrase like
    "based on the reference image"."""
    return (not prompt) or (len(prompt.strip()) < 10)

def clean_think_tags(content):
    """Strip <think>...</think> and <|channel>thought...<channel|> reasoning blocks from LLM output."""
    original = content
    # Handle standard <think> tags
    if "<think>" in content and "</think>" in content:
        content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()
    elif "</think>" in content:
        content = content.split("</think>")[-1].strip()
    elif "<think>" in content:
        content = content.split("<think>")[0].strip()

    # Handle Gemma 4 thinking tags
    if "<|channel>thought" in content and "<channel|>" in content:
        content = re.sub(r'<\|channel\>thought.*?<channel\|\>', '', content, flags=re.DOTALL).strip()
    elif "<channel|>" in content:
        content = content.split("<channel|>")[-1].strip()
    elif "<|channel>thought" in content:
        content = content.split("<|channel>thought")[0].strip()

    if content != original:
        print(f"[Sulphur] Cleaned think tags from output")
    return content

# ============================================================
# HTTP retry policy for the API-backed nodes
# ============================================================
# Only failures that an identical second request can actually fix are
# retried: network jitter (timeout / connection reset / DNS blip), 429 rate
# limiting, and 5xx gateway errors. Auth failures, malformed requests and
# unknown model names fail the same way on every attempt, so retrying them
# would only bury the real error under minutes of delay before ComfyUI
# aborts the job anyway.
API_MAX_RETRIES = 3             # retries ON TOP of the first attempt -> 4 calls max
API_RETRY_BASE_DELAY = 2.0      # seconds, doubled per retry -> 2s, 4s, 8s
API_RETRY_MAX_DELAY = 10.0      # cap, so an absurd Retry-After cannot stall a job
API_RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})

# Hard wall-clock ceiling for ONE node call, retries and backoff included.
# Without it, 4 attempts x 120s socket timeout would leave a ComfyUI job
# hanging for ~8 minutes on a black-holed endpoint. The budget is what makes
# the worst case bounded; the retry count alone cannot, because the socket
# timeout — not the backoff — is what dominates that number.
#
# It costs nothing in the common case: the failures worth retrying (connection
# reset, DNS blip, 429, 502) all fail in milliseconds, so a full 2s+4s+8s
# retry sequence finishes in ~14s and never comes near the budget. It only
# bites when the endpoint accepts the connection and then goes silent, and
# there the budget decides how many attempts fit: at 160s a hung call gets a
# full 120s attempt plus a second one on whatever is left.
#
# 20 (probe) + 100 (main) + 60 (fallback) = 180s, the agreed ceiling for one
# node call. The fallback model gets its own fresh budget because it only ever
# starts once the main model has already given up.
API_TOTAL_BUDGET = 100.0        # seconds for the main model's attempts
API_FALLBACK_BUDGET = 60.0      # seconds for the fallback model, counted separately
API_SOCKET_TIMEOUT = 120.0      # per-attempt socket timeout, clamped by whatever budget remains
API_MIN_ATTEMPT = 5.0           # never start an attempt with less than this much budget left
API_PROBE_BUDGET = 20.0         # the best-effort metadata probe runs BEFORE the main call,
                                # so its budget stacks on top of API_TOTAL_BUDGET


# ============================================================
# Model registry
# ============================================================
# One row per model the endpoint serves. Adding a model means adding a row —
# it shows up in both dropdowns and gets its own sampling profile with no
# other code change.
#
# The sampling values are each model's tested settings, and they are
# applied ONLY when that model runs as the fallback. The main model always
# keeps the node's widget values: those are set explicitly by whoever built
# the workflow (production runs temperature 0.7 / frequency_penalty 0.1, not
# the node defaults), and silently overriding them would change live
# behaviour. A fallback model has no widget of its own, so its profile is the
# only sensible source.
#
# DeepSeek uses the settings verified with single-image and multi-image
# prompt expansion. Explicitly disable thinking for the fallback request.
MODEL_PROFILES = {
    "gemma4-31b-heretic-nvfp4": {
        # The values production actually runs, not the model card's. The card
        # suggests temperature 1.0, but the live workflows are tuned to 0.7 —
        # restoring anything else when the user switches back would silently
        # retune their setup.
        "max_tokens": 2048, "enable_thinking": True,
        "temperature": 0.7, "top_p": 0.95, "top_k": 64,
        "frequency_penalty": 0.1,
    },
    "deepseek-v41-flash-uncensored": {
        "max_tokens": 2048, "enable_thinking": False,
        "temperature": 0.7, "top_p": 0.80, "top_k": 20,
        "frequency_penalty": 0.1,
    },
}

MODEL_CHOICES = list(MODEL_PROFILES)

# "auto" pairs the models up: whatever is not the main model becomes the
# fallback, so the two cover each other without anyone naming a second model.
FALLBACK_AUTO = "auto"
FALLBACK_NONE = "none"
FALLBACK_CHOICES = [FALLBACK_AUTO, FALLBACK_NONE] + MODEL_CHOICES

# Saved workflows and environment pins can still name the retired model.
# Keep these values loadable while routing requests to the vision model.
LEGACY_MODEL_ALIASES = {
    "qwen3.6-27b-heretic-v2-mtp-nvfp4": "deepseek-v41-flash-uncensored",
}

# Ops escape hatch: pins what "auto" resolves to without touching a workflow.
FALLBACK_MODEL_ENV = os.environ.get("SULPHUR_FALLBACK_MODEL", "").strip()


def _model_profile(model_name):
    """Sampling/thinking profile for a model, empty dict if unknown."""
    return MODEL_PROFILES.get(model_name, {})


def _resolve_fallback(main_model, choice):
    """Which model should catch this one when it fails? None means no fallback.

    "auto" picks the first registered model that is not the main one, so with
    two models they simply back each other up."""
    main_model = LEGACY_MODEL_ALIASES.get(main_model, main_model)
    choice = LEGACY_MODEL_ALIASES.get(choice, choice)
    if choice == FALLBACK_NONE:
        return None
    if choice and choice not in (FALLBACK_AUTO, FALLBACK_NONE):
        return choice if choice != main_model else None
    pinned = LEGACY_MODEL_ALIASES.get(FALLBACK_MODEL_ENV, FALLBACK_MODEL_ENV)
    if pinned:
        return pinned if pinned != main_model else None
    for name in MODEL_CHOICES:
        if name != main_model:
            return name
    return None


API_MODEL_NOT_FOUND_CODE = "model_not_found"

# A missing model is either a typo in the workflow JSON or a channel that went
# offline (upstream vLLM crashed, OOMed, or was disabled by the gateway's
# auto-disable). The error body is byte-for-byte identical in both cases, so
# the two are told apart by comparing the requested name against the models the
# endpoint actually serves: a name within this similarity of a real one is a
# typo and must fail loudly, anything else is treated as an offline channel and
# falls back.
API_TYPO_SIMILARITY = 0.85


THINK_PREFIX = "<|think|>\n"


def _apply_think_prefix(system_prompt, model_name, enable_thinking):
    """Give the system prompt whatever thinking marker THIS model wants.

    Always strips an existing prefix first, then re-adds it only for a Gemma
    model with thinking on. That matters on the fallback path: the prompt
    handed down has already been prefixed for the Gemma main model, and
    passing it verbatim to another model would feed it a Gemma control token as
    literal text — the exact pollution this dispatch exists to prevent."""
    body = system_prompt
    while body.startswith(THINK_PREFIX):
        body = body[len(THINK_PREFIX):]
    if enable_thinking and _is_gemma_family(model_name):
        return THINK_PREFIX + body
    return body


def _is_gemma_family(model_name):
    """Gemma-style models take the literal <|think|> prefix to enter thinking.

    Deliberately does NOT match "heretic": that word appears in BOTH families'
    names on this endpoint (gemma4-31b-heretic-nvfp4 AND
    qwen3.6-27b-heretic-v2-mtp-nvfp4), so matching it fed qwen a gemma-only
    control token as plain system-prompt text."""
    return "gemma" in (model_name or "").lower()


def _is_qwen_family(model_name):
    """Qwen models switch thinking through the chat template, not a prefix."""
    return "qwen" in (model_name or "").lower()


class PermanentAPIError(RuntimeError):
    """A request that will fail identically no matter who serves it.

    Bad key, malformed payload, oversized image: switching to another model
    cannot help, so the fallback layer must not waste an attempt on it."""

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


class ModelNotFoundError(RuntimeError):
    """The endpoint has no live channel for this model name.

    Carried as its own type so the caller can tell "this MODEL is gone" apart
    from "the endpoint is having trouble" — the former is worth switching
    models over, the latter is worth retrying the same one."""

    def __init__(self, message, model_name=None):
        super().__init__(message)
        self.model_name = model_name


def _is_model_not_found(error_body):
    """True when the gateway is saying it cannot serve that model name.

    Reads the structured error code first and falls back to the wording, so a
    gateway upgrade that reshapes the JSON does not silently turn these back
    into retryable failures."""
    if not error_body:
        return False
    try:
        err = json.loads(error_body).get("error") or {}
        if isinstance(err, dict) and err.get("code") == API_MODEL_NOT_FOUND_CODE:
            return True
    except (ValueError, AttributeError):
        pass
    low = error_body.lower()
    return API_MODEL_NOT_FOUND_CODE in low or "no available channel" in low


def _list_endpoint_models(api_base_url, api_key, timeout=10.0):
    """GET /v1/models. Returns a list of model ids, empty on any failure.

    Only ever called on the model-not-found path, so a failure here must not
    mask the real error — it just costs us the typo diagnosis."""
    import urllib.request

    base = (api_base_url or "").rstrip("/")
    if not base.endswith("/v1"):
        base = f"{base}/v1"
    req = urllib.request.Request(
        f"{base}/models",
        headers={"Authorization": f"Bearer {api_key}",
                 "User-Agent": "ComfyUI-Sulphur-Prompt-Enhancer/1.4",
                 "Accept": "application/json"},
        method="GET",
    )
    try:
        from ._safe_net import bounded_urlopen_read

        payload = bounded_urlopen_read(
            req, timeout=timeout, total_timeout=timeout, max_bytes=2 * 1024 * 1024,
            validate_ssrf=True, allow_env_vars=("SULPHUR_API_BASE_URL", "SULPHUR_ALLOWED_HOSTS"),
        )
        data = json.loads(payload)
    except Exception as e:
        print(f"[Sulphur API] Could not list endpoint models ({type(e).__name__})")
        return []
    rows = data.get("data", []) if isinstance(data, dict) else data
    if not isinstance(rows, list):
        return []
    out = []
    for r in rows or []:
        mid = r.get("id") if isinstance(r, dict) else r
        if mid:
            out.append(str(mid))
    return out


def _diagnose_missing_model(model_name, available):
    """Decide whether a missing model is a typo or an offline channel.

    Returns (kind, suggestion): kind is "typo" with the name that was probably
    meant, or "offline" with None. A typo is normally 1-3 characters off a real
    model id, while a channel that went offline leaves no near-twin behind on
    the endpoint — that gap is the whole signal."""
    import difflib

    if not available:
        # No model list to compare against: cannot claim a typo, so treat it
        # as offline and let the fallback try. Failing the job on a guess
        # would be worse than running on the fallback model.
        return ("offline", None)
    close = difflib.get_close_matches(
        model_name, available, n=1, cutoff=API_TYPO_SIMILARITY
    )
    if close and close[0] != model_name:
        return ("typo", close[0])
    return ("offline", None)


def _parse_retry_after(headers):
    """Read a Retry-After header in its delta-seconds form.

    Returns None when the header is absent, empty, or in the HTTP-date form —
    in which case the caller falls back to exponential backoff."""
    if headers is None:
        return None
    try:
        raw = headers.get("Retry-After")
    except Exception:
        return None
    if not raw:
        return None
    try:
        return float(str(raw).strip())
    except (TypeError, ValueError):
        return None


def _retry_delay(attempt, retry_after=None):
    """Seconds to wait before retry number `attempt` (1-based).

    A sane server-sent Retry-After wins; otherwise exponential backoff."""
    if retry_after is not None and retry_after >= 0:
        return min(retry_after, API_RETRY_MAX_DELAY)
    return min(API_RETRY_BASE_DELAY * (2 ** (attempt - 1)), API_RETRY_MAX_DELAY)


def _post_json_with_retry(url, data, headers, label, log_name=None,
                          timeout=API_SOCKET_TIMEOUT, max_retries=API_MAX_RETRIES,
                          total_budget=API_TOTAL_BUDGET, model_name=None,
                          auth_hint=None):
    """POST `data` to `url` and return the decoded JSON body.

    Transient failures (see API_RETRYABLE_STATUS and the network errors
    below) are retried up to `max_retries` times with exponential backoff.
    Everything else is raised on the first attempt.

    The whole call — every attempt plus every backoff — is capped at
    `total_budget` seconds. Each attempt's socket timeout is clamped to the
    budget still remaining, and a retry is skipped outright once there is no
    longer room for the backoff plus a usable attempt. That is what keeps a
    dead endpoint from hanging a ComfyUI job for minutes.

    A failure that survives the retries RAISES so ComfyUI aborts the whole
    prompt job immediately, instead of feeding an "Error: ..." string
    downstream as the enhanced prompt and burning GPU time on a garbage run.

    `label` goes into the raised message (what the user sees in ComfyUI),
    `log_name` into the console lines; they differ only because the two
    existing call sites already used different wording for each.
    """
    import urllib.request
    import urllib.error
    import json

    log_name = log_name or label
    last_exc = None
    last_message = None
    attempts = 0
    out_of_budget = False
    deadline = time.monotonic() + total_budget

    for attempt in range(1, max_retries + 2):   # 1 initial attempt + max_retries
        attempts = attempt
        # Never let one attempt run past the budget, and never start one so
        # short it is guaranteed to time out before the server can answer.
        attempt_timeout = max(API_MIN_ATTEMPT,
                              min(timeout, deadline - time.monotonic()))
        try:
            # A fresh Request per attempt: urllib mutates the object while
            # sending it (Host/Content-length headers, redirect rewriting),
            # so replaying one that already hit the socket is not safe.
            class _NoRedirect(urllib.request.HTTPRedirectHandler):
                def redirect_request(self, req, fp, code, msg, headers, newurl):
                    return None
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.build_opener(_NoRedirect()).open(req, timeout=attempt_timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if auth_hint and e.code in (401, 403):
                raise PermanentAPIError(f"{label} 返回 HTTP {e.code}。{auth_hint}", e.code) from None
            error_body = e.read().decode("utf-8", "replace") if e.fp else ""
            print(f"[Sulphur API] {log_name} HTTP Error {e.code}: {error_body[:500]}")
            last_exc = e
            last_message = f"{label} returned HTTP {e.code}. {error_body[:200]}"
            if _is_model_not_found(error_body):
                # This gateway reports an unservable model as 503, which would
                # otherwise land in API_RETRYABLE_STATUS and burn four attempts
                # plus 14s of backoff on an error that never changes. Check it
                # BEFORE the status code and hand the caller a typed error it
                # can act on.
                raise ModelNotFoundError(last_message, model_name) from e
            if e.code not in API_RETRYABLE_STATUS:
                # 401 bad key, 400 bad payload, 413 too large: identical on
                # every retry, and identical on any other model too.
                raise PermanentAPIError(last_message, e.code) from e
            retry_after = _parse_retry_after(getattr(e, "headers", None))
        except Exception as e:
            # Timeout, connection reset, DNS failure, or a body truncated
            # mid-flight that json.loads could not parse — all worth another go.
            print(f"[Sulphur API] {log_name} request failed: {e}")
            last_exc = e
            last_message = f"{label} request failed (timeout/connection?): {e}"
            retry_after = None

        if attempt > max_retries:
            break
        delay = _retry_delay(attempt, retry_after)
        remaining = deadline - time.monotonic()
        if remaining < delay + API_MIN_ATTEMPT:
            # Backing off and trying again would blow the ceiling. Report the
            # failure now rather than leaving the job hanging for a retry that
            # has no time to succeed.
            print(f"[Sulphur API] {log_name} out of time budget "
                  f"({total_budget:.0f}s), not retrying")
            out_of_budget = True
            break
        print(f"[Sulphur API] {log_name} attempt {attempt}/{max_retries + 1} failed, "
              f"retrying in {delay:.1f}s")
        time.sleep(delay)

    if attempts > 1 or out_of_budget:
        detail = f"gave up after {attempts} attempt(s)"
        if out_of_budget:
            detail += f", {total_budget:.0f}s time budget exhausted"
        last_message = f"{last_message} ({detail})"
    raise RuntimeError(last_message) from last_exc


# ============================================================
# Node: Sulphur API Vision Prompt Enhancer (I2V via External API)
# ============================================================
class SulphurAPIVisionPromptEnhancer(io.ComfyNode):
    """Generate a prompt from text and optional reference media."""

    def _get_stored_key(self, provider):
        import json
        config_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(config_dir, "api_keys.json")
        if os.path.exists(config_path):
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    keys = json.load(f)
                    return keys.get(provider, "")
            except Exception as e:
                print(f"[Sulphur API] Error reading stored keys: {e}")
        return ""

    def _set_stored_key(self, provider, key):
        import json
        if not key or key.strip() == "" or "*" in key or key == "HIDDEN_KEY":
            return
        config_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(config_dir, "api_keys.json")
        keys = {}
        if os.path.exists(config_path):
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    keys = json.load(f)
            except Exception:
                pass
        keys[provider] = key.strip()
        try:
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(keys, f)
        except Exception as e:
            print(f"[Sulphur API] Error writing stored keys: {e}")

    @classmethod
    def _legacy_input_types(s):
        return {
            "required": {
                "api_provider": (["openai_compatible", "gemini"], ),
                "api_base_url": ("STRING", {"default": os.environ.get("SULPHUR_API_BASE_URL", ""), "multiline": False}),
                "api_key": ("STRING", {"default": "", "multiline": False}),
                # A dropdown, not free text: a mistyped name is the one
                # model failure the endpoint cannot distinguish from a model
                # that genuinely went away, so the safest fix is to make it
                # untypeable. Every production workflow already stores
                # "gemma4-31b-heretic-nvfp4", which is in MODEL_CHOICES, so
                # the stored values still validate.
                "model_name": (MODEL_CHOICES, {"default": "gemma4-31b-heretic-nvfp4"}),
                "image": ("IMAGE",),
                "system_prompt": ("STRING", {"multiline": True, "default": DEFAULT_VISION_SYSTEM_PROMPT_SIMPLE_I2V}),
                "user_prompt": ("STRING", {"multiline": True, "default": "Extend this scene into an intense, highly-detailed NSFW video."}),
                "video_duration": ("INT", {"default": 20, "min": 1, "max": 60, "step": 1, "display": "number"}),
                # These defaults mirror MODEL_PROFILES["gemma4-31b-heretic-nvfp4"],
                # which in turn mirrors what the live workflows actually run —
                # so a freshly dropped node behaves like production, and
                # switching models in the UI moves between two consistent sets
                # rather than between a default and a profile.
                #
                # Historical note, kept because it may still matter: the Heretic
                # / Gemma 4 model card recommends temperature=1.0, and an
                # earlier revision raised the default from 0.7 to 1.0 on the
                # finding that 0.7 was too conservative — the model fell back to
                # safer training-data paths, contributing to the "NSFW too tame"
                # failure mode. Production nonetheless settled on 0.7 and has run
                # that way since, so 0.7 is what these defaults follow. If tame
                # output resurfaces, temperature is the first knob to revisit.
                "max_tokens": ("INT", {"default": 2048, "min": 64, "max": 8192}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.1, "max": 2.0, "step": 0.1}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.1, "max": 1.0, "step": 0.05}),
                "frequency_penalty": ("FLOAT", {"default": 0.1, "min": -2.0, "max": 2.0, "step": 0.1}),
                "top_k": ("INT", {"default": 64, "min": 1, "max": 256, "step": 1}),
                "enable_thinking": ("BOOLEAN", {"default": True}),
            },
            # OPTIONAL, deliberately. Production submits workflows in API
            # format with every required key spelled out; a new *required* key
            # that the stored JSON does not carry makes ComfyUI reject the
            # whole workflow with "Required input is missing". As an optional
            # input it simply falls back to its default, so the live workflows
            # get model fallback without a single JSON edit.
            "optional": {
                "fallback_model": (FALLBACK_CHOICES, {"default": FALLBACK_AUTO}),
            },
        }

    @classmethod
    def define_schema(cls):
        # Keep every existing widget's name, default and relative order. The
        # legacy image socket becomes optional; new media inputs go at the end.
        inputs = []
        types = {"STRING": io.String, "INT": io.Int, "FLOAT": io.Float,
                 "BOOLEAN": io.Boolean, "IMAGE": io.Image}
        for group, definitions in cls._legacy_input_types().items():
            for name, definition in definitions.items():
                kind = definition[0]
                options = dict(definition[1]) if len(definition) > 1 else {}
                if "display" in options:
                    options["display_mode"] = io.NumberDisplay(options.pop("display"))
                options["optional"] = group == "optional" or name == "image"
                if name == "image":
                    options["tooltip"] = "Optional reference image. Leave all media inputs disconnected for text-to-video."
                if isinstance(kind, list):
                    inputs.append(io.Combo.Input(name, options=kind, **options))
                else:
                    inputs.append(types[kind].Input(name, **options))
        for name, prefix, input_type, limit, tooltip in (
            ("ref_images", "ref_image_", io.Image, MAX_REFERENCE_IMAGES,
             f"One picture per socket. Up to {MAX_REFERENCE_IMAGES} pictures total including image and omni."),
            ("ref_videos", "ref_video_", io.Image, 3, "Video IMAGE frames interpreted at 24fps."),
            ("ref_video_audios", "ref_video_audio_", io.Audio, 3, "Original soundtrack of the same-numbered ref_video_N. Only its label, duration and pairing are sent to the LLM."),
            ("ref_audios", "ref_audio_", io.Audio, 3, "Standalone reference audio, after video soundtracks in H3 numbering. Only its label, duration and role are sent to the LLM."),
        ):
            inputs.append(io.Autogrow.Input(name, optional=True,
                template=io.Autogrow.TemplatePrefix(
                    input=input_type.Input(prefix.rstrip("_"), tooltip=tooltip),
                    prefix=prefix, min=0, max=limit)))
        inputs.append(io.Custom(BUNDLE_TYPE).Input("media_bundle", optional=True,
                      tooltip="Timeline Director omni v1. Bundle media precedes direct inputs; merged H3 limits apply. Prompt labels use the bundle's original numbering and are remapped to H3 order."))
        return io.Schema(node_id="SulphurAPIVisionPromptEnhancer",
                         display_name="Sulphur API Vision Prompt Enhancer (Image+API)", category="Sulphur",
                         inputs=inputs, outputs=[io.String.Output(display_name="enhanced_prompt")])

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return time.time()

    @classmethod
    def validate_inputs(cls, model_name, fallback_model=FALLBACK_AUTO):
        # Accept saved Qwen values while presenting only current models in the UI.
        # Retired model names are replaced before probes or generation requests.
        # Linked widgets are unresolved during graph validation.
        if (model_name is not None and model_name not in MODEL_CHOICES
                and model_name not in LEGACY_MODEL_ALIASES):
            return f"Unknown model_name: {model_name}"
        if (fallback_model is not None and fallback_model not in FALLBACK_CHOICES
                and fallback_model not in LEGACY_MODEL_ALIASES):
            return f"Unknown fallback_model: {fallback_model}"
        return True

    @classmethod
    def execute(cls, **kwargs):
        # Saved v1.24.0 workflows may still link these removed widgets.
        # ComfyUI forwards linked values even after their schema entry is gone.
        for slot in range(3):
            kwargs.pop(f"ref_video_fps_{slot}", None)
        return io.NodeOutput(*cls().enhance_with_api(**kwargs))

    def _encode_image(self, image):
        return encode_image(image)

    def _call_gemini(self, api_key, model_name, system_prompt, user_prompt, img_base64, max_tokens=1024, temperature=1.0, top_p=0.95, top_k=64, max_retries=API_MAX_RETRIES, total_budget=API_TOTAL_BUDGET):
        """Call Google Gemini API with text and optional vision inputs."""
        import json

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"

        if img_base64 is None:
            parts = [{"text": user_prompt}]
        elif isinstance(img_base64, PreparedMedia):
            parts = img_base64.gemini_parts(user_prompt)
        else:
            parts = [
                {"inline_data": {"mime_type": "image/jpeg", "data": img_base64}},
                {"text": user_prompt},
            ]

        payload = {
            "system_instruction": {
                "parts": [{"text": system_prompt}]
            },
            "contents": [
                {
                    "role": "user",
                    "parts": parts,
                }
            ],
            "generationConfig": {
                "temperature": temperature,
                "topP": top_p,
                "topK": top_k,
                "maxOutputTokens": max_tokens
            },
            "safetySettings": [
                {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"}
            ]
        }

        data = json.dumps(payload).encode("utf-8")

        # Network jitter, 429 and 5xx are retried inside the helper; anything
        # that survives it RAISES so ComfyUI aborts the whole prompt job
        # immediately, instead of feeding an "Error: ..." string downstream
        # as the enhanced prompt and burning GPU time on a garbage run.
        result = _post_json_with_retry(
            url, data, {"Content-Type": "application/json", "X-Goog-Api-Key": api_key},
            label="Gemini API", max_retries=max_retries, total_budget=total_budget,
            model_name=model_name,
            auth_hint="请核对节点参数 api_key、环境变量 GEMINI_API_KEY，或本地 api_keys.json 中的 gemini 项。",
        )

        # Parse response
        try:
            candidates = result.get("candidates", [])
            if not candidates:
                block_reason = result.get("promptFeedback", {}).get("blockReason", "unknown")
                print(f"[Sulphur API] Gemini blocked response. Reason: {block_reason}")
                raise RuntimeError(f"Gemini blocked the response (reason: {block_reason}). Try adjusting your prompt or using a different API.")
            # Join ALL text parts — Gemini validly splits long answers into
            # several parts; reading only parts[0] discarded the real text
            # whenever the first part happened to be empty.
            content = "".join(p.get("text", "") for p in candidates[0]["content"]["parts"])
            if not content.strip():
                finish = candidates[0].get("finishReason", "unknown")
                raise RuntimeError(
                    f"Gemini returned HTTP 200 but the response text is empty "
                    f"(finishReason: {finish}) — no usable prompt text was produced. "
                    f"Raise max_tokens or adjust the prompt."
                )
            return content.strip()
        except (KeyError, IndexError) as e:
            print(f"[Sulphur API] Failed to parse Gemini response: {e}")
            print(f"[Sulphur API] Raw response: {json.dumps(result)[:500]}")
            raise RuntimeError(f"Failed to parse Gemini response: {e}") from e

    def _call_openai_compatible(self, api_key, model_name, api_base_url, system_prompt, user_prompt, img_base64, max_tokens=1024, temperature=1.0, top_p=0.95, top_k=64, frequency_penalty=0.0, max_retries=API_MAX_RETRIES, total_budget=API_TOTAL_BUDGET, enable_thinking=None):
        """Call OpenAI-compatible API with text and optional vision inputs."""
        import json

        if model_name in LEGACY_MODEL_ALIASES:
            model_name = LEGACY_MODEL_ALIASES[model_name]
            enable_thinking = _model_profile(model_name)["enable_thinking"]

        api_base_url = (api_base_url or "").strip() or os.environ.get("SULPHUR_API_BASE_URL", "").strip()
        if not api_base_url:
            raise ValueError(
                "[comfyui-sulphur-prompt-enhancer] 缺少必填配置 `api_base_url`（或环境变量 `SULPHUR_API_BASE_URL`）。"
                "原内网默认接口地址已脱敏移除，请在节点参数 `api_base_url` 中填写 OpenAI 兼容接口地址"
                "（例如 `https://<your-vllm-host>/v1`），或在运行环境变量中设置 `SULPHUR_API_BASE_URL` 后重试。"
            )
        # Smart URL construction: append /chat/completions
        base = api_base_url.rstrip('/')
        if base.endswith('/v1'):
            url = f"{base}/chat/completions"
        else:
            url = f"{base}/v1/chat/completions"
        print(f"[Sulphur API]   Request URL: {url}")

        if img_base64 is None:
            user_content = user_prompt
        elif isinstance(img_base64, PreparedMedia):
            user_content = img_base64.openai_parts(user_prompt)
        else:
            user_content = [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"}},
                {"type": "text", "text": user_prompt},
            ]

        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "frequency_penalty": frequency_penalty
        }

        # The deployed DeepSeek endpoint and legacy Qwen requests use this
        # chat-template switch. The fallback profile turns reasoning off so
        # the output budget is available for the expanded prompt.
        if enable_thinking is not None and (
                _is_qwen_family(model_name) or model_name == "deepseek-v41-flash-uncensored"):
            payload["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
            print(f"[Sulphur API]   {model_name} thinking: {'on' if enable_thinking else 'off'}")

        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "ComfyUI-Sulphur-Prompt-Enhancer/1.4",
            "Accept": "application/json"
        }

        # Network jitter, 429 and 5xx are retried inside the helper; anything
        # that survives it RAISES so ComfyUI aborts the whole prompt job
        # immediately, instead of feeding an "Error: ..." string downstream
        # as the enhanced prompt and burning GPU time on a garbage run.
        # Non-retryable statuses — 401 (bad/empty key on an auth-required
        # endpoint), 400, 404, 501 — are surfaced on the first attempt.
        result = _post_json_with_retry(
            url, data, headers,
            label="API", log_name="OpenAI API", max_retries=max_retries,
            total_budget=total_budget, model_name=model_name,
            auth_hint="请核对节点参数 api_key、环境变量 VLLM_API_KEY / OPENAI_API_KEY，"
                      "或本地 api_keys.json 中的 openai_compatible 项。",
        )

        try:
            content = result["choices"][0]["message"]["content"]
            if content is None or not content.strip():
                finish = result["choices"][0].get("finish_reason", "unknown")
                raise RuntimeError(
                    f"API returned HTTP 200 but message content is empty "
                    f"(finish_reason: {finish}) — no usable prompt text was produced."
                )
            return content.strip()
        except (KeyError, IndexError) as e:
            print(f"[Sulphur API] Failed to parse response: {e}")
            raise RuntimeError(f"Failed to parse API response: {e}") from e

    # -----------------------------------------------------------------
    # Two-step probe — see enhance_with_api() docstring for rationale.
    # -----------------------------------------------------------------
    _PROBE_SYSTEM = (
        "You analyze a reference image and pick two metadata values for a "
        "downstream video-generation prompt. Reply with EXACTLY two lines, "
        "nothing else. Do not preface, do not explain."
    )
    _PROBE_USER = (
        "Look at the reference image and reply with EXACTLY these two lines, "
        "in this order, nothing else:\n\n"
        "LANGUAGE: <ONE language matching the subject's apparent culture and "
        "setting — Mandarin Chinese for Han Chinese / hanfu / 古风 / 中国; "
        "Japanese for kimono / 着物 / 日本; Korean for hanbok / 한국; "
        "English for Western / North American; Spanish for Latina / Hispanic; "
        "default English if genuinely ambiguous>\n"
        "STYLE: <ONE short phrase describing the rendering medium of the "
        "image in your own words — e.g. 'photorealistic East Asian cinematic "
        "portrait, soft natural light', '2D anime cel-shaded illustration, "
        "hand-drawn line art', '3D rendered cinematic CG, subsurface skin "
        "shader', 'traditional Chinese ink illustration, soft watercolour'>"
    )

    @staticmethod
    def _parse_probe_response(text):
        """Pull LANGUAGE and STYLE values out of a two-line probe response.
        Returns (language, style) tuple of str-or-None. Tolerant of extra
        whitespace, markdown emphasis (** or *), surrounding quotes, and
        stray lines around the two target lines."""
        import re as _re
        def _clean(s):
            s = s.strip()
            # strip leading/trailing markdown emphasis + quotes + trailing punctuation
            for ch in ("**", "*", "`", "'", '"'):
                while s.startswith(ch):
                    s = s[len(ch):].strip()
                while s.endswith(ch):
                    s = s[:-len(ch)].strip()
            return s.rstrip(".,;").strip()
        language, style = None, None
        for raw in (text or "").splitlines():
            line = raw.strip().lstrip("*-•").strip()
            m = _re.match(r"^\**\s*LANGUAGE\s*[:：]\s*(.+?)\s*$", line, _re.IGNORECASE)
            if m and not language:
                language = _clean(m.group(1))
                continue
            m = _re.match(r"^\**\s*STYLE\s*[:：]\s*(.+?)\s*$", line, _re.IGNORECASE)
            if m and not style:
                style = _clean(m.group(1))
        return language, style

    def _probe_metadata(self, api_provider, api_base_url, api_key, model_name, img_base64):
        """Make a small, focused API call to commit LANGUAGE + STYLE before
        the main generation. Returns (language, style) tuple. On any failure
        returns (None, None) — main call proceeds without injection.

        Cost: one extra round-trip (~200 tokens) per generation. Worth it
        because Gemma 4 was demonstrably skipping these picks when buried in
        a long system prompt; pre-committing turns them into facts the
        main call only has to repeat.

        Deliberately runs with max_retries=0 and its own small time budget:
        this call is best-effort by design (its failure just skips the
        injection), and it runs BEFORE the main call, so whatever it spends
        adds to the job's total wall-clock. Capping it here is what keeps
        probe + main call inside the 180s ceiling — a ~200-token reply that
        has not arrived in 20s is not going to rescue this job."""
        try:
            if api_provider == "gemini":
                raw = self._call_gemini(
                    api_key, model_name, self._PROBE_SYSTEM, self._PROBE_USER,
                    img_base64, max_tokens=200, temperature=0.2,
                    max_retries=0, total_budget=API_PROBE_BUDGET,
                )
            else:
                raw = self._call_openai_compatible(
                    api_key, model_name, api_base_url, self._PROBE_SYSTEM,
                    self._PROBE_USER, img_base64, max_tokens=200, temperature=0.2,
                    max_retries=0, total_budget=API_PROBE_BUDGET, enable_thinking=False,
                )
            if not raw or raw.startswith("Error:"):
                print(f"[Sulphur API]   Probe call failed/empty: {raw[:200] if raw else '(none)'}")
                return (None, None)
            language, style = self._parse_probe_response(raw)
            if language or style:
                print(f"[Sulphur API]   Probe decided  LANGUAGE={language!r}  STYLE={style!r}")
            else:
                print(f"[Sulphur API]   Probe parsed nothing from: {raw[:200]!r}")
            return (language, style)
        except Exception as e:
            print(f"[Sulphur API]   Probe exception: {e}")
            return (None, None)

    def _call_one_model(self, api_provider, api_key, api_base_url, model_name,
                        system_prompt, user_prompt, img_base64, max_tokens,
                        temperature, top_p, top_k, frequency_penalty,
                        enable_thinking, total_budget):
        """One model, one budget. Raises on failure — the caller decides
        whether that failure is worth switching models over."""
        # Normalise the thinking marker for THIS model — the prompt arriving
        # here was prepared for whichever model was tried first.
        system_prompt = _apply_think_prefix(system_prompt, model_name, enable_thinking)

        if api_provider == "gemini":
            raw = self._call_gemini(
                api_key, model_name, system_prompt, user_prompt, img_base64,
                max_tokens, temperature, top_p, top_k,
                total_budget=total_budget,
            )
        else:
            raw = self._call_openai_compatible(
                api_key, model_name, api_base_url, system_prompt, user_prompt,
                img_base64, max_tokens, temperature, top_p, top_k, frequency_penalty,
                total_budget=total_budget, enable_thinking=enable_thinking,
            )

        print(f"[Sulphur API] Raw output from '{model_name}' ({len(raw)} chars):")
        print(f"[Sulphur API]   {raw[:300]}...")

        # Strip the thinking block HERE, not after the fallback layer: an answer
        # that cleans down to nothing is a failed generation, and the caller can
        # only treat it as one — and try the other model — if it finds out
        # before the fallback decision is made.
        cleaned = clean_think_tags(raw)
        if not cleaned.strip():
            raise RuntimeError(
                f"Model '{model_name}' returned output that was empty after "
                f"removing the thinking block (thinking likely ran past "
                f"max_tokens before the answer started)."
            )
        return cleaned

    def _call_with_fallback(self, api_provider, api_key, api_base_url, model_name,
                            system_prompt, user_prompt, img_base64, max_tokens,
                            temperature, top_p, top_k, frequency_penalty,
                            enable_thinking, fallback_model=FALLBACK_AUTO):
        """Run the main model, and on a model-level failure retry the whole
        thing on the fallback model.

        The division of labour matters: _post_json_with_retry already retries
        the transport (timeouts, resets, 429, real 5xx) against the SAME model,
        because those are endpoint problems a second identical request can fix.
        This layer exists for the failures where the model itself is the
        problem — its channel went offline, or it answered 200 with nothing
        usable — and only a DIFFERENT model can get past them.

        Budgets are separate on purpose: the fallback only ever starts after
        the main model has exhausted its own, so a shared clock would leave it
        no room to work."""
        def _run(name, mt, thinking, budget, sampling=None):
            s = sampling or {}
            return self._call_one_model(
                api_provider, api_key, api_base_url, name, system_prompt,
                user_prompt, img_base64, mt,
                s.get("temperature", temperature), s.get("top_p", top_p),
                s.get("top_k", top_k), frequency_penalty, thinking, budget,
            )

        fallback = _resolve_fallback(model_name, fallback_model)
        # gemini is a different vendor with its own model ids; the registry
        # holds openai-compatible names, so none of them can stand in for it.
        if api_provider == "gemini":
            fallback = None

        try:
            # Main model keeps the widget's sampling values — they were set
            # deliberately by whoever built the workflow.
            return _run(model_name, max_tokens, enable_thinking, API_TOTAL_BUDGET)

        except ModelNotFoundError as e:
            # The endpoint has no live channel for this name. Never falls back:
            # a wrong model name and a model that went away are byte-for-byte
            # the same error here, and quietly running the job on some other
            # model would hide a broken config instead of surfacing it. Fail
            # with everything needed to fix it in one look.
            available = _list_endpoint_models(api_base_url, api_key)
            _, suggestion = _diagnose_missing_model(model_name, available)
            listing = ", ".join(available) if available else "(could not list)"
            hint = f" Did you mean '{suggestion}'?" if suggestion else ""
            print(f"[Sulphur API] \u274c Model '{model_name}' is not available on this "
                  f"endpoint (model_not_found) — wrong name, or its channel is offline.")
            print(f"[Sulphur API]    Endpoint currently serves: {listing}")
            raise RuntimeError(
                f"Model '{model_name}' is not available on this endpoint "
                f"(model_not_found).{hint} Available models: {listing}"
            ) from e

        except PermanentAPIError:
            # Bad key, malformed payload, image too large — the fallback model
            # would reject it for exactly the same reason. Surface it as-is.
            raise

        except RuntimeError as e:
            # Everything else that survived the transport retries: the budget
            # ran out, or the model answered 200 with no usable text. Those are
            # failures a DIFFERENT model has a real chance of getting past.
            if not fallback:
                raise
            print(f"[Sulphur API] \u26a0\ufe0f  Main model '{model_name}' failed: {e}")
            print(f"[Sulphur API]    Falling back to '{fallback}'.")

        # The fallback runs on its OWN profile: nobody set widget values for
        # this model, and the main model's were tuned for a different one.
        prof = _model_profile(fallback)
        return _run(fallback,
                    prof.get("max_tokens", max_tokens),
                    prof.get("enable_thinking", False),
                    API_FALLBACK_BUDGET,
                    sampling=prof)

    def enhance_with_api(self, api_provider, api_base_url, api_key, model_name,
                         image=None, system_prompt="", user_prompt="", video_duration=20,
                         max_tokens=2048, temperature=0.7, top_p=0.95,
                         frequency_penalty=0.0, top_k=64, enable_thinking=True,
                         fallback_model=FALLBACK_AUTO, ref_images=None, ref_videos=None,
                         ref_video_audios=None, ref_audios=None, media_bundle=None):
        if model_name in LEGACY_MODEL_ALIASES:
            model_name = LEGACY_MODEL_ALIASES[model_name]
            enable_thinking = _model_profile(model_name)["enable_thinking"]
        print(f"\n[Sulphur API] ===== v{SULPHUR_NODE_VERSION} enhance_with_api() called =====")
        print(f"[Sulphur API] Provider: {api_provider}, Model: {model_name}")

        # Validate merged limits/pairing before credentials, encoding requests,
        # or retries. Encode once and reuse the same media on every attempt.
        if (image is not None and media_bundle is None
                and not any((ref_images, ref_videos, ref_video_audios, ref_audios))):
            # Preserve the legacy request layout and its first-image batch rule.
            img_base64 = self._encode_image(image)
            connected_counts = (1, 0, 0)
        else:
            img_base64 = prepare_media(
                image, ref_images, ref_videos, ref_video_audios, ref_audios, media_bundle,
            )
            if img_base64 is not None:
                system_prompt = img_base64.rewrite_text(system_prompt)
                user_prompt = img_base64.rewrite_text(user_prompt)
                connected_counts = (
                    img_base64.picture_count,
                    img_base64.video_count,
                    img_base64.audio_count,
                )
            else:
                connected_counts = (0, 0, 0)

        if img_base64 is None and not (user_prompt or "").strip():
            raise ValueError("无参考素材时 user_prompt 不能为空，请填写用户提示词。")

        # Check API key - support environment variable fallback, local storage fallback
        key_stripped = api_key.strip() if api_key else ""
        is_masked = all(c in ('*', '●') for c in key_stripped) if key_stripped else False
        
        from ._safe_net import assert_trusted_secret_endpoint, validate_remote_url
        used_server_secret = False
        if not key_stripped or is_masked or key_stripped == "HIDDEN_KEY":
            stored = self._get_stored_key(api_provider)
            if stored:
                api_key = stored
                used_server_secret = True
                print(f"[Sulphur API] Using server-side stored API key for {api_provider}")
            else:
                api_key = ""
        else:
            if os.environ.get("SULPHUR_ALLOW_KEY_PERSIST", "").strip() == "1":
                self._set_stored_key(api_provider, key_stripped)
            api_key = key_stripped

        if not api_key:
            if api_provider == "gemini":
                api_key = os.environ.get("GEMINI_API_KEY", "")
            else:
                api_key = os.environ.get("VLLM_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
            if api_key:
                used_server_secret = True

        if api_provider == "openai_compatible":
            api_base_url = (api_base_url or "").strip() or os.environ.get("SULPHUR_API_BASE_URL", "").strip()
            if not api_base_url:
                raise ValueError(
                    "[comfyui-sulphur-prompt-enhancer] 缺少必填配置 `api_base_url`（或环境变量 `SULPHUR_API_BASE_URL`）。"
                    "原内网默认接口地址已脱敏移除，请在节点参数 `api_base_url` 中填写 OpenAI 兼容接口地址"
                    "（例如 `https://<your-vllm-host>/v1`），或在运行环境变量中设置 `SULPHUR_API_BASE_URL` 后重试。"
                )
            # Local inference hosts must be configured by the administrator.
            validate_remote_url(
                api_base_url,
                allow_env_vars=("SULPHUR_API_BASE_URL", "SULPHUR_ALLOWED_HOSTS"),
                block_private=True,
            )
            if used_server_secret:
                assert_trusted_secret_endpoint(
                    api_base_url,
                    official_hosts=("api.openai.com",),
                    configured_url_envs=("SULPHUR_API_BASE_URL",),
                    allowlist_envs=("SULPHUR_ALLOWED_HOSTS",),
                    purpose="SulphurAPIVisionPromptEnhancer",
                )
        # 兼容本地无鉴权 vLLM；若目标服务返回 401/403 会明确提示补充 API Key
        if api_provider == "openai_compatible" and (not api_key or api_key.lower() == "none"):
            api_key = "none"  # vLLM accepts any string
            print(
                "[Sulphur API] 未检测到 api_key（原内置 api_keys.json 已脱敏移除，当前以无鉴权模式访问）；"
                "如目标服务需要鉴权，请填写节点参数 api_key、设置环境变量 VLLM_API_KEY / OPENAI_API_KEY，或在节点目录创建 api_keys.json。"
            )
        elif not api_key:
            env_var = "GEMINI_API_KEY" if api_provider == "gemini" else "VLLM_API_KEY / OPENAI_API_KEY"
            raise RuntimeError(
                f"[comfyui-sulphur-prompt-enhancer] 缺少必填配置 `api_key`（原内置 `api_keys.json` 已脱敏移除）。"
                f"请在节点参数 `api_key` 中填写密钥，或在环境变量中设置 `{env_var}`，或在节点目录创建 `api_keys.json` 后重试。"
            )

        # Without references, adapt only the empty or exact built-in I2V
        # default. Never replace a custom prompt based on matching keywords.
        if img_base64 is None:
            if (not (system_prompt or "").strip()
                    or system_prompt.strip() == DEFAULT_VISION_SYSTEM_PROMPT_SIMPLE_I2V.strip()):
                system_prompt = DEFAULT_TEXT_SYSTEM_PROMPT_T2V
            print("[Sulphur API] No reference media -> text-to-video prompt generation")
        elif is_default_system_prompt(system_prompt):
            system_prompt = DEFAULT_VISION_SYSTEM_PROMPT_SIMPLE_I2V
            print(f"[Sulphur API] Empty system prompt -> fallback to SIMPLE_I2V default")
        final_system_prompt = get_dynamic_system_prompt(system_prompt, video_duration)

        # When the system prompt uses H3 media tag rules (e.g. Full-Reference
        # Mode guide) or H3 multimodal inputs are supplied, enforce the exact
        # connected media counts so unconnected tags like <Video 1> do not leak
        # from guide examples into the output.
        h3_tag_rules = has_h3_tag_rules(system_prompt)
        tag_policy = (
            build_media_tag_policy(*connected_counts, user_prompt=user_prompt)
            if (h3_tag_rules or isinstance(img_base64, PreparedMedia))
            else None
        )
        if h3_tag_rules and tag_policy is not None:
            final_system_prompt = final_system_prompt + "\n\n" + format_media_tag_constraints(tag_policy)
            print(
                f"[Sulphur API] Injected H3 connected media constraints "
                f"(pictures={tag_policy.pictures}, videos={tag_policy.videos}, audios={tag_policy.audios})"
            )

        # Trigger thinking if enabled for Gemma 4 / heretic models
        # <|think|> is a Gemma control token. The old condition also matched
        # "heretic", which is in the qwen model's name too — that injected a
        # meaningless literal into qwen's system prompt. Qwen's thinking is
        # handled in _call_openai_compatible via chat_template_kwargs instead.
        if enable_thinking and _is_gemma_family(model_name):
            if not final_system_prompt.startswith("<|think|>"):
                final_system_prompt = "<|think|>\n" + final_system_prompt
                print(f"[Sulphur API] Prepended <|think|> to trigger thinking mode")

        # Two-step probe — only for the CINEMATIC_* template prompts, which
        # have the LANGUAGE: / STYLE: header lines the LLM was demonstrably
        # skipping (v1.13.0 + v1.14.x). For legacy system prompts we don't
        # know the schema, so the probe would just add latency.
        is_template_based = (
            "Segment 1:" in system_prompt
            or "Panel 1:" in system_prompt
            or "OUTPUT — fill in this template" in system_prompt
            or "fill in this template" in system_prompt
        )
        if is_template_based and img_base64 is not None:
            print(f"[Sulphur API] Template-based system prompt detected, probing for LANGUAGE+STYLE...")
            language, style = self._probe_metadata(
                api_provider, api_base_url, api_key, model_name, img_base64,
            )
            if language or style:
                # Inject the decided values at the top of the user prompt so
                # the main call only has to REPEAT them, not decide them.
                injection_lines = ["PRE-DECIDED METADATA (use these verbatim in the LANGUAGE: and STYLE: header lines, and in every [DIALOGUE] / [SETTING] block):"]
                if language:
                    injection_lines.append(f"  LANGUAGE: {language}")
                if style:
                    injection_lines.append(f"  STYLE: {style}")
                injection_lines.append("")  # blank line separator
                user_prompt = "\n".join(injection_lines) + "\n" + user_prompt

        _fb_preview = _resolve_fallback(model_name, fallback_model)
        print(f"[Sulphur API] Fallback: {_fb_preview or '(disabled)'}"
              f"{' [auto]' if fallback_model == FALLBACK_AUTO else ''}")
        print(f"[Sulphur API] Calling {api_provider} API...")

        # Call API — main model first, fallback model only if it gives up.
        content = self._call_with_fallback(
            api_provider, api_key, api_base_url, model_name,
            final_system_prompt, user_prompt, img_base64,
            max_tokens, temperature, top_p, top_k, frequency_penalty,
            enable_thinking, fallback_model,
        )

        # Post-output check for unconnected H3 media tags: retry once with an
        # explicit correction so the model rewrites cleanly; if invalid tags
        # still remain (or the retry fails), apply deterministic cleanup so
        # downstream strict_prompt_tags validation never rejects the output.
        if tag_policy is not None:
            invalid_tags = find_invalid_media_tags(content, tag_policy)
            if invalid_tags:
                print(
                    f"[Sulphur API] \u26a0\ufe0f  Output contained unconnected H3 media tag(s): "
                    f"{', '.join(invalid_tags)}. Retrying once with explicit tag correction..."
                )
                retry_user_prompt = build_media_tag_retry_prompt(user_prompt, invalid_tags, tag_policy)
                retry_temperature = min(temperature, 0.4)
                try:
                    retried = self._call_with_fallback(
                        api_provider, api_key, api_base_url, model_name,
                        final_system_prompt, retry_user_prompt, img_base64,
                        max_tokens, retry_temperature, top_p, top_k, frequency_penalty,
                        enable_thinking, fallback_model,
                    )
                    retried_invalid = find_invalid_media_tags(retried, tag_policy)
                    if not retried_invalid:
                        print("[Sulphur API] Tag correction retry succeeded with zero invalid tags.")
                        content = retried
                        invalid_tags = []
                    else:
                        print(
                            f"[Sulphur API] \u26a0\ufe0f  Retry still contained invalid tag(s): "
                            f"{', '.join(retried_invalid)}. Applying deterministic cleanup fallback."
                        )
                        content = retried
                        invalid_tags = retried_invalid
                except Exception as e:
                    print(
                        f"[Sulphur API] \u26a0\ufe0f  Tag correction retry failed ({e}). "
                        f"Applying deterministic cleanup fallback to initial output."
                    )
                if invalid_tags:
                    content = sanitize_invalid_media_tags(content, tag_policy)
                    print(f"[Sulphur API] Cleaned unconnected H3 media tag(s): {', '.join(invalid_tags)}")

        # _call_with_fallback already logged the raw output, stripped the
        # thinking block and rejected an empty result (switching models over
        # it where a fallback was available), so content is usable here.
        print(f"[Sulphur API] Final output ({len(content)} chars):")
        print(f"[Sulphur API]   {content[:300]}...")

        return (content,)

# Register custom API route for saving API keys securely
try:
    from server import PromptServer
    from aiohttp import web

    @PromptServer.instance.routes.post("/sulphur/save_key")
    async def save_key_route(request):
        import hmac as _hmac
        _tok = os.environ.get("SULPHUR_ADMIN_TOKEN", "")
        if not _tok:
            return web.json_response({"status": "error", "message": "Endpoint disabled without SULPHUR_ADMIN_TOKEN."}, status=403)
        _scheme, _, _sup = request.headers.get("Authorization", "").partition(" ")
        if _scheme.lower() != "bearer" or not _hmac.compare_digest(_sup.encode(), _tok.encode()):
            return web.json_response({"status": "error", "message": "Unauthorized."}, status=401)
        try:
            json_data = await request.json()
            provider = json_data.get("provider")
            key = json_data.get("key")
            if provider and key:
                node = SulphurAPIVisionPromptEnhancer()
                node._set_stored_key(provider, key)
                return web.json_response({"status": "success"})
        except Exception as e:
            return web.json_response({"status": "error", "message": str(e)}, status=500)
        return web.json_response({"status": "error", "message": "Invalid parameters"}, status=400)

    @PromptServer.instance.routes.get("/sulphur/model_profiles")
    async def model_profiles_route(request):
        """Serve MODEL_PROFILES to the web extension.

        The frontend applies these when the user picks a different model, so
        the values it writes into the widgets have to come from here — keeping
        a second copy in JavaScript would drift the moment a model is added or
        retuned."""
        return web.json_response({"profiles": MODEL_PROFILES})
except Exception as e:
    print(f"[Sulphur API] Failed to register custom routes: {e}")

class SulphurLTXResolutionAdapter:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "scaling_mode": (["Auto Select Presets", "Calculate Exact", "Landscape (768x512)", "Portrait (512x768)", "Square (512x512)"], {"default": "Auto Select Presets"}),
                "target_pixel_count": ("INT", {"default": 393216, "min": 65536, "max": 2097152, "step": 4096}),
                "upscale_target": (["1080p (1920 on long side)", "720p (1280 on long side)", "1.5x", "2x", "4x", "none"], {"default": "1.5x"}),
                "round_to": ("INT", {"default": 32, "min": 8, "max": 64, "step": 8}),
            }
        }

    RETURN_TYPES = ("INT", "INT", "INT", "INT", "INT", "INT", "IMAGE", "IMAGE", "FLOAT")
    RETURN_NAMES = ("width", "height", "upscale_width", "upscale_height", "final_width", "final_height", "resized_image", "upscale_image", "upscale_factor")
    FUNCTION = "adapt_resolution"
    CATEGORY = "Sulphur"

    def adapt_resolution(self, image, scaling_mode, target_pixel_count, upscale_target, round_to):
        import torch
        import torch.nn.functional as F
        import math

        # Get input image size [B, H, W, C]
        shape = image.shape
        in_h, in_w = shape[1], shape[2]
        aspect_ratio = in_w / in_h

        # Calculate base resolution for LTX Video
        if scaling_mode == "Landscape (768x512)":
            width, height = 768, 512
        elif scaling_mode == "Portrait (512x768)":
            width, height = 512, 768
        elif scaling_mode == "Square (512x512)":
            width, height = 512, 512
        elif scaling_mode == "Auto Select Presets":
            # Auto map based on aspect ratio
            if aspect_ratio > 1.2:
                width, height = 768, 512
            elif aspect_ratio < 0.8:
                width, height = 512, 768
            else:
                width, height = 512, 512
        else: # Calculate Exact
            # w * h = target_pixel_count
            # w / h = aspect_ratio -> w = h * aspect_ratio
            # h^2 * aspect_ratio = target_pixel_count -> h = sqrt(target_pixel_count / aspect_ratio)
            h_val = math.sqrt(target_pixel_count / aspect_ratio)
            w_val = h_val * aspect_ratio
            
            # Round to nearest multiple of round_to
            width = max(128, int(round(w_val / round_to) * round_to))
            height = max(128, int(round(h_val / round_to) * round_to))

        # Calculate upscale dimensions
        upscale_factor = 1.0
        if upscale_target == "none":
            upscale_width, upscale_height = width, height
        elif upscale_target == "1.5x":
            upscale_width = int(round((width * 1.5) / 8) * 8)
            upscale_height = int(round((height * 1.5) / 8) * 8)
            upscale_factor = 1.5
        elif upscale_target == "2x":
            upscale_width, upscale_height = width * 2, height * 2
            upscale_factor = 2.0
        elif upscale_target == "4x":
            upscale_width, upscale_height = width * 4, height * 4
            upscale_factor = 4.0
        elif upscale_target == "1080p (1920 on long side)":
            if width >= height: # Landscape
                upscale_width = 1920
                upscale_height = int(round((1920 / aspect_ratio) / 8) * 8)
            else: # Portrait
                upscale_height = 1920
                upscale_width = int(round((1920 * aspect_ratio) / 8) * 8)
            upscale_factor = float(upscale_width) / float(width)
        else: # 720p
            if width >= height: # Landscape
                upscale_width = 1280
                upscale_height = int(round((1280 / aspect_ratio) / 8) * 8)
            else: # Portrait
                upscale_height = 1280
                upscale_width = int(round((1280 * aspect_ratio) / 8) * 8)
            upscale_factor = float(upscale_width) / float(width)

        print(f"[Sulphur Adapter] Input: {in_w}x{in_h} (AR: {aspect_ratio:.3f})")
        print(f"[Sulphur Adapter] LTX Resolution: {width}x{height}")
        print(f"[Sulphur Adapter] Upscale Target ({upscale_target}): {upscale_width}x{upscale_height} (Factor: {upscale_factor:.3f}x)")

        # Calculate final 1080p width and height
        # Shorter edge should be exactly 1080
        if aspect_ratio >= 1.0: # Landscape or Square
            final_height = 1080
            final_width = int(round((1080 * aspect_ratio) / 8) * 8)
        else: # Portrait
            final_width = 1080
            final_height = int(round((1080 / aspect_ratio) / 8) * 8)

        # Resize image using PyTorch F.interpolate
        # image tensor is [B, H, W, C]
        img = image.permute(0, 3, 1, 2) # [B, C, H, W]
        img_resized = _om.guarded_interpolate(img, size=(height, width), mode="bicubic", align_corners=False)
        resized_image = img_resized.permute(0, 2, 3, 1) # [B, H, W, C]

        img_upscaled = _om.guarded_interpolate(img, size=(upscale_height, upscale_width), mode="bicubic", align_corners=False)
        upscale_image = img_upscaled.permute(0, 2, 3, 1) # [B, H, W, C]

        return (width, height, upscale_width, upscale_height, final_width, final_height, resized_image, upscale_image, upscale_factor)

# Module-level helper used by both splitters. The earlier line-based parser
# only kept inline text on the `Beat N: ...` line itself — that breaks for
# the v1.10+ CINEMATIC_* system prompts which emit MULTI-LINE structured
# panels (`Panel 1:\n[SUBJECT]: ...\n[ACTION]: ...`). With multi-line input
# the panel body lines were silently bucketed into global_parts and the
# panel ended up empty, triggering `At least one local prompt is required`
# downstream. This block-based version captures every non-marker line that
# follows a marker until the next marker (or EOF) into that marker's body.
_BEAT_MARKER_RE = __import__("re").compile(
    r'^\s*\*?\*?(?:Beat|Panel|Segment)\s*\*?(\d+)\*?(?:\s*\([^)]*\))?\s*[:：]\s*(.*)$',
    __import__("re").IGNORECASE,
)

# Tags inside a CINEMATIC_* OUTPUT TEMPLATE body. We strip the bracket
# prefix (CLIP doesn't benefit from "[SUBJECT]" / "[SETTING]" tokens) and
# preserve all visual and audio tags so they reach the text encoders.
_CINEMATIC_TAG_LINE_RE = __import__("re").compile(
    r"^\s*\*?\*?\[?(SUBJECT|SETTING|ACTION|SUBJECT_DELTA|CAMERA|CAMERA_DELTA|CAMERA_PLAN|COLOR_GRADE|DIALOGUE|AMBIENT|AMBIENT_DELTA)\]?\(?\)?\*?\*?\s*[:：]?\s*(.*)$",
    __import__("re").IGNORECASE,
)
# Tags that carry VISUAL and AUDIO content — we keep the value but drop the prefix.
_CINEMATIC_KEEP_TAGS = {"SUBJECT", "SETTING", "ACTION", "SUBJECT_DELTA",
                        "CAMERA_PLAN", "COLOR_GRADE", "CAMERA", "CAMERA_DELTA",
                        "DIALOGUE", "AMBIENT", "AMBIENT_DELTA"}
# Header meta lines that should NEVER reach CLIP (they're for the LLM only).
_CINEMATIC_META_LINE_RE = __import__("re").compile(
    r"^\s*(LANGUAGE|STYLE|Global)\s*[:：]\s*(.*)$",
    __import__("re").IGNORECASE,
)

def _clean_for_clip(text):
    """
    Strip OUTPUT-TEMPLATE noise so CLIP gets clean visual descriptors.

    - LANGUAGE:/STYLE:/Global: header lines → dropped entirely
    - [CAMERA]/[DIALOGUE]/[AMBIENT] (and *_DELTA variants) → dropped
      (these are non-visual; CAMERA / shot-size info is short enough
      to inline into [SETTING] if the LLM follows the template, and we
      lose audio cue specificity but gain visual signal purity)
    - [SUBJECT]/[SETTING]/[ACTION]/[SUBJECT_DELTA]/[CAMERA_PLAN]/[COLOR_GRADE]
      → bracket prefix stripped, value kept
    - Legacy (untagged) prompts → returned as-is

    The function is idempotent and safe on text that doesn't follow the
    template at all (passes through unchanged minus the meta headers).
    """
    if not text:
        return text
    out_lines = []
    for raw in text.split("\n"):
        line = raw.rstrip()
        if not line.strip():
            if out_lines and out_lines[-1].strip():
                out_lines.append("")  # keep paragraph breaks
            continue
        # Drop meta headers (LANGUAGE:, STYLE:, Global:)
        if _CINEMATIC_META_LINE_RE.match(line.lstrip()):
            continue
        # Match [TAG] ... lines
        m = _CINEMATIC_TAG_LINE_RE.match(line.lstrip())
        if m:
            tag = m.group(1).upper()
            value = m.group(2).strip()
            if tag in _CINEMATIC_KEEP_TAGS:
                if value:
                    out_lines.append(value)
                # else: empty tag — drop quietly
            # else: CAMERA / DIALOGUE / AMBIENT / *_DELTA — drop the whole line
            continue
        # Plain line — keep as-is
        out_lines.append(line)
    # Collapse repeated blank lines and trim
    cleaned = "\n".join(out_lines).strip()
    while "\n\n\n" in cleaned:
        cleaned = cleaned.replace("\n\n\n", "\n\n")
    return cleaned

def _split_into_beats(text):
    """
    Block-based beat splitter.

    Returns (global_text, beats_dict). global_text is everything before
    the FIRST beat marker (typically the LLM's "Global:" block, if any).
    beats_dict maps int beat number -> the full multi-line body of that
    beat, with any inline text from the marker line itself preserved.
    """
    global_lines = []
    beats = {}              # {num: [list of body lines]}
    current_num = None
    for raw in (text or "").split("\n"):
        line = raw.rstrip()
        m = _BEAT_MARKER_RE.match(line.lstrip())
        if m:
            current_num = int(m.group(1))
            inline = m.group(2).strip()
            beats[current_num] = [inline] if inline else []
        elif current_num is None:
            if line.strip():
                global_lines.append(line)
        else:
            beats[current_num].append(line)
    return (
        "\n".join(global_lines).strip(),
        {n: "\n".join(ls).strip() for n, ls in beats.items()},
    )

class SulphurPromptSplitterForMultiFrame:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "enhanced_prompt": ("STRING", {"multiline": True}),
                "frame_count_1": ("INT", {"default": 145, "min": 1, "max": 1000}),
                "frame_count_2": ("INT", {"default": 96, "min": 1, "max": 1000}),
                "frame_count_3": ("INT", {"default": 120, "min": 1, "max": 1000}),
                "frame_count_4": ("INT", {"default": 120, "min": 1, "max": 1000}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING",
                    "STRING", "STRING", "STRING", "STRING",
                    "INT", "INT", "INT", "INT")
    RETURN_NAMES = ("global_prompt", "local_prompts", "character_prompt", "scene_prompts", "segment_lengths",
                    "panel_1_prompt", "panel_2_prompt", "panel_3_prompt", "panel_4_prompt",
                    "length_1", "length_2", "length_3", "length_4")
    FUNCTION = "split"
    CATEGORY = "Sulphur"

    def split(self, enhanced_prompt, frame_count_1, frame_count_2, frame_count_3, frame_count_4):
        # Block-based parse — captures multi-line panel bodies (the v1.10+
        # CINEMATIC_CONTINUOUS prompt emits Panel N: followed by several
        # [TAG]: ... lines, all of which belong to that panel).
        global_text, beats = _split_into_beats(enhanced_prompt)

        if not beats:
            # Fallbacks for unstructured LLM output.
            paragraphs = [p.strip() for p in enhanced_prompt.split('\n\n') if p.strip()]
            if len(paragraphs) >= 4:
                for idx, p in enumerate(paragraphs[:4]):
                    beats[idx + 1] = p
            else:
                sentences = re.split(r'(?<=[.!?])\s+', enhanced_prompt)
                for idx in range(4):
                    beats[idx + 1] = sentences[idx] if idx < len(sentences) else "Continue the action smoothly."

        # Strip OUTPUT-TEMPLATE noise (LANGUAGE:/STYLE: headers, [CAMERA]/
        # [DIALOGUE]/[AMBIENT] non-visual blocks, and the [TAG] prefixes
        # from [SUBJECT]/[SETTING]/[ACTION] visual blocks) before any of
        # this text reaches CLIPTextEncode downstream. CLIP doesn't
        # benefit from structural tokens; they dilute the visual signal.
        global_text = _clean_for_clip(global_text)
        beats = {n: _clean_for_clip(b) for n, b in beats.items()}

        character_prompt = global_text or "A beautiful character, photorealistic style"
        # Legacy fields kept for back-compat with any older consumer of the
        # split outputs; the new structured prompts fold camera + quality
        # tags into the per-panel bodies so these end up empty.
        camera_work = ""
        quality_tags = ""
        
        scene_lines = []
        local_prompts_list = []
        for i in range(1, 5):
            beat_text = beats.get(i, "Continue the action smoothly.")
            scene_lines.append(f"Panel {i}: {beat_text}")
            local_prompts_list.append(beat_text)
            
        scene_prompts = "\n".join(scene_lines)
        local_prompts = " | ".join(local_prompts_list)
        
        global_prompt_list = [character_prompt]
        if camera_work:
            global_prompt_list.append(camera_work)
        if quality_tags:
            global_prompt_list.append(quality_tags)
        global_prompt = ", ".join(global_prompt_list)
        
        segment_lengths = f"{frame_count_1}, {frame_count_2}, {frame_count_3}, {frame_count_4}"

        # Separate panel outputs (for direct wiring into PromptRelay wrapper)
        panel_prompts = [local_prompts_list[i] if i < len(local_prompts_list) else "Continue the action smoothly."
                         for i in range(4)]
        lengths = [int(frame_count_1), int(frame_count_2), int(frame_count_3), int(frame_count_4)]

        print(f"[Sulphur Splitter MultiFrame] Split finished.")
        print(f"  Character: {character_prompt[:100]}...")
        print(f"  Scene: {scene_prompts[:100]}...")

        return (global_prompt, local_prompts, character_prompt, scene_prompts, segment_lengths,
                panel_prompts[0], panel_prompts[1], panel_prompts[2], panel_prompts[3],
                lengths[0], lengths[1], lengths[2], lengths[3])

class SulphurPromptSplitterForChaining:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "enhanced_prompt": ("STRING", {"multiline": True}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("global_prompt", "segment_1_prompt", "segment_2_prompt", "segment_3_prompt")
    FUNCTION = "split"
    CATEGORY = "Sulphur"

    def split(self, enhanced_prompt):
        # Block-based parse — see _split_into_beats() for rationale.
        global_text, beats = _split_into_beats(enhanced_prompt)

        if not beats:
            paragraphs = [p.strip() for p in enhanced_prompt.split('\n\n') if p.strip()]
            if len(paragraphs) >= 3:
                for idx, p in enumerate(paragraphs[:3]):
                    beats[idx + 1] = p
            else:
                sentences = re.split(r'(?<=[.!?])\s+', enhanced_prompt)
                for idx in range(3):
                    beats[idx + 1] = sentences[idx] if idx < len(sentences) else "Continue the action smoothly."

        # Strip OUTPUT-TEMPLATE noise (LANGUAGE:/STYLE: headers, [CAMERA]/
        # [DIALOGUE]/[AMBIENT] non-visual blocks, [TAG] prefixes from
        # visual blocks) — see _clean_for_clip() docstring. CLIP gets a
        # purer visual signal; LTX 2.3's audio prompt path shares the
        # same string, so we lose some dialogue-language specificity in
        # exchange for sharper visual conditioning.
        global_text = _clean_for_clip(global_text)
        beats = {n: _clean_for_clip(b) for n, b in beats.items()}

        character_desc = global_text or "A character, photorealistic style"
        
        seg_1 = beats.get(1, "Initial scene starting.")
        seg_2 = beats.get(2, "Action progressing.")
        seg_3 = beats.get(3, "Action concluding.")
        
        segment_1_prompt = f"{character_desc}, {seg_1}"
        segment_2_prompt = f"{character_desc}, {seg_2}"
        segment_3_prompt = f"{character_desc}, {seg_3}"
        
        global_prompt = character_desc
        
        print(f"[Sulphur Splitter Chaining] Split finished.")
        print(f"  Segment 1: {segment_1_prompt[:100]}...")
        print(f"  Segment 2: {segment_2_prompt[:100]}...")
        print(f"  Segment 3: {segment_3_prompt[:100]}...")

        return (global_prompt, segment_1_prompt, segment_2_prompt, segment_3_prompt)

# ============================================================
# ComfyUI node-class lookup helper.
# Used by SulphurAutoregressiveChain to call LTX custom nodes
# (LTXVAddGuideMulti, LTXVConditioning, etc.) at runtime without
# importing their modules directly.
# ============================================================
def _comfy_node_cls(name, install_hint=""):
    try:
        import nodes as comfy_nodes
    except ImportError:
        raise RuntimeError("ComfyUI 'nodes' module unavailable — this node only runs inside ComfyUI.")
    cls = comfy_nodes.NODE_CLASS_MAPPINGS.get(name)
    if cls is None:
        msg = f"Required ComfyUI node '{name}' not found in NODE_CLASS_MAPPINGS."
        if install_hint:
            msg += f" Install: {install_hint}"
        raise RuntimeError(msg)
    return cls

def _call_comfy_node(name, install_hint="", **kwargs):
    cls = _comfy_node_cls(name, install_hint)
    inst = cls()
    fn = getattr(inst, cls.FUNCTION)
    return fn(**kwargs)

# ============================================================
# Node: SulphurMultiFrameImageBroadcast
# Takes one reference image and broadcasts it into 4 identical
# image outputs plus 4 spaced frame indices, for direct wiring
# into LTXVAddGuideMulti.image_1..image_4 / frame_idx_1..4.
# ============================================================
class SulphurMultiFrameImageBroadcast:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "total_frames": ("INT", {"default": 481, "min": 9, "max": 4096}),
                "frame_idx_1": ("INT", {"default": 0, "min": 0, "max": 4096}),
                "frame_idx_2": ("INT", {"default": 144, "min": 0, "max": 4096}),
                "frame_idx_3": ("INT", {"default": 240, "min": 0, "max": 4096}),
                "frame_idx_4": ("INT", {"default": 360, "min": 0, "max": 4096}),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "INT", "INT", "INT", "INT")
    RETURN_NAMES = ("image_1", "image_2", "image_3", "image_4", "idx_1", "idx_2", "idx_3", "idx_4")
    FUNCTION = "broadcast"
    CATEGORY = "Sulphur"

    def broadcast(self, image, total_frames, frame_idx_1, frame_idx_2, frame_idx_3, frame_idx_4):
        clamped = [min(max(0, idx), max(0, total_frames - 1))
                   for idx in (frame_idx_1, frame_idx_2, frame_idx_3, frame_idx_4)]
        print(f"[Sulphur Broadcast] total_frames={total_frames}, idx={clamped}")
        return (image, image, image, image, clamped[0], clamped[1], clamped[2], clamped[3])

# ============================================================
# Node: SulphurAutoregressiveChain
# Runs N segments of (AddGuide → base sample → upsample → AddGuide
# → upscale sample → VAE decode), feeding each segment's last
# decoded frame back as the guide for the next.
# ============================================================
DEFAULT_CHAIN_NEGATIVE = ("blurry, oversaturated, pixelated, low resolution, grainy, distorted, "
                          "noise, compression artifacts, jpeg artifacts, glitches, watermark, text, "
                          "logo, signature, copyright, subtitles, distorted sound, saturated sound, loud")

# ============================================================
# Node: SulphurPromptRelayEncodeTimeline
# Wraps the upstream `PromptRelayEncodeTimeline` custom node from the LTX
# pack so it can be driven dynamically (from STRING inputs + INT lengths
# coming out of SulphurPromptSplitterForMultiFrame) instead of hard-coded
# widget JSON. Internally builds the `segments` JSON payload, then calls
# PromptRelayEncodeTimeline via NODE_CLASS_MAPPINGS lookup. Returns the
# same (MODEL, CONDITIONING) tuple as the original node.
# ============================================================
_PANEL_COLORS = ["#e07b3a", "#4f8edc", "#5cb85c", "#d9534f"]

class SulphurPromptRelayEncodeTimeline:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model":            ("MODEL",),
                "clip":             ("CLIP",),
                "latent":           ("LATENT",),
                "global_prompt":    ("STRING", {"multiline": True, "default": ""}),
                "panel_1_prompt":   ("STRING", {"multiline": True, "default": ""}),
                "panel_2_prompt":   ("STRING", {"multiline": True, "default": ""}),
                "panel_3_prompt":   ("STRING", {"multiline": True, "default": ""}),
                "panel_4_prompt":   ("STRING", {"multiline": True, "default": ""}),
                "length_1":         ("INT", {"default": 145, "min": 1, "max": 1000}),
                "length_2":         ("INT", {"default": 96,  "min": 1, "max": 1000}),
                "length_3":         ("INT", {"default": 120, "min": 1, "max": 1000}),
                "length_4":         ("INT", {"default": 120, "min": 1, "max": 1000}),
            },
            "optional": {
                "relay_options": ("RELAY_OPTIONS",),
            },
        }

    RETURN_TYPES = ("MODEL", "CONDITIONING")
    RETURN_NAMES = ("model", "positive")
    FUNCTION = "relay"
    CATEGORY = "Sulphur"

    @classmethod
    def IS_CHANGED(s, **kwargs):
        return time.time()

    def relay(self, model, clip, latent, global_prompt,
              panel_1_prompt, panel_2_prompt, panel_3_prompt, panel_4_prompt,
              length_1, length_2, length_3, length_4,
              relay_options=None):
        import json as _json

        prompts = [panel_1_prompt, panel_2_prompt, panel_3_prompt, panel_4_prompt]
        lengths = [int(length_1), int(length_2), int(length_3), int(length_4)]
        total_frames = sum(lengths)

        # Build the three auto-populated fields the timeline editor would
        # normally fill in. Schema reverse-engineered from the base
        # workflow's PromptRelayEncodeTimeline widget values:
        #   - timeline_data:    JSON {"segments":[{prompt, length, color}, ...]}
        #   - local_prompts:    " | "-joined panel prompts
        #   - segment_lengths:  comma-separated frame counts (e.g. "145, 96, 120, 120")
        segments = [
            {"prompt": (prompts[i] or "").strip(),
             "length": lengths[i],
             "color":  _PANEL_COLORS[i]}
            for i in range(4)
        ]
        timeline_data    = _json.dumps({"segments": segments}, ensure_ascii=False)
        local_prompts    = " | ".join((p or "").strip() for p in prompts)
        segment_lengths  = ", ".join(str(L) for L in lengths)

        print(f"[Sulphur Relay] timeline_data {len(timeline_data)} chars, "
              f"max_frames={total_frames}, lengths={segment_lengths}")

        kwargs = dict(
            model=model, clip=clip, latent=latent,
            global_prompt=global_prompt or "",
            max_frames=total_frames,
            timeline_data=timeline_data,
            local_prompts=local_prompts,
            segment_lengths=segment_lengths,
            epsilon=0.001,
        )
        if relay_options is not None:
            kwargs["relay_options"] = relay_options

        try:
            return _call_comfy_node("PromptRelayEncodeTimeline", **kwargs)
        except TypeError as e:
            # Surface the real signature so the next API drift is easy to fix.
            try:
                cls = _comfy_node_cls("PromptRelayEncodeTimeline")
                print(f"[Sulphur Relay] PromptRelayEncodeTimeline.INPUT_TYPES = {cls.INPUT_TYPES()}")
            except Exception:
                pass
            raise RuntimeError(
                f"PromptRelayEncodeTimeline call failed: {e}. The LTX node's "
                f"INPUT_TYPES has drifted again — compare the printed schema "
                f"above with the kwargs in SulphurPromptRelayEncodeTimeline.relay()."
            )

def _color_match_mean_std(src, ref):
    """
    Reinhard-style mean-std color transfer in RGB space.

    src, ref: float tensors shaped [N, H, W, C] in [0, 1] (ComfyUI IMAGE).
    Returns src nudged so its per-channel mean and std match ref's, then
    clamped back to [0, 1]. We skip the LAB conversion the original
    Reinhard paper uses — for consecutive clips of the same scene the
    grades aren't wildly different, and pure RGB stats are good enough
    without dragging in opencv/skimage.

    Why this exists: each chain segment is sampled independently with a
    different seed, so VAE decode produces a slightly different colour
    grade per segment. The result is a visible "cut" between segments
    even when the camera and subject are continuous. Matching seg N>1
    stats to seg 1 (or to seg N-1) papers over the drift.
    """
    # Stats are taken over time + spatial dims, leaving per-channel scalars.
    dims = (0, 1, 2)
    src_mean = src.mean(dim=dims, keepdim=True)
    src_std  = src.std (dim=dims, keepdim=True).clamp(min=1e-6)
    ref_mean = ref.mean(dim=dims, keepdim=True)
    ref_std  = ref.std (dim=dims, keepdim=True).clamp(min=1e-6)
    out = (src - src_mean) * (ref_std / src_std) + ref_mean
    return out.clamp(0.0, 1.0)

class SulphurAutoregressiveChain:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model_base": ("MODEL",),
                "model_upscale": ("MODEL",),
                "clip": ("CLIP",),
                "vae_video": ("VAE",),
                "audio_vae": ("VAE",),
                "latent_upscale_model": ("LATENT_UPSCALE_MODEL",),
                "first_frame_image": ("IMAGE",),
                "negative_conditioning": ("CONDITIONING",),
                "sampler_base": ("SAMPLER",),
                "sigmas_base": ("SIGMAS",),
                "sampler_upscale": ("SAMPLER",),
                "sigmas_upscale": ("SIGMAS",),
                "global_prompt": ("STRING", {"multiline": True, "default": ""}),
                "segment_1_prompt": ("STRING", {"multiline": True, "default": ""}),
                "segment_2_prompt": ("STRING", {"multiline": True, "default": ""}),
                "segment_3_prompt": ("STRING", {"multiline": True, "default": ""}),
                "segment_count": ("INT", {"default": 3, "min": 1, "max": 3}),
                "frames_per_segment": ("INT", {"default": 481, "min": 9, "max": 481, "step": 8}),
                # chain_mode controls how each segment's guide image is chosen:
                #   "subject_reference"  -> every segment uses the original input
                #                           image with low strength. Same character,
                #                           free scene/camera variation. The "short
                #                           film" mode.
                #   "autoregressive_frame" -> each segment uses the previous segment's
                #                             last frame at full strength. Strict
                #                             visual continuity (single long shot).
                "chain_mode": (["subject_reference", "autoregressive_frame"],
                               {"default": "subject_reference"}),
                # SR mode: higher strength = stronger identity lock to the
                # reference image across independent segments, but less motion
                # freedom. 0.7 is a balanced default; lower it (0.4-0.6) if
                # the subject gets stuck in a frozen pose between scenes.
                "guide_strength": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05}),
                # AR mode: the previous segment's last frame is the next
                # segment's guide. Needs HIGH strength (0.8-0.95) or motion
                # restarts and the face drifts across segment boundaries.
                "autoregressive_guide_strength": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.05}),
                # AR mode: how many frames from the tail of segment N feed
                # forward as the guide clip at the head of segment N+1.
                # Using 1 frame (the legacy behaviour) gives LTX no motion-
                # trajectory context, so motion stalls / restarts at each
                # segment boundary. 8 frames @ 24fps = ~333ms of motion
                # carryover — long enough for the model to extrapolate the
                # in-progress action. We append `images[K:]` for segments
                # 2+ so the K guide frames don't appear twice in the final
                # video. K is auto-clamped to keep at least 1 new frame.
                "autoregressive_guide_frames": ("INT", {"default": 8, "min": 1, "max": 32, "step": 1}),
                # Cross-segment colour matching — papers over the "colour
                # jumps at cuts" caused by each segment being VAE-decoded
                # with a different seed.
                #   "off":            no correction (original behaviour)
                #   "match_first":    every segment 2+ has its mean/std
                #                     remapped to segment 1's RGB stats —
                #                     enforces a single global grade. Best
                #                     for AR mode (continuous shot).
                #   "match_previous": each segment matches the segment
                #                     before it — smooth gradient. Best
                #                     for SR mode if the scenes share a
                #                     mood but may shift over time.
                "cross_segment_color_match": (["off", "match_first", "match_previous"],
                                              {"default": "match_first"}),
                # SR mode only: how many frames to drop from the START of
                # every segment 2+ on append. LTXVAddGuide with the reference
                # image at frame_idx=0 makes the model snap to "subject in
                # reference pose" for ~K frames before transitioning to the
                # segment's actual action. Without this drop, the reference
                # pose visibly resets at every segment cut (segment 2 at 20s,
                # segment 3 at 40s, etc.). Dropping these K frames hides the
                # snap-back; segment cuts feel like time-skip cuts. Segment 1
                # keeps its K frames because the initial reference pose IS
                # the intended first frame of the video.
                "subject_reference_intro_skip": ("INT", {"default": 8, "min": 0, "max": 32, "step": 1}),
                "auto_resolution": ("BOOLEAN", {"default": True}),
                "target_pixel_count": ("INT", {"default": 393216, "min": 65536, "max": 2097152, "step": 4096}),
                "width": ("INT", {"default": 768, "min": 64, "max": 2048, "step": 8}),
                "height": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 8}),
                "cfg_base": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "cfg_upscale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 60.0, "step": 1.0}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            }
        }

    RETURN_TYPES = ("IMAGE", "AUDIO")
    RETURN_NAMES = ("video_frames", "audio")
    FUNCTION = "chain"
    CATEGORY = "Sulphur"

    @classmethod
    def IS_CHANGED(s, **kwargs):
        return time.time()

    def _add_guide(self, *, positive, negative, vae, latent, image, frame_idx, strength=1.0):
        """
        Add a single guide image at `frame_idx`.

        We use the non-Multi `LTXVAddGuide` because LTXVAddGuideMulti uses a
        COMFY_DYNAMICCOMBO_V3 input — its image_N/frame_idx_N/strength_N
        kwargs are nested under the `num_guides` combo and cannot be passed
        as flat keyword arguments to `execute()`. LTXVAddGuide has a simple
        flat signature (positive, negative, vae, latent, image, frame_idx,
        strength) which is exactly what we need for one-guide-per-segment.
        """
        return _call_comfy_node(
            "LTXVAddGuide",
            positive=positive, negative=negative, vae=vae, latent=latent,
            image=image, frame_idx=frame_idx, strength=float(strength),
        )

    def chain(self, model_base, model_upscale, clip, vae_video, audio_vae,
              latent_upscale_model, first_frame_image, negative_conditioning,
              sampler_base, sigmas_base, sampler_upscale, sigmas_upscale,
              global_prompt, segment_1_prompt, segment_2_prompt, segment_3_prompt,
              segment_count, frames_per_segment, chain_mode,
              guide_strength, autoregressive_guide_strength,
              autoregressive_guide_frames,
              cross_segment_color_match,
              subject_reference_intro_skip,
              auto_resolution, target_pixel_count,
              width, height, cfg_base, cfg_upscale, fps, seed):
        import math
        # Pick the right strength for the mode. SR mode and AR mode need very
        # different anchoring — see INPUT_TYPES comments above.
        effective_strength = (
            autoregressive_guide_strength if chain_mode == "autoregressive_frame"
            else guide_strength
        )
        print(f"\n[Sulphur Chain] ===== v{SULPHUR_NODE_VERSION} chain() called =====")
        print(f"[Sulphur Chain] mode={chain_mode}, effective_strength={effective_strength} "
              f"(SR={guide_strength}, AR={autoregressive_guide_strength})")

        # ---- Auto-derive resolution from input image aspect ratio ---------
        # The input image's shape is [B, H, W, C]. Preserve aspect, snap
        # spatial dims to multiples of 32 (LTX latent compression).
        if auto_resolution and first_frame_image is not None:
            in_h, in_w = int(first_frame_image.shape[1]), int(first_frame_image.shape[2])
            if in_h > 0 and in_w > 0:
                aspect = in_w / in_h
                target = float(target_pixel_count) if target_pixel_count else 393216.0
                new_h = math.sqrt(target / aspect)
                new_w = new_h * aspect
                round_to = 32
                width = max(128, int(round(new_w / round_to) * round_to))
                height = max(128, int(round(new_h / round_to) * round_to))
                print(f"[Sulphur Chain] auto-resolution: input={in_w}x{in_h} (AR={aspect:.3f}) "
                      f"-> {width}x{height} (target~{target_pixel_count}px)")
        print(f"[Sulphur Chain] segments={segment_count}, frames/seg={frames_per_segment}, "
              f"{width}x{height}@{fps}fps, seed={seed}")

        # Round frames_per_segment to LTX-valid count (8k+1)
        fps_int = max(1, int(round(fps)))
        if (frames_per_segment - 1) % 8 != 0:
            frames_per_segment = ((frames_per_segment - 1) // 8) * 8 + 1
            print(f"[Sulphur Chain] frames_per_segment snapped to LTX-valid {frames_per_segment}")

        # Collect non-empty segment prompts
        all_seg = [segment_1_prompt, segment_2_prompt, segment_3_prompt][:max(1, min(3, segment_count))]
        seg_prompts = [s for s in all_seg if s and s.strip()]
        if not seg_prompts:
            seg_prompts = [global_prompt or "smooth continuous camera, cinematic lighting"]
        print(f"[Sulphur Chain] {len(seg_prompts)} non-empty segment prompts")

        # Pre-encode positive conditioning for each segment
        positive_conds = []
        gp = (global_prompt or "").strip()
        for i, sp in enumerate(seg_prompts):
            text = f"{gp}\n{sp.strip()}" if gp else sp.strip()
            (cond,) = _call_comfy_node("CLIPTextEncode", clip=clip, text=text)
            positive_conds.append(cond)
            print(f"[Sulphur Chain]   seg {i+1} prompt encoded ({len(text)} chars)")
            
        # ===================================================================
        # PHASE 1: Base-pass Loop (Execute all base resolutions sequentially)
        # ===================================================================
        latent_base_list = []
        guide_image_base = first_frame_image  # Start with the initial reference photo

        for seg_idx, pos_cond in enumerate(positive_conds):
            seg_seed = (seed + seg_idx * 1000003) & 0xFFFFFFFFFFFFFFFF
            
            # Compute actual guide strength for this segment
            if chain_mode == "autoregressive_frame":
                seg_strength = autoregressive_guide_strength
            else:
                # subject_reference mode: decay strength for seg 2+ to prevent pose hijacking
                if seg_idx == 0:
                    seg_strength = guide_strength
                else:
                    seg_strength = max(0.05, min(0.3, guide_strength * 0.35))

            # Empty video + audio latents
            (video_latent,) = _call_comfy_node(
                "EmptyLTXVLatentVideo",
                width=width, height=height, length=frames_per_segment, batch_size=1,
            )
            (audio_latent,) = _call_comfy_node(
                "LTXVEmptyLatentAudio",
                audio_vae=audio_vae, frames_number=frames_per_segment,
                frame_rate=fps_int, batch_size=1,
            )

            # Base-pass: AddGuide → Conditioning → ConcatAV → CFGGuider → SamplerCustomAdvanced
            pos2, neg2, latent_g = self._add_guide(
                positive=pos_cond, negative=negative_conditioning,
                vae=vae_video, latent=video_latent,
                image=guide_image_base, frame_idx=0, strength=seg_strength,
            )
            (pos3, neg3) = _call_comfy_node(
                "LTXVConditioning",
                positive=pos2, negative=neg2, frame_rate=float(fps),
            )
            (av_latent,) = _call_comfy_node(
                "LTXVConcatAVLatent",
                video_latent=latent_g, audio_latent=audio_latent,
            )
            (guider_b,) = _call_comfy_node(
                "CFGGuider",
                model=model_base, positive=pos3, negative=neg3, cfg=cfg_base,
            )
            (noise_b,) = _call_comfy_node("RandomNoise", noise_seed=seg_seed)
            base_out = _call_comfy_node(
                "SamplerCustomAdvanced",
                noise=noise_b, guider=guider_b, sampler=sampler_base,
                sigmas=sigmas_base, latent_image=av_latent,
            )
            latent_base = base_out[0]

            latent_base_list.append({
                "latent_base": latent_base,
                "pos3": pos3,
                "neg3": neg3,
            })

            # For AR mode, decode low-res latent to feed the next segment's guide
            if chain_mode == "autoregressive_frame":
                if seg_idx < len(positive_conds) - 1:
                    (vlat_b, _alat_b) = _call_comfy_node("LTXVSeparateAVLatent", av_latent=latent_base)
                    (_pos4, _neg4, latent_final_b) = _call_comfy_node(
                        "LTXVCropGuides",
                        positive=pos3, negative=neg3, latent=vlat_b,
                    )
                    (images_base,) = _call_comfy_node("VAEDecode", samples=latent_final_b, vae=vae_video)
                    
                    K = max(1, int(autoregressive_guide_frames))
                    K = min(K, max(1, int(frames_per_segment) - 1), max(1, int(images_base.shape[0])))
                    guide_image_base = images_base[-K:].clone()
                    print(f"[Sulphur Chain]   AR Base carryover: prepared last {K} low-res frame(s) for seg {seg_idx+2} Base-pass")
            else:
                guide_image_base = first_frame_image

        # ===================================================================
        # PHASE 2: Upscale-pass Loop (Execute all upscaling and final decode)
        # ===================================================================
        all_image_segments = []
        all_audio_waveforms = []
        audio_sample_rate = None
        ar_next_drop_count = 0
        color_ref_images = None
        
        guide_image_up = first_frame_image

        for seg_idx, base_data in enumerate(latent_base_list):
            print(f"\n[Sulphur Chain] ----- Segment {seg_idx+1}/{len(latent_base_list)} (Upscale & Decode) -----")
            seg_seed = (seed + seg_idx * 1000003) & 0xFFFFFFFFFFFFFFFF
            
            latent_base = base_data["latent_base"]
            pos3 = base_data["pos3"]
            neg3 = base_data["neg3"]
            
            # Compute actual guide strength for this segment
            if chain_mode == "autoregressive_frame":
                seg_strength = autoregressive_guide_strength
            else:
                if seg_idx == 0:
                    seg_strength = guide_strength
                else:
                    seg_strength = max(0.05, min(0.3, guide_strength * 0.35))

            # Upscale-pass: SeparateAV → CropGuides → Upsample → AddGuide → ConcatAV → Sample
            (vlat_b, alat_b) = _call_comfy_node("LTXVSeparateAVLatent", av_latent=latent_base)
            (pos4, neg4, latent_cropped) = _call_comfy_node(
                "LTXVCropGuides",
                positive=pos3, negative=neg3, latent=vlat_b,
            )
            (latent_up,) = _call_comfy_node(
                "LTXVLatentUpsampler",
                samples=latent_cropped, upscale_model=latent_upscale_model, vae=vae_video,
            )
            if chain_mode == "autoregressive_frame" and seg_idx > 0:
                # For AR mode seg 2+, do NOT add guide again in upscale pass.
                # The base latent is already seamlessly aligned in phase 1;
                # adding the guide again causes spatial/pose tension and tearing.
                pos5, neg5, latent_up_g = pos4, neg4, latent_up
                print(f"[Sulphur Chain]   AR Upscale pass: skipped secondary guide to prevent motion tearing")
            else:
                pos5, neg5, latent_up_g = self._add_guide(
                    positive=pos4, negative=neg4,
                    vae=vae_video, latent=latent_up,
                    image=guide_image_up, frame_idx=0, strength=seg_strength,
                )
            (av_latent_up,) = _call_comfy_node(
                "LTXVConcatAVLatent",
                video_latent=latent_up_g, audio_latent=alat_b,
            )
            (guider_u,) = _call_comfy_node(
                "CFGGuider",
                model=model_upscale, positive=pos5, negative=neg5, cfg=cfg_upscale,
            )
            (noise_u,) = _call_comfy_node("RandomNoise", noise_seed=(seg_seed + 7) & 0xFFFFFFFFFFFFFFFF)
            up_out = _call_comfy_node(
                "SamplerCustomAdvanced",
                noise=noise_u, guider=guider_u, sampler=sampler_upscale,
                sigmas=sigmas_upscale, latent_image=av_latent_up,
            )
            latent_up_final = up_out[0]

            # Decode: SeparateAV → CropGuides → VAEDecode (video) + LTXVAudioVAEDecode (audio)
            (vlat_u, alat_u) = _call_comfy_node("LTXVSeparateAVLatent", av_latent=latent_up_final)
            (_pos6, _neg6, latent_final) = _call_comfy_node(
                "LTXVCropGuides",
                positive=pos5, negative=neg5, latent=vlat_u,
            )
            (images,) = _call_comfy_node("VAEDecode", samples=latent_final, vae=vae_video)
            print(f"[Sulphur Chain]   segment {seg_idx+1} decoded: {tuple(images.shape)}")

            # Cross-segment colour match.
            if (cross_segment_color_match != "off"
                    and seg_idx > 0 and color_ref_images is not None):
                try:
                    matched = _color_match_mean_std(images, color_ref_images)
                    delta = float((matched - images).abs().mean())
                    images = matched
                    print(f"[Sulphur Chain]   seg {seg_idx+1} colour-matched "
                          f"({cross_segment_color_match}, mean Δ={delta:.4f})")
                except Exception as e:
                    print(f"[Sulphur Chain]   colour match failed for seg {seg_idx+1}: {e}")
            
            if cross_segment_color_match == "match_first" and seg_idx == 0:
                color_ref_images = images.clone()
            elif cross_segment_color_match == "match_previous":
                color_ref_images = images.clone()

            # Decode segment's audio.
            try:
                (seg_audio,) = _call_comfy_node(
                    "LTXVAudioVAEDecode", samples=alat_u, audio_vae=audio_vae,
                )
                if isinstance(seg_audio, dict) and "waveform" in seg_audio:
                    wf = seg_audio["waveform"]
                    sr = seg_audio.get("sample_rate", 48000)
                    if audio_sample_rate is None:
                        audio_sample_rate = sr
                    all_audio_waveforms.append(wf)
                    print(f"[Sulphur Chain]   segment {seg_idx+1} audio: {tuple(wf.shape)} @{sr}Hz")
            except Exception as e:
                print(f"[Sulphur Chain]   audio decode failed for seg {seg_idx+1}: {e}")

            # Append video frames.
            if chain_mode == "autoregressive_frame":
                drop_n = min(ar_next_drop_count, max(0, int(images.shape[0]) - 1))
                if drop_n > 0:
                    all_image_segments.append(images[drop_n:])
                else:
                    all_image_segments.append(images)
                
                K = max(1, int(autoregressive_guide_frames))
                K = min(K, max(1, int(frames_per_segment) - 1),
                           max(1, int(images.shape[0])))
                guide_image_up = images[-K:].clone()
                ar_next_drop_count = K
                print(f"[Sulphur Chain]   AR Upscale carryover: prepared last {K} high-res frame(s) for seg {seg_idx+2} Upscale-pass")
            else:  # subject_reference
                if seg_idx == 0:
                    all_image_segments.append(images)
                else:
                    skip_n = max(0, int(subject_reference_intro_skip))
                    skip_n = min(skip_n, max(0, int(images.shape[0]) - 1))
                    if skip_n > 0:
                        all_image_segments.append(images[skip_n:])
                        print(f"[Sulphur Chain]   SR intro-skip: dropped first "
                              f"{skip_n} frame(s) of segment {seg_idx+1} "
                              f"(reference-pose reconstruction zone)")
                    else:
                        all_image_segments.append(images)
                guide_image_up = first_frame_image

            # Free intermediates
            del latent_base, latent_up, latent_up_final, latent_final
            try:
                import gc
                gc.collect()
                if torch.cuda.is_available():
                    _om.guarded_cuda_empty_cache()
            except Exception:
                pass

        final_video = _om.guarded_cat(all_image_segments, dim=0)

        # Concatenate audio along the time axis. Waveform shape is typically
        # [B, C, T]; concat on the last dim. If decoding failed for every
        # segment, emit a 1-sample silence so VHS_VideoCombine doesn't choke.
        if all_audio_waveforms:
            try:
                full_wave = _om.guarded_cat(all_audio_waveforms, dim=-1)
            except Exception as e:
                print(f"[Sulphur Chain] audio concat failed ({e}); falling back to first segment only")
                full_wave = all_audio_waveforms[0]
            final_audio = {"waveform": full_wave, "sample_rate": audio_sample_rate or 48000}
            print(f"[Sulphur Chain] Final audio: {tuple(full_wave.shape)} @{final_audio['sample_rate']}Hz")
        else:
            final_audio = {"waveform": _om.guarded_zeros(1, 1, 1), "sample_rate": 48000}
            print(f"[Sulphur Chain] No audio decoded; emitting silence placeholder")

        print(f"\n[Sulphur Chain] DONE. Final video tensor: {tuple(final_video.shape)} "
              f"({final_video.shape[0]} frames)")
        return (final_video, final_audio)
