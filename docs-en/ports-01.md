# Sulphur Prompt Enhancer · Node reference

[Node index](nodes.md)

| Node | Workflow ID (class_type) | Required / optional | Outputs |
|:---|:---|---:|:---|
| [Sulphur API Vision Prompt Enhancer (Image+API)](#node-1) | `SulphurAPIVisionPromptEnhancer` | 13 / 7 | `STRING` |
| [Sulphur Autoregressive Chain](#node-2) | `SulphurAutoregressiveChain` | 32 / 0 | `IMAGE` · `AUDIO` |
| [Sulphur LTX Resolution Adapter](#node-3) | `SulphurLTXResolutionAdapter` | 5 / 0 | `INT` · `IMAGE` · `FLOAT` |
| [Sulphur MultiFrame Image Broadcast](#node-4) | `SulphurMultiFrameImageBroadcast` | 6 / 0 | `IMAGE` · `INT` |
| [Sulphur Prompt Relay Encode (Timeline, Dynamic)](#node-5) | `SulphurPromptRelayEncodeTimeline` | 12 / 1 | `MODEL` · `CONDITIONING` |
| [Sulphur Prompt Splitter for Chaining](#node-6) | `SulphurPromptSplitterForChaining` | 1 / 0 | `STRING` |
| [Sulphur Prompt Splitter for MultiFrame](#node-7) | `SulphurPromptSplitterForMultiFrame` | 5 / 0 | `STRING` · `INT` |

<a name="node-1"></a>

### Sulphur API Vision Prompt Enhancer (Image+API)

Workflow ID `SulphurAPIVisionPromptEnhancer` · Menu `Sulphur`

![Sulphur API Vision Prompt Enhancer (Image+API) · wiring diagram](../docs-cn/art/node-001.svg)

| Direction | Port or parameter | Type | Values or description |
|:---|:---|:---|:---|
| Required | `api_provider` | `COMBO` | Dropdown |
| Required | `api_base_url` | `STRING` | Text |
| Required | `api_key` | `STRING` | Text |
| Required | `model_name` | `COMBO` | Dropdown |
| Required | `system_prompt` | `STRING` | Text |
| Required | `user_prompt` | `STRING` | Text |
| Required | `video_duration` | `INT` | 1 to 60 |
| Required | `max_tokens` | `INT` | 64 to 8192 |
| Required | `temperature` | `FLOAT` | 0.1 to 2.0 |
| Required | `top_p` | `FLOAT` | 0.1 to 1.0 |
| Required | `frequency_penalty` | `FLOAT` | -2.0 to 2.0 |
| Required | `top_k` | `INT` | 1 to 256 |
| Required | `enable_thinking` | `BOOLEAN` | Boolean |
| Optional | `image` | `IMAGE` | Image batch |
| Optional | `fallback_model` | `COMBO` | Dropdown |
| Optional | `ref_images` | `COMFY_AUTOGROW_V3` | — |
| Optional | `ref_videos` | `COMFY_AUTOGROW_V3` | — |
| Optional | `ref_video_audios` | `COMFY_AUTOGROW_V3` | — |
| Optional | `ref_audios` | `COMFY_AUTOGROW_V3` | — |
| Optional | `media_bundle` | `MINIMAX_H3_OMNI_MEDIA_BUNDLE` | — |
| Output 1 | `enhanced_prompt` | `STRING` | Text |

<a name="node-2"></a>

### Sulphur Autoregressive Chain

Workflow ID `SulphurAutoregressiveChain` · Menu `Sulphur`

![Sulphur Autoregressive Chain · wiring diagram](../docs-cn/art/node-002.svg)

| Direction | Port or parameter | Type | Values or description |
|:---|:---|:---|:---|
| Required | `model_base` | `MODEL` | Diffusion model |
| Required | `model_upscale` | `MODEL` | Diffusion model |
| Required | `clip` | `CLIP` | Text encoder |
| Required | `vae_video` | `VAE` | VAE |
| Required | `audio_vae` | `VAE` | VAE |
| Required | `latent_upscale_model` | `LATENT_UPSCALE_MODEL` | — |
| Required | `first_frame_image` | `IMAGE` | Image batch |
| Required | `negative_conditioning` | `CONDITIONING` | Conditioning |
| Required | `sampler_base` | `SAMPLER` | Sampler |
| Required | `sigmas_base` | `SIGMAS` | Sigma schedule |
| Required | `sampler_upscale` | `SAMPLER` | Sampler |
| Required | `sigmas_upscale` | `SIGMAS` | Sigma schedule |
| Required | `global_prompt` | `STRING` | Text |
| Required | `segment_1_prompt` | `STRING` | Text |
| Required | `segment_2_prompt` | `STRING` | Text |
| Required | `segment_3_prompt` | `STRING` | Text |
| Required | `segment_count` | `INT` | 1 to 3 |
| Required | `frames_per_segment` | `INT` | 9 to 481 |
| Required | `chain_mode` | `COMBO` | Dropdown |
| Required | `guide_strength` | `FLOAT` | 0.0 to 1.0 |
| Required | `autoregressive_guide_strength` | `FLOAT` | 0.0 to 1.0 |
| Required | `autoregressive_guide_frames` | `INT` | 1 to 32 |
| Required | `cross_segment_color_match` | `COMBO` | Dropdown |
| Required | `subject_reference_intro_skip` | `INT` | 0 to 32 |
| Required | `auto_resolution` | `BOOLEAN` | Boolean |
| Required | `target_pixel_count` | `INT` | 65536 to 2097152 |
| Required | `width` | `INT` | 64 to 2048 |
| Required | `height` | `INT` | 64 to 2048 |
| Required | `cfg_base` | `FLOAT` | 0.0 to 20.0 |
| Required | `cfg_upscale` | `FLOAT` | 0.0 to 20.0 |
| Required | `fps` | `FLOAT` | 1.0 to 60.0 |
| Required | `seed` | `INT` | Integer |
| Output 1 | `video_frames` | `IMAGE` | Image batch |
| Output 2 | `audio` | `AUDIO` | Audio |

<a name="node-3"></a>

### Sulphur LTX Resolution Adapter

Workflow ID `SulphurLTXResolutionAdapter` · Menu `Sulphur`

![Sulphur LTX Resolution Adapter · wiring diagram](../docs-cn/art/node-003.svg)

| Direction | Port or parameter | Type | Values or description |
|:---|:---|:---|:---|
| Required | `image` | `IMAGE` | Image batch |
| Required | `scaling_mode` | `COMBO` | Dropdown |
| Required | `target_pixel_count` | `INT` | 65536 to 2097152 |
| Required | `upscale_target` | `COMBO` | Dropdown |
| Required | `round_to` | `INT` | 8 to 64 |
| Output 1 | `width` | `INT` | Integer |
| Output 2 | `height` | `INT` | Integer |
| Output 3 | `upscale_width` | `INT` | Integer |
| Output 4 | `upscale_height` | `INT` | Integer |
| Output 5 | `final_width` | `INT` | Integer |
| Output 6 | `final_height` | `INT` | Integer |
| Output 7 | `resized_image` | `IMAGE` | Image batch |
| Output 8 | `upscale_image` | `IMAGE` | Image batch |
| Output 9 | `upscale_factor` | `FLOAT` | Float |

<a name="node-4"></a>

### Sulphur MultiFrame Image Broadcast

Workflow ID `SulphurMultiFrameImageBroadcast` · Menu `Sulphur`

![Sulphur MultiFrame Image Broadcast · wiring diagram](../docs-cn/art/node-004.svg)

| Direction | Port or parameter | Type | Values or description |
|:---|:---|:---|:---|
| Required | `image` | `IMAGE` | Image batch |
| Required | `total_frames` | `INT` | 9 to 4096 |
| Required | `frame_idx_1` | `INT` | 0 to 4096 |
| Required | `frame_idx_2` | `INT` | 0 to 4096 |
| Required | `frame_idx_3` | `INT` | 0 to 4096 |
| Required | `frame_idx_4` | `INT` | 0 to 4096 |
| Output 1 | `image_1` | `IMAGE` | Image batch |
| Output 2 | `image_2` | `IMAGE` | Image batch |
| Output 3 | `image_3` | `IMAGE` | Image batch |
| Output 4 | `image_4` | `IMAGE` | Image batch |
| Output 5 | `idx_1` | `INT` | Integer |
| Output 6 | `idx_2` | `INT` | Integer |
| Output 7 | `idx_3` | `INT` | Integer |
| Output 8 | `idx_4` | `INT` | Integer |

<a name="node-5"></a>

### Sulphur Prompt Relay Encode (Timeline, Dynamic)

Workflow ID `SulphurPromptRelayEncodeTimeline` · Menu `Sulphur`

![Sulphur Prompt Relay Encode (Timeline, Dynamic) · wiring diagram](../docs-cn/art/node-005.svg)

| Direction | Port or parameter | Type | Values or description |
|:---|:---|:---|:---|
| Required | `model` | `MODEL` | Diffusion model |
| Required | `clip` | `CLIP` | Text encoder |
| Required | `latent` | `LATENT` | Latent samples |
| Required | `global_prompt` | `STRING` | Text |
| Required | `panel_1_prompt` | `STRING` | Text |
| Required | `panel_2_prompt` | `STRING` | Text |
| Required | `panel_3_prompt` | `STRING` | Text |
| Required | `panel_4_prompt` | `STRING` | Text |
| Required | `length_1` | `INT` | 1 to 1000 |
| Required | `length_2` | `INT` | 1 to 1000 |
| Required | `length_3` | `INT` | 1 to 1000 |
| Required | `length_4` | `INT` | 1 to 1000 |
| Optional | `relay_options` | `RELAY_OPTIONS` | — |
| Output 1 | `model` | `MODEL` | Diffusion model |
| Output 2 | `positive` | `CONDITIONING` | Conditioning |

<a name="node-6"></a>

### Sulphur Prompt Splitter for Chaining

Workflow ID `SulphurPromptSplitterForChaining` · Menu `Sulphur`

![Sulphur Prompt Splitter for Chaining · wiring diagram](../docs-cn/art/node-006.svg)

| Direction | Port or parameter | Type | Values or description |
|:---|:---|:---|:---|
| Required | `enhanced_prompt` | `STRING` | Text |
| Output 1 | `global_prompt` | `STRING` | Text |
| Output 2 | `segment_1_prompt` | `STRING` | Text |
| Output 3 | `segment_2_prompt` | `STRING` | Text |
| Output 4 | `segment_3_prompt` | `STRING` | Text |

<a name="node-7"></a>

### Sulphur Prompt Splitter for MultiFrame

Workflow ID `SulphurPromptSplitterForMultiFrame` · Menu `Sulphur`

![Sulphur Prompt Splitter for MultiFrame · wiring diagram](../docs-cn/art/node-007.svg)

| Direction | Port or parameter | Type | Values or description |
|:---|:---|:---|:---|
| Required | `enhanced_prompt` | `STRING` | Text |
| Required | `frame_count_1` | `INT` | 1 to 1000 |
| Required | `frame_count_2` | `INT` | 1 to 1000 |
| Required | `frame_count_3` | `INT` | 1 to 1000 |
| Required | `frame_count_4` | `INT` | 1 to 1000 |
| Output 1 | `global_prompt` | `STRING` | Text |
| Output 2 | `local_prompts` | `STRING` | Text |
| Output 3 | `character_prompt` | `STRING` | Text |
| Output 4 | `scene_prompts` | `STRING` | Text |
| Output 5 | `segment_lengths` | `STRING` | Text |
| Output 6 | `panel_1_prompt` | `STRING` | Text |
| Output 7 | `panel_2_prompt` | `STRING` | Text |
| Output 8 | `panel_3_prompt` | `STRING` | Text |
| Output 9 | `panel_4_prompt` | `STRING` | Text |
| Output 10 | `length_1` | `INT` | Integer |
| Output 11 | `length_2` | `INT` | Integer |
| Output 12 | `length_3` | `INT` | Integer |
| Output 13 | `length_4` | `INT` | Integer |

[Node index](nodes.md)
