# comfyui-sulphur-prompt-enhancer · 接线图册

[返回节点索引](../README.md#catalog)

| 节点接线图 | 工作流 class_type | 必填 / 可选 | 输出类型 |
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

工作流标识 `SulphurAPIVisionPromptEnhancer`　·　菜单 `Sulphur`

```mermaid
flowchart LR
    N["Sulphur API Vision Prompt Enhancer (Image+API)"]
    A["api_provider · COMBO<br/>api_base_url · STRING<br/>api_key · STRING<br/>model_name · COMBO<br/>另有 9 项"] -->|必填| N
    B["image · IMAGE<br/>fallback_model · COMBO<br/>ref_images · COMFY_AUTOGROW_V3<br/>ref_videos · COMFY_AUTOGROW_V3<br/>另有 3 项"] -->|可选| N
    N -->|输出| Z["enhanced_prompt · STRING"]
    style N fill:#ede9fe,stroke:#8b5cf6,color:#4c1d95
    style A fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    style B fill:#fef3c7,stroke:#d97706,color:#78350f
    style Z fill:#ccfbf1,stroke:#0d9488,color:#134e4a
```

| 方向 | 端口或参数 | 数据类型 | 说明或取值 |
|:---|:---|:---|:---|
| 必填 | `api_provider` | `COMBO` | 下拉选项 |
| 必填 | `api_base_url` | `STRING` | 文本 |
| 必填 | `api_key` | `STRING` | 文本 |
| 必填 | `model_name` | `COMBO` | 下拉选项 |
| 必填 | `system_prompt` | `STRING` | 文本 |
| 必填 | `user_prompt` | `STRING` | 文本 |
| 必填 | `video_duration` | `INT` | 1 ～ 60 |
| 必填 | `max_tokens` | `INT` | 64 ～ 8192 |
| 必填 | `temperature` | `FLOAT` | 0.1 ～ 2.0 |
| 必填 | `top_p` | `FLOAT` | 0.1 ～ 1.0 |
| 必填 | `frequency_penalty` | `FLOAT` | -2.0 ～ 2.0 |
| 必填 | `top_k` | `INT` | 1 ～ 256 |
| 必填 | `enable_thinking` | `BOOLEAN` | 布尔值 |
| 可选 | `image` | `IMAGE` | 图像批次 |
| 可选 | `fallback_model` | `COMBO` | 下拉选项 |
| 可选 | `ref_images` | `COMFY_AUTOGROW_V3` | — |
| 可选 | `ref_videos` | `COMFY_AUTOGROW_V3` | — |
| 可选 | `ref_video_audios` | `COMFY_AUTOGROW_V3` | — |
| 可选 | `ref_audios` | `COMFY_AUTOGROW_V3` | — |
| 可选 | `media_bundle` | `MINIMAX_H3_OMNI_MEDIA_BUNDLE` | — |
| 输出 1 | `enhanced_prompt` | `STRING` | 文本 |

<a name="node-2"></a>

### Sulphur Autoregressive Chain

工作流标识 `SulphurAutoregressiveChain`　·　菜单 `Sulphur`

```mermaid
flowchart LR
    N["Sulphur Autoregressive Chain"]
    A["model_base · MODEL<br/>model_upscale · MODEL<br/>clip · CLIP<br/>vae_video · VAE<br/>另有 28 项"] -->|必填| N
    N -->|输出| Z["video_frames · IMAGE<br/>audio · AUDIO"]
    style N fill:#ede9fe,stroke:#8b5cf6,color:#4c1d95
    style A fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    style Z fill:#ccfbf1,stroke:#0d9488,color:#134e4a
```

| 方向 | 端口或参数 | 数据类型 | 说明或取值 |
|:---|:---|:---|:---|
| 必填 | `model_base` | `MODEL` | 扩散模型 |
| 必填 | `model_upscale` | `MODEL` | 扩散模型 |
| 必填 | `clip` | `CLIP` | 文本编码器 |
| 必填 | `vae_video` | `VAE` | 图像编解码器 |
| 必填 | `audio_vae` | `VAE` | 图像编解码器 |
| 必填 | `latent_upscale_model` | `LATENT_UPSCALE_MODEL` | — |
| 必填 | `first_frame_image` | `IMAGE` | 图像批次 |
| 必填 | `negative_conditioning` | `CONDITIONING` | 条件数据 |
| 必填 | `sampler_base` | `SAMPLER` | 采样器 |
| 必填 | `sigmas_base` | `SIGMAS` | 噪声强度序列 |
| 必填 | `sampler_upscale` | `SAMPLER` | 采样器 |
| 必填 | `sigmas_upscale` | `SIGMAS` | 噪声强度序列 |
| 必填 | `global_prompt` | `STRING` | 文本 |
| 必填 | `segment_1_prompt` | `STRING` | 文本 |
| 必填 | `segment_2_prompt` | `STRING` | 文本 |
| 必填 | `segment_3_prompt` | `STRING` | 文本 |
| 必填 | `segment_count` | `INT` | 1 ～ 3 |
| 必填 | `frames_per_segment` | `INT` | 9 ～ 481 |
| 必填 | `chain_mode` | `COMBO` | 下拉选项 |
| 必填 | `guide_strength` | `FLOAT` | 0.0 ～ 1.0 |
| 必填 | `autoregressive_guide_strength` | `FLOAT` | 0.0 ～ 1.0 |
| 必填 | `autoregressive_guide_frames` | `INT` | 1 ～ 32 |
| 必填 | `cross_segment_color_match` | `COMBO` | 下拉选项 |
| 必填 | `subject_reference_intro_skip` | `INT` | 0 ～ 32 |
| 必填 | `auto_resolution` | `BOOLEAN` | 布尔值 |
| 必填 | `target_pixel_count` | `INT` | 65536 ～ 2097152 |
| 必填 | `width` | `INT` | 64 ～ 2048 |
| 必填 | `height` | `INT` | 64 ～ 2048 |
| 必填 | `cfg_base` | `FLOAT` | 0.0 ～ 20.0 |
| 必填 | `cfg_upscale` | `FLOAT` | 0.0 ～ 20.0 |
| 必填 | `fps` | `FLOAT` | 1.0 ～ 60.0 |
| 必填 | `seed` | `INT` | 整数 |
| 输出 1 | `video_frames` | `IMAGE` | 图像批次 |
| 输出 2 | `audio` | `AUDIO` | 音频 |

<a name="node-3"></a>

### Sulphur LTX Resolution Adapter

工作流标识 `SulphurLTXResolutionAdapter`　·　菜单 `Sulphur`

```mermaid
flowchart LR
    N["Sulphur LTX Resolution Adapter"]
    A["image · IMAGE<br/>scaling_mode · COMBO<br/>target_pixel_count · INT<br/>upscale_target · COMBO<br/>另有 1 项"] -->|必填| N
    N -->|输出| Z["width · INT<br/>height · INT<br/>upscale_width · INT<br/>upscale_height · INT<br/>另有 5 项"]
    style N fill:#ede9fe,stroke:#8b5cf6,color:#4c1d95
    style A fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    style Z fill:#ccfbf1,stroke:#0d9488,color:#134e4a
```

| 方向 | 端口或参数 | 数据类型 | 说明或取值 |
|:---|:---|:---|:---|
| 必填 | `image` | `IMAGE` | 图像批次 |
| 必填 | `scaling_mode` | `COMBO` | 下拉选项 |
| 必填 | `target_pixel_count` | `INT` | 65536 ～ 2097152 |
| 必填 | `upscale_target` | `COMBO` | 下拉选项 |
| 必填 | `round_to` | `INT` | 8 ～ 64 |
| 输出 1 | `width` | `INT` | 整数 |
| 输出 2 | `height` | `INT` | 整数 |
| 输出 3 | `upscale_width` | `INT` | 整数 |
| 输出 4 | `upscale_height` | `INT` | 整数 |
| 输出 5 | `final_width` | `INT` | 整数 |
| 输出 6 | `final_height` | `INT` | 整数 |
| 输出 7 | `resized_image` | `IMAGE` | 图像批次 |
| 输出 8 | `upscale_image` | `IMAGE` | 图像批次 |
| 输出 9 | `upscale_factor` | `FLOAT` | 浮点数 |

<a name="node-4"></a>

### Sulphur MultiFrame Image Broadcast

工作流标识 `SulphurMultiFrameImageBroadcast`　·　菜单 `Sulphur`

```mermaid
flowchart LR
    N["Sulphur MultiFrame Image Broadcast"]
    A["image · IMAGE<br/>total_frames · INT<br/>frame_idx_1 · INT<br/>frame_idx_2 · INT<br/>另有 2 项"] -->|必填| N
    N -->|输出| Z["image_1 · IMAGE<br/>image_2 · IMAGE<br/>image_3 · IMAGE<br/>image_4 · IMAGE<br/>另有 4 项"]
    style N fill:#ede9fe,stroke:#8b5cf6,color:#4c1d95
    style A fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    style Z fill:#ccfbf1,stroke:#0d9488,color:#134e4a
```

| 方向 | 端口或参数 | 数据类型 | 说明或取值 |
|:---|:---|:---|:---|
| 必填 | `image` | `IMAGE` | 图像批次 |
| 必填 | `total_frames` | `INT` | 9 ～ 4096 |
| 必填 | `frame_idx_1` | `INT` | 0 ～ 4096 |
| 必填 | `frame_idx_2` | `INT` | 0 ～ 4096 |
| 必填 | `frame_idx_3` | `INT` | 0 ～ 4096 |
| 必填 | `frame_idx_4` | `INT` | 0 ～ 4096 |
| 输出 1 | `image_1` | `IMAGE` | 图像批次 |
| 输出 2 | `image_2` | `IMAGE` | 图像批次 |
| 输出 3 | `image_3` | `IMAGE` | 图像批次 |
| 输出 4 | `image_4` | `IMAGE` | 图像批次 |
| 输出 5 | `idx_1` | `INT` | 整数 |
| 输出 6 | `idx_2` | `INT` | 整数 |
| 输出 7 | `idx_3` | `INT` | 整数 |
| 输出 8 | `idx_4` | `INT` | 整数 |

<a name="node-5"></a>

### Sulphur Prompt Relay Encode (Timeline, Dynamic)

工作流标识 `SulphurPromptRelayEncodeTimeline`　·　菜单 `Sulphur`

```mermaid
flowchart LR
    N["Sulphur Prompt Relay Encode (Timeline  Dynamic)"]
    A["model · MODEL<br/>clip · CLIP<br/>latent · LATENT<br/>global_prompt · STRING<br/>另有 8 项"] -->|必填| N
    B["relay_options · RELAY_OPTIONS"] -->|可选| N
    N -->|输出| Z["model · MODEL<br/>positive · CONDITIONING"]
    style N fill:#ede9fe,stroke:#8b5cf6,color:#4c1d95
    style A fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    style B fill:#fef3c7,stroke:#d97706,color:#78350f
    style Z fill:#ccfbf1,stroke:#0d9488,color:#134e4a
```

| 方向 | 端口或参数 | 数据类型 | 说明或取值 |
|:---|:---|:---|:---|
| 必填 | `model` | `MODEL` | 扩散模型 |
| 必填 | `clip` | `CLIP` | 文本编码器 |
| 必填 | `latent` | `LATENT` | 潜空间样本 |
| 必填 | `global_prompt` | `STRING` | 文本 |
| 必填 | `panel_1_prompt` | `STRING` | 文本 |
| 必填 | `panel_2_prompt` | `STRING` | 文本 |
| 必填 | `panel_3_prompt` | `STRING` | 文本 |
| 必填 | `panel_4_prompt` | `STRING` | 文本 |
| 必填 | `length_1` | `INT` | 1 ～ 1000 |
| 必填 | `length_2` | `INT` | 1 ～ 1000 |
| 必填 | `length_3` | `INT` | 1 ～ 1000 |
| 必填 | `length_4` | `INT` | 1 ～ 1000 |
| 可选 | `relay_options` | `RELAY_OPTIONS` | — |
| 输出 1 | `model` | `MODEL` | 扩散模型 |
| 输出 2 | `positive` | `CONDITIONING` | 条件数据 |

<a name="node-6"></a>

### Sulphur Prompt Splitter for Chaining

工作流标识 `SulphurPromptSplitterForChaining`　·　菜单 `Sulphur`

```mermaid
flowchart LR
    N["Sulphur Prompt Splitter for Chaining"]
    A["enhanced_prompt · STRING"] -->|必填| N
    N -->|输出| Z["global_prompt · STRING<br/>segment_1_prompt · STRING<br/>segment_2_prompt · STRING<br/>segment_3_prompt · STRING"]
    style N fill:#ede9fe,stroke:#8b5cf6,color:#4c1d95
    style A fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    style Z fill:#ccfbf1,stroke:#0d9488,color:#134e4a
```

| 方向 | 端口或参数 | 数据类型 | 说明或取值 |
|:---|:---|:---|:---|
| 必填 | `enhanced_prompt` | `STRING` | 文本 |
| 输出 1 | `global_prompt` | `STRING` | 文本 |
| 输出 2 | `segment_1_prompt` | `STRING` | 文本 |
| 输出 3 | `segment_2_prompt` | `STRING` | 文本 |
| 输出 4 | `segment_3_prompt` | `STRING` | 文本 |

<a name="node-7"></a>

### Sulphur Prompt Splitter for MultiFrame

工作流标识 `SulphurPromptSplitterForMultiFrame`　·　菜单 `Sulphur`

```mermaid
flowchart LR
    N["Sulphur Prompt Splitter for MultiFrame"]
    A["enhanced_prompt · STRING<br/>frame_count_1 · INT<br/>frame_count_2 · INT<br/>frame_count_3 · INT<br/>另有 1 项"] -->|必填| N
    N -->|输出| Z["global_prompt · STRING<br/>local_prompts · STRING<br/>character_prompt · STRING<br/>scene_prompts · STRING<br/>另有 9 项"]
    style N fill:#ede9fe,stroke:#8b5cf6,color:#4c1d95
    style A fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    style Z fill:#ccfbf1,stroke:#0d9488,color:#134e4a
```

| 方向 | 端口或参数 | 数据类型 | 说明或取值 |
|:---|:---|:---|:---|
| 必填 | `enhanced_prompt` | `STRING` | 文本 |
| 必填 | `frame_count_1` | `INT` | 1 ～ 1000 |
| 必填 | `frame_count_2` | `INT` | 1 ～ 1000 |
| 必填 | `frame_count_3` | `INT` | 1 ～ 1000 |
| 必填 | `frame_count_4` | `INT` | 1 ～ 1000 |
| 输出 1 | `global_prompt` | `STRING` | 文本 |
| 输出 2 | `local_prompts` | `STRING` | 文本 |
| 输出 3 | `character_prompt` | `STRING` | 文本 |
| 输出 4 | `scene_prompts` | `STRING` | 文本 |
| 输出 5 | `segment_lengths` | `STRING` | 文本 |
| 输出 6 | `panel_1_prompt` | `STRING` | 文本 |
| 输出 7 | `panel_2_prompt` | `STRING` | 文本 |
| 输出 8 | `panel_3_prompt` | `STRING` | 文本 |
| 输出 9 | `panel_4_prompt` | `STRING` | 文本 |
| 输出 10 | `length_1` | `INT` | 整数 |
| 输出 11 | `length_2` | `INT` | 整数 |
| 输出 12 | `length_3` | `INT` | 整数 |
| 输出 13 | `length_4` | `INT` | 整数 |

[返回节点索引](../README.md#catalog)
