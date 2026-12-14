<h1 align="center"><img width="100%" src="docs-cn/art/header.svg" alt="Sulphur Prompt Enhancer · 按镜头时长编排视频提示词"></h1>

<p align="center"><a href="#catalog"><img src="docs-cn/art/catalog.svg" alt="节点索引" width="144"></a>　<a href="#install"><img src="docs-cn/art/setup.svg" alt="安装指南" width="144"></a>　<a href="https://github.com/allenflux/comfyui-workflow-checks/blob/main/workflows/095-ltx-resolution.json"><img src="docs-cn/art/example.svg" alt="示例工作流" width="144"></a></p>

为多镜头视频整理提示词，按画面或片段拆分文本，再按时间轴编码或串联生成。需要根据画面扩写描述时，可接入视觉模型 API。

## 使用示例

![编写全局场景描述 → 填入各镜头提示词 → 指定每段持续帧数 → 编码时间轴供采样](docs-cn/art/workflow.svg)

<a name="install"></a>

## 安装与定位

接口参考版本 **1.0.4**　·　**7** 个节点　·　部署基线 **Linux x86_64 / Python 3.12 / ComfyUI 0.48.1**

配置好对应的 Registry 后，执行以下命令。`--no-deps` 会跳过依赖安装，运行时使用镜像和包内提供的依赖。

```bash
comfy node install comfyui-sulphur-prompt-enhancer-offline@1.0.4 --mode local --no-deps --exit-on-fail
```

重启 ComfyUI 后，在画布上双击并搜索 **Sulphur API Vision Prompt Enhancer (Image+API)**。导入 API 工作流时，用下表中的 `class_type` 核对节点标识。

<a name="catalog"></a>

## 节点索引

点击节点名查看接线图。实线表示必填输入或输出，虚线表示可选输入。`COMBO` 表示下拉选择。端口较多时，图中每组展示前四项，完整顺序见图下方的表格。

| 节点接线图 | 工作流 class_type | 必填 / 可选 | 输出类型 |
|:---|:---|---:|:---|
| [Sulphur API Vision Prompt Enhancer (Image+API)](docs-cn/ports-01.md#node-1) | `SulphurAPIVisionPromptEnhancer` | 13 / 7 | `STRING` |
| [Sulphur Autoregressive Chain](docs-cn/ports-01.md#node-2) | `SulphurAutoregressiveChain` | 32 / 0 | `IMAGE` · `AUDIO` |
| [Sulphur LTX Resolution Adapter](docs-cn/ports-01.md#node-3) | `SulphurLTXResolutionAdapter` | 5 / 0 | `INT` · `IMAGE` · `FLOAT` |
| [Sulphur MultiFrame Image Broadcast](docs-cn/ports-01.md#node-4) | `SulphurMultiFrameImageBroadcast` | 6 / 0 | `IMAGE` · `INT` |
| [Sulphur Prompt Relay Encode (Timeline, Dynamic)](docs-cn/ports-01.md#node-5) | `SulphurPromptRelayEncodeTimeline` | 12 / 1 | `MODEL` · `CONDITIONING` |
| [Sulphur Prompt Splitter for Chaining](docs-cn/ports-01.md#node-6) | `SulphurPromptSplitterForChaining` | 1 / 0 | `STRING` |
| [Sulphur Prompt Splitter for MultiFrame](docs-cn/ports-01.md#node-7) | `SulphurPromptSplitterForMultiFrame` | 5 / 0 | `STRING` · `INT` |

## 参考资料

[打包说明](PACKAGING.md)　 / 　[原版说明](#original)

<a name="original"></a>

## 原版说明

<details>
<summary>展开查看原有文档、来源与版本说明</summary>

# comfyui-sulphur-prompt-enhancer-offline

Offline-ready, memory-guarded ComfyUI custom node pack (`comfyui-sulphur-prompt-enhancer`) prepared for air-gapped deployments and memory-bounded containers.

## Offline & Stability Hardening

- **Preflight RAM/VRAM OOM protection (`_offline_memory.py`)**: Guards large (`>= 64 MiB`) tensor allocations, concatenations, upscales, and batch repeats (`5` call sites) via ComfyUI `comfy.memory_management.check_cpu_allocation` (with cgroup v2/v1 fallback) and GPU free VRAM checks.
- **Zero startup/runtime pip installs**: Removed `install.py` / `requirements.txt` (`dependencies = []` in `pyproject.toml`) and neutralized `0` runtime pip call(s).
- **Offline-first model loading**: Enforced `local_files_only=True` on `0` HuggingFace loader/download call(s) (overridable via `COMFYUI_OFFLINE_ALLOW_DOWNLOAD=1`).
- **CPU-only & headless safety**: Guarded `1` `torch.cuda.empty_cache()` call(s) and `0` top-level `PromptServer.instance` reference(s).
- **Public sanitization**: 移除api_keys.json与内网默认地址+缺配明确报错(SULPHUR_API_BASE_URL/API_KEY).
- **Built-in offline fallbacks**: none required.

## 必填配置项与缺省报错说明（Required Configuration）

本仓库公开化时已彻底清除内网地址与密钥默认值；运行时若以下必填项未配置，节点将直接抛出明确报错并指出缺失的环境变量/参数名：

| 配置项（环境变量 / 节点参数） | 说明 | 示例 / 备注 |
| --- | --- | --- |
| `SULPHUR_API_BASE_URL` 或节点参数 `api_base_url` | OpenAI 兼容接口地址（必填，原内网默认地址已脱敏） | 如 `https://<your-vllm-host>/v1` |
| `VLLM_API_KEY` / `OPENAI_API_KEY` / `GEMINI_API_KEY` / `api_keys.json` | 模型服务鉴权密钥（原内置 `api_keys.json` 已移除） | 通过环境变量或节点参数 `api_key` 提供 |


</details>
