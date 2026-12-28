# Sulphur Prompt Enhancer

简体中文 · [English](README.en.md)

## 简介

为多镜头视频整理提示词，按画面或片段拆分文本，再按时间轴编码或串联生成。

**主要功能**

- 一段全局描述可搭配四段局部提示词
- 用 `length_1` 到 `length_4` 分别设置片段长度
- 可调用视觉接口，根据图片或视频生成描述

<a name="catalog"></a>

[查看全部 7 个节点及接线图](docs-cn/nodes.md)

## 内网推理服务的升级说明

仅在节点填写 `api_base_url` 无法授权访问内网服务。管理员需要在启动 ComfyUI 的服务环境中选择以下一种配置，并重启 ComfyUI。示例使用虚构地址，请替换为经批准的服务。

**服务端提供默认地址**。将节点的 `api_base_url` 留空，使用管理员提供的完整地址。

```sh
export SULPHUR_API_BASE_URL="https://inference.example.local:8443/v1"
```

**节点指定地址**。管理员按主机和端口授权，多个条目用逗号分隔。节点填写对应的完整地址，例如 `https://inference.example.local:8443/v1`。

```sh
export SULPHUR_ALLOWED_HOSTS="inference.example.local:8443"
```

只允许受信任的服务。使用 HTTPS，在服务端单独管理凭据。模型列表和推理请求都会校验地址。

## 示例

<details>
<summary>按帧数安排镜头提示词</summary>

把贯穿全片的背景和人物写进全局描述，再为各镜头指定动作与持续帧数。按时间轴编码后，采样器就能在指定位置切换提示词。

相关节点　[Sulphur Prompt Relay Encode (Timeline, Dynamic)](docs-cn/ports-01.md#node-5)

![按帧数安排镜头提示词](docs-cn/art/workflow.svg)

![Sulphur Prompt Relay Encode (Timeline, Dynamic) 接线图](docs-cn/art/node-005.svg)

</details>

<details>
<summary>按目标像素数缩放图像</summary>

采用 `Calculate Exact` 模式，将方图的目标像素数设为 `65536`，尺寸按 `32` 的倍数对齐。

示例节点　[Sulphur LTX Resolution Adapter](docs-cn/ports-01.md#node-3)

![按目标像素数缩放图像](docs-cn/art/node-003.svg)

</details>

## ComfyUI 工作流

[按目标像素数缩放图像 · API JSON](https://github.com/allenflux/comfyui-workflow-checks/blob/main/workflows/095-ltx-resolution.json)

预览图尺寸应为 `256 × 256` 像素。

<a name="install"></a>

## 安装

先安装 [ComfyUI](https://github.com/Comfy-Org/ComfyUI) 和 `comfy-cli`，将 CLI 指向提供此版本的 Registry。

```bash
comfy node install comfyui-sulphur-prompt-enhancer-offline@1.0.4 --mode local --no-deps --exit-on-fail
```

`--no-deps` 会跳过依赖安装，运行时使用镜像和包中已有的依赖。重启 ComfyUI 后，双击画布搜索 `Sulphur Prompt Relay Encode (Timeline, Dynamic)`。

参考环境为 Linux x86_64、Python 3.12 和 ComfyUI 0.48.1。

---

[打包说明](PACKAGING.md)

<a name="original"></a>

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
| `SULPHUR_API_BASE_URL` 或节点参数 `api_base_url` | OpenAI 兼容接口地址。内网访问须按上方升级说明另行授权 | 如 `https://<your-vllm-host>/v1` |
| `VLLM_API_KEY` / `OPENAI_API_KEY` / `GEMINI_API_KEY` / `api_keys.json` | 模型服务鉴权密钥（原内置 `api_keys.json` 已移除） | 通过环境变量或节点参数 `api_key` 提供 |


</details>
