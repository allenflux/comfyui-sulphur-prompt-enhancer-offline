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
