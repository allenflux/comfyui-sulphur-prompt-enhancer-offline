# Packaging & Hardening Summary — `comfyui-sulphur-prompt-enhancer-offline`

| Field | Value |
| --- | --- |
| Package Name | `comfyui-sulphur-prompt-enhancer-offline` |
| Version | `1.0.2` |
| PublisherId | `thirdparty` |
| Python Files Modified | `1` / `10` |
| OOM Preflight Call Sites Guarded | `5` |
| HuggingFace Calls Hardened (`local_files_only=True`) | `0` |
| Runtime `pip` Calls Neutralized | `0` |
| `torch.cuda.empty_cache()` Guarded | `1` |
| Public Sanitization | 移除api_keys.json与内网默认地址+缺配明确报错(SULPHUR_API_BASE_URL/API_KEY) |
| Non-Runtime Bloat / Venv Files Stripped | `3` |
| Syntax Check (`compile` all `.py`) | **PASS** (`0` compiled) |
| Strict Public Safety Scan (text + binary) | **PASS** (0 internal domains/IPs/secrets) |

## 本轮复核（2026-12-12）

- 移除 API Key 日志。认证失败时提示节点参数、环境变量名和配置文件。
- ZIP 候选版本为 `1.0.2`。此候选包尚缺目标镜像生成的节点清单。完整工作流、GPU 和 OOM 验收等待实测。
