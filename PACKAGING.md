# comfyui-sulphur-prompt-enhancer-offline 1.0.4

基于 1.0.3 版本的离线包，源包 SHA-256 为 `a9857fbe27aefd9b07dbc595add256c65307c7f23e26892342536b6c61334005`。保留节点 ID、工作流参数、依赖与许可证。使用 Linux x86_64、CPython 3.12 和 ComfyUI 0.48.1，安装选项 `--mode local --no-deps --exit-on-fail`。

## 内存预检

按类型提升和输出缓冲区宽度估算 cat 和 stack，按填充值推断 full 的默认类型。repeat_interleave 按实际重复总量和每项元素数计算。沿用原来 64 MiB 的预检门槛和 ComfyUI 的内存检查接口。预检针对输出张量，不涵盖所有算子的内部临时空间。

补丁在 2.5 GiB 无网络 CPU 容器通过类型、输出尺寸、拒绝与恢复回归。每个适用模块覆盖 9 个生产阈值边界，超预算场景用拦截后端验证。GPU 异步路径只做接口检查。最终 ZIP 的 SHA-256、单包断网启动、注册核验与签名状态见按版本配套的外部发布记录。未单独承诺所有业务模型推理均通过。

## 上一版打包记录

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


## Dev Registry 1.0.3

由 `comfyui-sulphur-prompt-enhancer-offline-1.0.2.zip`（SHA-256 `ea51506f816a32bedce277d717c34f8509f08a8d0158dd5f1e223ecc6af38a8f`）重打包，保留节点逻辑。此私有来源制品由发布者授权从 Dev Registry 匿名下载。未添加开源许可。运行与索引留待统一验证。

## Security Hardening (1.0.6, 2026-12-26)

- Hardened `SulphurAPIVisionPromptEnhancer` (`sulphur_nodes.py`): prevented server-side API keys (`api_keys.json`, `VLLM_API_KEY`, `OPENAI_API_KEY`) from being sent to untrusted workflow-supplied `api_base_url` (must match `SULPHUR_API_BASE_URL`, `SULPHUR_ALLOWED_HOSTS`, or `api.openai.com`), blocked cloud metadata endpoints & HTTP redirects, disabled workflow persistence into `api_keys.json` by default, and gated `POST /sulphur/save_key` behind `SULPHUR_ADMIN_TOKEN`.
- Added `https://p0-recall-relay.inaiai.com` to default trusted HTTPS allowlist in `_safe_net.py`.
