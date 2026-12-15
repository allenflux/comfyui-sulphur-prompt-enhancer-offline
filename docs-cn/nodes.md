# Sulphur Prompt Enhancer · 节点索引

[返回项目首页](../README.md) · [English](../docs-en/nodes.md)

按 ComfyUI 菜单分组。点击节点名查看接线图、参数和输出。导入 API 工作流时请使用 `class_type` 列中的标识。

接线图用实线表示必填输入和输出，虚线表示可选输入。每组最多画出四个端口，完整顺序见图下方的表格。

<a name="group-1"></a>

### Sulphur

| 节点接线图 | 工作流 class_type | 必填 / 可选 | 输出类型 |
|:---|:---|---:|:---|
| [Sulphur API Vision Prompt Enhancer (Image+API)](ports-01.md#node-1) | `SulphurAPIVisionPromptEnhancer` | 13 / 7 | `STRING` |
| [Sulphur Autoregressive Chain](ports-01.md#node-2) | `SulphurAutoregressiveChain` | 32 / 0 | `IMAGE` · `AUDIO` |
| [Sulphur LTX Resolution Adapter](ports-01.md#node-3) | `SulphurLTXResolutionAdapter` | 5 / 0 | `INT` · `IMAGE` · `FLOAT` |
| [Sulphur MultiFrame Image Broadcast](ports-01.md#node-4) | `SulphurMultiFrameImageBroadcast` | 6 / 0 | `IMAGE` · `INT` |
| [Sulphur Prompt Relay Encode (Timeline, Dynamic)](ports-01.md#node-5) | `SulphurPromptRelayEncodeTimeline` | 12 / 1 | `MODEL` · `CONDITIONING` |
| [Sulphur Prompt Splitter for Chaining](ports-01.md#node-6) | `SulphurPromptSplitterForChaining` | 1 / 0 | `STRING` |
| [Sulphur Prompt Splitter for MultiFrame](ports-01.md#node-7) | `SulphurPromptSplitterForMultiFrame` | 5 / 0 | `STRING` · `INT` |
