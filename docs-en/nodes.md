# Sulphur Prompt Enhancer · Node index

[Back to README](../README.en.md) · [简体中文](../docs-cn/nodes.md)

Nodes are grouped by ComfyUI menu. Select a node for its wiring diagram, parameters and outputs. Use the exact `class_type` in API workflows.

Solid lines indicate required inputs and outputs. Dashed lines indicate optional inputs. Diagrams show up to four ports per group. The tables list every port in order.

<a name="group-1"></a>

### Sulphur

| Node | Workflow ID (class_type) | Required / optional | Outputs |
|:---|:---|---:|:---|
| [Sulphur API Vision Prompt Enhancer (Image+API)](ports-01.md#node-1) | `SulphurAPIVisionPromptEnhancer` | 13 / 7 | `STRING` |
| [Sulphur Autoregressive Chain](ports-01.md#node-2) | `SulphurAutoregressiveChain` | 32 / 0 | `IMAGE` · `AUDIO` |
| [Sulphur LTX Resolution Adapter](ports-01.md#node-3) | `SulphurLTXResolutionAdapter` | 5 / 0 | `INT` · `IMAGE` · `FLOAT` |
| [Sulphur MultiFrame Image Broadcast](ports-01.md#node-4) | `SulphurMultiFrameImageBroadcast` | 6 / 0 | `IMAGE` · `INT` |
| [Sulphur Prompt Relay Encode (Timeline, Dynamic)](ports-01.md#node-5) | `SulphurPromptRelayEncodeTimeline` | 12 / 1 | `MODEL` · `CONDITIONING` |
| [Sulphur Prompt Splitter for Chaining](ports-01.md#node-6) | `SulphurPromptSplitterForChaining` | 1 / 0 | `STRING` |
| [Sulphur Prompt Splitter for MultiFrame](ports-01.md#node-7) | `SulphurPromptSplitterForMultiFrame` | 5 / 0 | `STRING` · `INT` |
