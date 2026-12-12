# Sulphur 提示词增强系统架构与调用图谱

本文档详细介绍了 ComfyUI Sulphur 提示词增强自定义节点套件的项目架构、运行时执行流水线，以及系统与用户提示词模板在各个工作流中的映射调用关系。

---

## 1. 项目架构概览

本仓库由三个核心层级组成，共同配合完成 Sulphur/LTX 视频生成流水线的构建、运行和校验：

```mermaid
graph TD
    subgraph Workflows ["仓库根目录工作流 (Workflows)"]
        W1["LTX2.3_Sulphur_Autoregressive_Chaining.json<br>(60秒分镜长视频工作流)"]
        W2["LTX2.3_Sulphur_MultiFrame_Storyboard.json<br>(20秒故事板多帧工作流)"]
        W3["LTX2.3_Sulphur_Simple_20s_i2v.json<br>(20秒单镜头直发工作流)"]
    end

    subgraph Build ["构建流水线 (code/)"]
        BC["build_chaining_workflow.py"] --> W1
        BM["build_multiframe_workflow.py"] --> W2
        BS["build_simple_i2v_workflow.py"] --> W3
        V["verify_generated_workflows.py"] -.->|审核与一致性校验| W1
        V -.->|审核与一致性校验| W2
        V -.->|审核与一致性校验| W3
    end

    subgraph Nodes ["自定义节点 (ComfyUI-Sulphur-Prompt-Enhancer/)"]
        N_API["SulphurAPIVisionPromptEnhancer<br>(外部 API 提示词增强节点)"]
        N_SPLIT_C["SulphurPromptSplitterForChaining"]
        N_SPLIT_M["SulphurPromptSplitterForMultiFrame"]
        N_CHAIN["SulphurAutoregressiveChain<br>(内部 LTX 自回归循环核心)"]
    end

    W1 -.->|在 ComfyUI 中运行| N_API
    W1 -.->|在 ComfyUI 中运行| N_SPLIT_C
    W1 -.->|在 ComfyUI 中运行| N_CHAIN
    
    W2 -.->|在 ComfyUI 中运行| N_API
    W2 -.->|在 ComfyUI 中运行| N_SPLIT_M
    
    W3 -.->|在 ComfyUI 中运行| N_API
```

---

## 2. Prompt Template & Calling Flow (提示词模板与调用流程)

当您在 ComfyUI 中点击 `Queue Prompt` 时，提示词增强的流动遵循以下预处理、API 调用、清洗过滤与下游分流解析流水线：

```mermaid
sequenceDiagram
    autonumber
    actor User as 用户 (ComfyUI 前端 UI)
    participant Node as SulphurAPIVisionPromptEnhancer 节点
    participant LLM as Gemma 4 Heretic (API 接口)
    participant Splitter as SulphurPromptSplitter 节点
    participant LTX as ComfyUI LTX 采样器组

    User->>Node: 点击 Queue Prompt (输入参考图 + 自定义 User Prompt)
    Note over Node: 1. 检查 is_default_system_prompt()<br>2. 通过 get_dynamic_system_prompt() 动态计算动作节拍 (Beats)
    Note over Node: 3. 如果是模板化 Prompt：先调用探针 Probe LANGUAGE+STYLE<br>以便将高层元数据直接注入用户 Prompt
    Note over Node: 4. 检查 enable_thinking，为 Gemma 4/Heretic 首尾预挂载 <|think|>
    Node->>LLM: 发送多模态请求 (模态顺序：图片在前，文本/指令在后)
    LLM->>LLM: 内部推理 (Thinking Mode) 思考链计算
    LLM-->>Node: 返回原始文本 (带 <|channel>thought 标记 + 扩展提示词)
    Note over Node: 5. 运行 clean_think_tags() 正则清洗并剔除 thought 推理文本
    Node-->>User: 输出干净、结构化的扩展提示词字符串
    
    rect rgb(240, 245, 255)
        Note over Node, Splitter: 分镜拆分步骤 (仅适用于 Chaining 与 Storyboard 工作流)
        Node->>Splitter: 传入清洗后的提示词字符串
        Note over Splitter: 基于正则匹配 Segment N: 或 Panel N: 进行自动分割
        Splitter-->>LTX: 分流输出 Segment 1 / 2 / 3 / 4 独立的子提示词
    end
    
    LTX->>LTX: 联合采样生成最终视频帧
```

---

## 3. Scenarios & Template Mapping Table (场景与模板映射表)

下表列出了三大工作流所匹配调用的系统提示词、默认用户提示词以及下游的切分与处理机制：

| 工作流 JSON 配置文件 | 视频生成模式 | 系统提示词模板 (System Prompt) | 默认用户场景 (User Prompt) | 节拍演进与分镜解析机制 |
| :--- | :--- | :--- | :--- | :--- |
| **[LTX2.3_Sulphur_Autoregressive_Chaining.json](../LTX2.3_Sulphur_Autoregressive_Chaining.json)** | **60秒分镜长片**<br>(分段生成，每段20s自回归循环拼接) | `DEFAULT_VISION_SYSTEM_PROMPT_CINEMATIC_SCENECUT`<br>*(通用 3 段式分镜模板。内置 Global 模块，约束角色与背景一致性，渐进式 NSFW/动作演进)* | `DEFAULT_USER_PROMPT_SCENECUT_3SCENE`<br>*(从抚摸、脱衣到高潮的 solo masturbation 演示场景)* | 传入 **`SulphurPromptSplitterForChaining`**，根据 **`Segment N:`** 正则拆分为 3 段。 |
| **[LTX2.3_Sulphur_MultiFrame_Storyboard.json](../LTX2.3_Sulphur_MultiFrame_Storyboard.json)** | **20秒故事板视频**<br>(单次渲染通篇，由4帧广播故事板引导) | `DEFAULT_VISION_SYSTEM_PROMPT_CINEMATIC_CONTINUOUS`<br>*(通用 4 面板一镜到底模板。包含镜头轨迹规划 Camera Plan 和 Global 模块)* | `DEFAULT_USER_PROMPT_CONTINUOUS_4PANEL`<br>*(从抚摸、暴露到高潮的 20 秒连续动作演进演示)* | 传入 **`SulphurPromptSplitterForMultiFrame`**，根据 **`Panel N:`** 正则拆分为 4 段，连接故事板帧序列。 |
| **[LTX2.3_Sulphur_Simple_20s_i2v.json](../LTX2.3_Sulphur_Simple_20s_i2v.json)** | **20秒单镜头视频**<br>(图+文本大纲直接生成，无多段合并) | `DEFAULT_VISION_SYSTEM_PROMPT_SIMPLE_I2V`<br>*(将短描述扩写为单段自然流畅、带时间戳的视频提示词)* | `DEFAULT_USER_PROMPT_SIMPLE_I2V`<br>*(单句引导，在参考图基础上演进 NSFW 动作)* | **无下游分割**。生成的单段文本直接接入 LTX 采样器的 CLIPTextEncode。 |

---

## 4. Gemma 4 核心采样与执行参数说明

我们在自定义节点与构建脚本中，对 API payload 进行了底层微调，以满足官方对 `gemma-4-31B-it-uncensored-heretic` 推理的最优建议：

* **`temperature` (默认 `1.0`)**：官方推荐。高的温度能极大激发 Heretic 模型的 NSFW 细节描写能力，避免陷入安全对齐引起的“保守/死板”生成死循环。
* **`top_p` (默认 `0.95`)** 与 **`top_k` (默认 `64`)**：限制概率分布采样宽度，既保留语言的多样性，又确保生成的分镜文本严格按照系统 Prompt 模板输出，不偏离格式。
* **`frequency_penalty` (默认 `0.1`)**：在工作流中默认调整为 `0.1`，可有效防止模型在多个 Segment/Panel 之间反复抄袭相同的描述句式，强迫其写出有差异化的姿态与动作变化。
* **`enable_thinking` (默认 `True`)**：若启用且检测到 Gemma 4，系统在 System Prompt 头部注入 `<|think|>` 标记，强制触发模型深度推理后再按照 `Segment / Panel` 模板进行结果拼接，使扩展出的提示词画面质感与运动轨迹契合度大幅领先。

---

## 5. 自回归长视频节点 (SulphurAutoregressiveChain) 参数配置指南

为了完美平衡一镜到底的“连贯长镜头”与多镜头的“分镜剪辑”，插件提供了两套配置模式，并在底层架构中对性能与画质进行了全面重构优化：

### 🎬 方案 A：自连贯长镜头模式 (`autoregressive_frame`) —— 追求动作一镜到底
* **适用场景**：想要一段没有剪辑痕迹的、连续的 60 秒动作长视频（一镜到底）。
* **运行机制**：前一段视频的结尾最后 K 帧会作为下一段的基础与放大引导图像，实现无缝衔接。
* **参数推荐与设置**：
  * **`chain_mode`**：设为 `"autoregressive_frame"`（自回归帧模式）。
  * **`autoregressive_guide_strength`**：推荐 **`0.85 ~ 0.9`**（强度大，保证动作和画质的衔接）。
  * **`autoregressive_guide_frames`**：推荐 **`8`** 帧（大约为 333ms 的动作重合带，让模型继承上一段的动作速度和方向）。
  * **`subject_reference_intro_skip`**：设为 **`8`**（系统将自动把第二、三段的开头 8 帧重构帧剪掉，防止画面重复出现）。
  * **`cross_segment_color_match`**：推荐 **`match_first`**（整段视频统一校正到第一段的色彩空间，杜绝闪烁）。

### 🎞️ 方案 B：主体参考分镜切换模式 (`subject_reference`) —— 追求镜头切换且人脸不漂移
* **适用场景**：多镜头电影片段拼接，每一段都是不同的运镜和动作，但人物的角色、长相、衣服必须绝对一致。
* **底层的自适应优化（新特性）**：第一段采用设定的 `guide_strength` 渲染；在后续的 Segment 2 和 3 中，**系统底层会自动将引导强度衰减为 `guide_strength * 0.35` (限制在 `0.05 ~ 0.3` 区间内，如 `0.7` 会衰减至 `~0.24`)**。微弱的引导强度只起人脸与色调锁定作用，**完全不干涉姿态**。
* **参数推荐与设置**：
  * **`chain_mode`**：设为 `"subject_reference"`（主体参考模式）。
  * **`guide_strength`**：设为 **`0.7`**（前段高强起手，后续段自动衰减为弱人脸约束）。
  * **`subject_reference_intro_skip`**：推荐设为 **`0`**（**无需丢弃任何帧**。由于已经去除了姿态拉扯，分镜在交界处会直接如电影一般流畅切换过去）。
  * **`cross_segment_color_match`**：推荐 **`match_previous`**。

