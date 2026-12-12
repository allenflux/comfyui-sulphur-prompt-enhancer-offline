from .sulphur_nodes import (
    SulphurAPIVisionPromptEnhancer,
    SulphurLTXResolutionAdapter,
    SulphurPromptSplitterForMultiFrame,
    SulphurPromptSplitterForChaining,
    SulphurMultiFrameImageBroadcast,
    SulphurAutoregressiveChain,
    SulphurPromptRelayEncodeTimeline,
)

NODE_CLASS_MAPPINGS = {
    "SulphurAPIVisionPromptEnhancer": SulphurAPIVisionPromptEnhancer,
    "SulphurLTXResolutionAdapter": SulphurLTXResolutionAdapter,
    "SulphurPromptSplitterForMultiFrame": SulphurPromptSplitterForMultiFrame,
    "SulphurPromptSplitterForChaining": SulphurPromptSplitterForChaining,
    "SulphurMultiFrameImageBroadcast": SulphurMultiFrameImageBroadcast,
    "SulphurAutoregressiveChain": SulphurAutoregressiveChain,
    "SulphurPromptRelayEncodeTimeline": SulphurPromptRelayEncodeTimeline,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SulphurAPIVisionPromptEnhancer": "Sulphur API Vision Prompt Enhancer (Image+API)",
    "SulphurLTXResolutionAdapter": "Sulphur LTX Resolution Adapter",
    "SulphurPromptSplitterForMultiFrame": "Sulphur Prompt Splitter for MultiFrame",
    "SulphurPromptSplitterForChaining": "Sulphur Prompt Splitter for Chaining",
    "SulphurMultiFrameImageBroadcast": "Sulphur MultiFrame Image Broadcast",
    "SulphurAutoregressiveChain": "Sulphur Autoregressive Chain",
    "SulphurPromptRelayEncodeTimeline": "Sulphur Prompt Relay Encode (Timeline, Dynamic)",
}

WEB_DIRECTORY = "web"

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS', 'WEB_DIRECTORY']
