import { app } from "../../scripts/app.js";

async function saveApiKeyOnServer(provider, key) {
    if (!key || key.trim() === "" || key.includes("●") || key === "HIDDEN_KEY") {
        return;
    }
    try {
        const response = await fetch("/sulphur/save_key", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({ provider, key })
        });
        const res = await response.json();
        console.log("[Sulphur JS] API key save status:", res);
    } catch (e) {
        console.error("[Sulphur JS] Failed to save API key on server:", e);
    }
}

app.registerExtension({
    name: "Sulphur.APIKeyMask",
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name === "SulphurAPIVisionPromptEnhancer") {
            
            // Hook node creation
            const onNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function() {
                const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
                
                const apiKeyWidget = this.widgets.find(w => w.name === "api_key");
                if (apiKeyWidget) {
                    let realValue = "";
                    const providerWidget = this.widgets.find(w => w.name === "api_provider");
                    
                    const getProvider = () => providerWidget ? providerWidget.value : "openai_compatible";
                    
                    // Initial value detection
                    const initialVal = apiKeyWidget.value || "";
                    if (initialVal && initialVal !== "HIDDEN_KEY" && !initialVal.includes("●")) {
                        realValue = initialVal;
                        const provider = getProvider();
                        localStorage.setItem("sulphur_api_key_" + provider, realValue);
                        saveApiKeyOnServer(provider, realValue);
                    } else {
                        const provider = getProvider();
                        const saved = localStorage.getItem("sulphur_api_key_" + provider);
                        if (saved) {
                            realValue = saved;
                        }
                    }

                    apiKeyWidget._real_value = realValue;
                    apiKeyWidget.value = realValue ? "●●●●●●●●●●" : "";

                    // Set widget click listener to identify which widget is being edited
                    apiKeyWidget.mouse = function(event, pos, node) {
                        window._current_editing_widget = apiKeyWidget;
                        return false; // Let ComfyUI process click as normal
                    };

                    // Intercept serialization for both saving workflows and queueing prompts
                    apiKeyWidget.serializeValue = function() {
                        return "HIDDEN_KEY";
                    };

                    // Hook widget callback to clean value changes
                    const origCallback = apiKeyWidget.callback;
                    apiKeyWidget.callback = function(val) {
                        if (val && val !== "HIDDEN_KEY" && !val.includes("●")) {
                            realValue = val;
                            apiKeyWidget._real_value = val;
                            apiKeyWidget.value = "●●●●●●●●●●";
                            const provider = getProvider();
                            localStorage.setItem("sulphur_api_key_" + provider, val);
                            saveApiKeyOnServer(provider, val);
                        } else if (!val) {
                            realValue = "";
                            apiKeyWidget._real_value = "";
                            apiKeyWidget.value = "";
                        }
                        if (origCallback) {
                            origCallback.apply(this, arguments);
                        }
                    };

                    // Add provider switch listener to update realValue and widget value reactively
                    if (providerWidget) {
                        const origProviderCallback = providerWidget.callback;
                        providerWidget.callback = function(val) {
                            const res = origProviderCallback ? origProviderCallback.apply(this, arguments) : undefined;
                            const saved = localStorage.getItem("sulphur_api_key_" + val);
                            apiKeyWidget._real_value = saved || "";
                            apiKeyWidget.value = saved ? "●●●●●●●●●●" : "";
                            return res;
                        };
                    }
                }
                return r;
            };

            // Hook onConfigure to restore key dots after workflow loading finishes
            const onConfigure = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function() {
                const r = onConfigure ? onConfigure.apply(this, arguments) : undefined;
                const apiKeyWidget = this.widgets.find(w => w.name === "api_key");
                if (apiKeyWidget) {
                    const providerWidget = this.widgets.find(w => w.name === "api_provider");
                    const provider = providerWidget ? providerWidget.value : "openai_compatible";
                    const saved = localStorage.getItem("sulphur_api_key_" + provider);
                    if (saved) {
                        apiKeyWidget._real_value = saved;
                        apiKeyWidget.value = "●●●●●●●●●●";
                    } else {
                        apiKeyWidget.value = "HIDDEN_KEY";
                    }
                }
                return r;
            };

            // Hook serialize to guarantee HIDDEN_KEY is saved to json workflows
            const serialize = nodeType.prototype.serialize;
            nodeType.prototype.serialize = function() {
                const data = serialize ? serialize.apply(this, arguments) : {};
                if (data && data.widgets_values) {
                    const apiKeyIdx = this.widgets.findIndex(w => w.name === "api_key");
                    if (apiKeyIdx !== -1) {
                        data.widgets_values[apiKeyIdx] = "HIDDEN_KEY";
                    }
                }
                return data;
            };
        }
    },
    
    async setup() {
        // Hook app.canvas.prompt to mask input dialogs ONLY for the api_key
        // widget of SulphurAPIVisionPromptEnhancer. Earlier versions used a
        // global `window._current_editing_widget` flag that could leak between
        // clicks — if the user clicked api_key then cancelled, the next edit
        // dialog (e.g. on a SetNode's "Constant" widget) would also be masked
        // as ●●●●. This version strictly verifies both the dialog title AND
        // the active node before applying any masking.
        if (app.canvas && app.canvas.prompt) {
            const orgPrompt = app.canvas.prompt;
            app.canvas.prompt = function(title, value, callback, event, multiline) {
                const activeNode = app.canvas.current_node;
                const apiKeyWidget = activeNode ? activeNode.widgets.find(w => w.name === "api_key") : null;

                // Strict check: this dialog is the api_key one only if BOTH
                //   (a) the prompt title is exactly "api_key"
                //   (b) the active node actually has an api_key widget
                // (a) alone could falsely match other nodes named "api_key";
                // (b) alone could falsely match other widgets on our own node.
                const isApiKey = (title === "api_key") && apiKeyWidget != null;

                // Clear any stale per-click marker on every dialog open.
                window._current_editing_widget = null;

                if (!isApiKey) {
                    // Pure passthrough — SetNode / GetNode / other widgets behave normally.
                    return orgPrompt.call(this, title, value, callback, event, multiline);
                }

                const editValue = apiKeyWidget._real_value || "";

                const wrappedCallback = function(newVal) {
                    const providerWidget = activeNode.widgets.find(w => w.name === "api_provider");
                    const provider = providerWidget ? providerWidget.value : "openai_compatible";

                    if (newVal && newVal !== "HIDDEN_KEY" && !newVal.includes("●")) {
                        apiKeyWidget._real_value = newVal;
                        apiKeyWidget.value = "●●●●●●●●●●";
                        localStorage.setItem("sulphur_api_key_" + provider, newVal);
                        saveApiKeyOnServer(provider, newVal);
                    } else if (!newVal) {
                        apiKeyWidget._real_value = "";
                        apiKeyWidget.value = "";
                        localStorage.removeItem("sulphur_api_key_" + provider);
                    } else {
                        apiKeyWidget.value = apiKeyWidget._real_value ? "●●●●●●●●●●" : "HIDDEN_KEY";
                    }
                    if (callback) callback(apiKeyWidget.value);
                };

                const dialog = orgPrompt.call(this, title, editValue, wrappedCallback, event, multiline);
                if (dialog) {
                    const input = dialog.querySelector("input, textarea");
                    if (input) {
                        input.type = "password";
                        input.placeholder = "Enter API Key (hidden)";
                    }
                }
                return dialog;
            };
        }
    }
});
