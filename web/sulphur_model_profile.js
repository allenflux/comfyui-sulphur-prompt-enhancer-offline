import { app } from "../../scripts/app.js";

// When the user picks a different model, rewrite the sampling widgets to that
// model's tested values — visibly, in the UI, so what will be sent is
// what is on screen.
//
// The DeepSeek profile disables thinking and supplies its tested sampling
// values when selected from the dropdown.
//
// Applied ONLY on a user-driven change of the model dropdown. Loading a saved
// workflow must never rewrite its stored values: production workflows carry
// deliberately tuned numbers (temperature 0.7, frequency_penalty 0.1) that are
// not the node defaults.

const PROFILE_KEYS = ["max_tokens", "temperature", "top_p", "top_k",
                      "frequency_penalty", "enable_thinking"];

let profilePromise = null;
function getProfiles() {
    if (!profilePromise) {
        profilePromise = fetch("/sulphur/model_profiles")
            .then((r) => r.json())
            .then((d) => d.profiles || {})
            .catch((e) => {
                console.error("[Sulphur JS] Could not load model profiles:", e);
                return {};
            });
    }
    return profilePromise;
}

function applyProfile(node, profiles, modelName) {
    const profile = profiles[modelName];
    if (!profile) return;

    const changed = [];
    for (const key of PROFILE_KEYS) {
        if (!(key in profile)) continue;
        const widget = node.widgets?.find((w) => w.name === key);
        if (!widget || widget.value === profile[key]) continue;
        changed.push(`${key}: ${widget.value} → ${profile[key]}`);
        widget.value = profile[key];
        // Some widgets drive other state through their callback; fire it so the
        // programmatic write behaves like a manual one.
        widget.callback?.(widget.value, app.canvas, node);
    }

    if (changed.length) {
        console.log(`[Sulphur JS] Applied '${modelName}' profile — ${changed.join(", ")}`);
        app.graph?.setDirtyCanvas(true, true);
    }
}

app.registerExtension({
    name: "Sulphur.ModelProfile",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "SulphurAPIVisionPromptEnhancer") return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;

            const modelWidget = this.widgets?.find((w) => w.name === "model_name");
            if (!modelWidget) return r;

            const node = this;
            const original = modelWidget.callback;
            modelWidget.callback = function (value, ...rest) {
                const ret = original ? original.apply(this, [value, ...rest]) : undefined;
                // Deliberately not awaited: the dropdown must stay responsive,
                // and the widgets are updated as soon as the profiles arrive.
                getProfiles().then((profiles) => applyProfile(node, profiles, value));
                return ret;
            };

            return r;
        };
    },
});
