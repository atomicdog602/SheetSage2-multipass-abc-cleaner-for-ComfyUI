// abc_cleaner v0.13.7 - show/hide the advanced widgets of "SheetSage2 Song to ABC (cleaned, multi-pass)" (class SheetSage2MultiPassABCCleaner).
//
// The node is defined in Python with ALL widgets. This script only changes what the browser draws:
// hidden widgets keep their values, are saved with the workflow, and are still sent to Python.
// Same method as the approved Concept B demo:
//   * widget.hidden = true          -> canvas nodes (classic view) and the newest frontends
//   * widget.options.hidden = true  -> Vue nodes ("Nodes 2.0") on older frontends
//   * widget.computeSize = [0, -4]  -> very old frontends without a hidden flag (collapses the row)
// Runs on node creation and after a workflow loads (onConfigure), then resizes the node to fit.
import { app } from "../../../scripts/app.js";

const NODE_TYPE = "SheetSage2MultiPassABCCleaner";
const TOGGLE = "show_advanced";
// Keep in sync with BASIC_WIDGETS in comfy_node/__init__.py. Everything else is advanced.
const BASIC = new Set(["mode", "passes", "offset_ms", "bypass_cleaner", "split_mode", "split_shift_s", "reject_outlier_passes", "instrumental_output", "save_files", "song_name", "reset_to_defaults_after_run"]);

function isTrue(v) {
    if (typeof v === "string") return ["true", "1", "yes", "on"].includes(v.trim().toLowerCase());
    return !!v;
}

function isLinked(node, w) {
    for (const inp of node.inputs || []) {
        if ((inp.name === w.name || inp.widget?.name === w.name) && inp.link != null) return true;
    }
    return false;
}

function hideWidget(w) {
    if (!w.__abcHideState) w.__abcHideState = { computeSize: w.computeSize, had: "computeSize" in w };
    try { w.hidden = true; } catch (e) { /* read-only on some frontends */ }
    try { w.options ??= {}; w.options.hidden = true; } catch (e) { /* ignore */ }
    w.computeSize = () => [0, -4];
    if (w.element && w.element.style) w.element.style.display = "none";
}

function showWidget(w) {
    try { w.hidden = false; } catch (e) { /* ignore */ }
    try { if (w.options) w.options.hidden = false; } catch (e) { /* ignore */ }
    const st = w.__abcHideState;
    if (st) {
        if (st.had) w.computeSize = st.computeSize; else delete w.computeSize;
        delete w.__abcHideState;
    }
    if (w.element && w.element.style) w.element.style.display = "";
}

function resizeToFit(node) {
    try {
        const want = node.computeSize();
        node.setSize([Math.max(node.size?.[0] ?? 0, want[0]), want[1]]);
    } catch (e) { /* ignore */ }
}

export function applyVisibility(node, resize = true) {
    const widgets = node.widgets || [];
    const toggle = widgets.find((w) => w.name === TOGGLE);
    const show = toggle ? isTrue(toggle.value) : false;
    for (const w of widgets) {
        if (BASIC.has(w.name)) continue;
        if (show || isLinked(node, w)) showWidget(w); else hideWidget(w);
    }
    try {
        if (Array.isArray(node.widgets)) node.widgets = [...node.widgets];
        node.graph?.trigger?.("node:property:changed", {
            type: "node:property:changed", nodeId: node.id,
            property: "bgcolor", oldValue: node.bgcolor, newValue: node.bgcolor,
        });
    } catch (e) { /* ignore */ }
    if (resize) resizeToFit(node);
    node.setDirtyCanvas?.(true, true);
}

function later(fn) {
    if (typeof requestAnimationFrame === "function") requestAnimationFrame(fn); else setTimeout(fn, 0);
}

app.registerExtension({
    name: "abc_cleaner.advanced_toggle",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE_TYPE) return;
        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origCreated?.apply(this, arguments);
            const node = this;
            const toggle = (node.widgets || []).find((w) => w.name === TOGGLE);
            if (toggle && !toggle.__abcWrapped) {
                const origCb = toggle.callback;
                toggle.callback = function () {
                    const rc = origCb?.apply(this, arguments);
                    applyVisibility(node, true);
                    return rc;
                };
                toggle.__abcWrapped = true;
            }
            applyVisibility(node, true);
            later(() => applyVisibility(node, true));
            return r;
        };
        const origConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = origConfigure?.apply(this, arguments);
            const node = this;
            applyVisibility(node, false);
            later(() => applyVisibility(node, true));
            return r;
        };
    },
});
