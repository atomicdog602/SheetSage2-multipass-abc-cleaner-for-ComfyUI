// abc_cleaner v11 (2.1.0) - ComfyUI frontend helpers for the SheetSage2 ABC cleaner.
//
// 1. Toast: the Python side calls PromptServer.instance.send_sync("abc_cleaner.warning", {...})
//    when split mode's best_guess joins two halves whose overlap did not match.
//    This extension shows a visible toast (or an alert() on old frontends
//    without the toast API) telling the user to check the report output.
// 2. Clear on Run (v11): as soon as Run is clicked, the text boxes of display
//    nodes (Show Text / Preview Any / Display ...) wired to a cleaner node's
//    abc / report / raw_passes outputs are emptied, so a stale result from the
//    last run is never mistaken for the new one. Only display-type nodes
//    downstream of the cleaner are touched; YuE2 Generate Music and other
//    real nodes (lyrics, settings) are never changed.
import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const EVENT = "abc_cleaner.warning";
const CLEANER_TYPES = new Set(["SheetSage2MultiPassABCCleaner"]);
const DISPLAY_TYPE_RE = /(show|preview|display|view)/i;

function showWarning(detail) {
    const d = detail || {};
    const title = d.title || "ABC Cleaner warning";
    const message =
        (d.message || "Something needs your attention.") +
        " Open the node's report output for details.";
    const toast = app?.extensionManager?.toast;
    if (toast && typeof toast.add === "function") {
        toast.add({ severity: d.kind === "error" ? "error" : "warn", summary: title, detail: message, life: 20000 });
        return;
    }
    // Older ComfyUI frontends: fall back to a plain alert.
    window.alert(`${title}\n\n${message}`);
}

function getLink(graph, id) {
    const links = graph?.links;
    if (!links) return null;
    if (typeof links.get === "function") return links.get(id) || null;
    return links[id] || null;
}

function nodeTypeOf(node) {
    return String(node?.comfyClass || node?.type || "");
}

function clearDisplayNode(node) {
    let changed = false;
    for (const w of node.widgets || []) {
        if (typeof w.value === "string" && w.value !== "") {
            w.value = "";
            if (w.inputEl) w.inputEl.value = "";
            if (w.element && "value" in w.element) w.element.value = "";
            changed = true;
        }
    }
    if (Array.isArray(node.widgets_values)) {
        node.widgets_values = node.widgets_values.map((v) => (typeof v === "string" ? "" : v));
    }
    if (changed) node.setDirtyCanvas?.(true, true);
}

// Empty the report / ABC boxes fed by every cleaner node in the workflow.
function clearCleanerOutputs() {
    const graph = app?.graph;
    const nodes = graph?._nodes || graph?.nodes || [];
    for (const node of nodes) {
        if (!CLEANER_TYPES.has(nodeTypeOf(node))) continue;
        for (const out of node.outputs || []) {
            for (const id of out.links || []) {
                const link = getLink(graph, id);
                const target = link ? graph.getNodeById(link.target_id) : null;
                if (target && DISPLAY_TYPE_RE.test(nodeTypeOf(target))) clearDisplayNode(target);
            }
        }
    }
    app?.canvas?.setDirty?.(true, true);
}

function safeClear() {
    try {
        clearCleanerOutputs();
    } catch (err) {
        console.warn("abc_cleaner: could not clear the output boxes", err);
    }
}

app.registerExtension({
    name: "abc_cleaner.toast",
    setup() {
        api.addEventListener(EVENT, (event) => showWarning(event?.detail));
        // Clear when Run is clicked (before the prompt is queued) ...
        const original = app.queuePrompt;
        if (typeof original === "function" && !original.__abcCleanerWrapped) {
            const wrapped = async function (...args) {
                safeClear();
                return original.apply(this, args);
            };
            wrapped.__abcCleanerWrapped = true;
            app.queuePrompt = wrapped;
        }
        // ... and again when execution starts (newer frontends that queue another way).
        api.addEventListener("execution_start", () => safeClear());
    },
});
