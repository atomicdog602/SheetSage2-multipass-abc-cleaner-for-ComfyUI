// abc_cleaner v0.13.10 - reset_to_defaults_after_run for the cleaner node and connected Advanced Settings subnode.
//
// Python cannot change widget values, so the node does it through the browser:
//   1. When a cleaner node with reset_to_defaults_after_run ON finishes, the Python side sends
//      "abc_cleaner.run_done" {node: <id>}. We only remember the node id.
//   2. When the WHOLE prompt has finished successfully ("execution_success", or on older frontends
//      "executing" with a null node), we wait a moment (so every output box has been filled in)
//      and then put the remembered node's widgets — AND any connected SheetSage2CleanerAdvanced
//      ("ABC Cleaner Advanced Settings") subnode's widgets — back to the defaults declared in each
//      node definition. The reset switch itself stays on.
//   3. A failed or interrupted run ("execution_error", "execution_interrupted") forgets the
//      pending nodes, so nothing is reset.
// Linked widget inputs (audio, encoder ...) and other nodes (Show Text / Preview boxes) are left alone.
import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const EVENT = "abc_cleaner.run_done";
const RESET_WIDGET = "reset_to_defaults_after_run";
const MAIN_TYPES = new Set(["SheetSage2MultiPassABCCleaner"]);
const ADVANCED_TYPES = new Set(["SheetSage2CleanerAdvanced"]);
const CLEANER_TYPES = new Set([...MAIN_TYPES, ...ADVANCED_TYPES]);
const ADVANCED_INPUT = "advanced_settings";
// v13.2: the show/hide switch is a view setting, never reset.
const KEEP_WIDGETS = new Set([RESET_WIDGET, "show_advanced"]);
const DELAY_MS = 400;

const pending = new Set();
let timer = null;

// Default of one input spec: [type, {default: ...}], [[choices], {...}], or v2 ["COMBO", {options: [...], default: ...}].
export function defaultOf(spec) {
    if (!Array.isArray(spec)) return undefined;
    const type = spec[0];
    const opts = spec[1] || {};
    if (opts.default !== undefined) return opts.default;
    if (Array.isArray(type)) return type.length ? type[0] : undefined;
    if (type === "COMBO" && Array.isArray(opts.options) && opts.options.length) return opts.options[0];
    if (type === "BOOLEAN") return false;
    if (type === "STRING") return "";
    return undefined;
}

export function collectDefaults(nodeData) {
    const defaults = {};
    const input = nodeData?.input || {};
    for (const group of ["required", "optional"]) {
        for (const [name, spec] of Object.entries(input[group] || {})) {
            const d = defaultOf(spec);
            if (d !== undefined) defaults[name] = d;
        }
    }
    return defaults;
}

function isLinked(node, widget) {
    for (const inp of node.inputs || []) {
        const w = inp.widget;
        if ((inp.name === widget.name || (w && w.name === widget.name)) && inp.link != null) return true;
    }
    return false;
}

export function resetNodeToDefaults(node) {
    const defaults = node?.constructor?.__abcCleanerDefaults;
    if (!defaults) return 0;
    let n = 0;
    for (const w of node.widgets || []) {
        if (KEEP_WIDGETS.has(w.name) || !(w.name in defaults)) continue;
        if (isLinked(node, w)) continue; // a wired value is not a widget setting
        const d = defaults[w.name];
        const prev = w.value;
        if (prev === d) continue;
        w.value = d;
        if (w.inputEl && "value" in w.inputEl) w.inputEl.value = d; // STRING / DOM widgets
        if (typeof w.callback === "function") {
            try {
                w.callback(d, app?.canvas, node, [0, 0], null);
            } catch (_) {
                // ignore widget callback errors in custom/headless frontends
            }
        }
        if (typeof node.onWidgetChanged === "function") {
            try {
                node.onWidgetChanged(w.name, d, prev, w);
            } catch (_) {
                // ignore frontend-specific widget change hook errors
            }
        }
        n++;
    }
    node.setDirtyCanvas?.(true, true);
    return n;
}

function lookupLink(graph, linkId) {
    const links = graph?.links;
    if (!links || linkId == null) return null;
    if (typeof links.get === "function") return links.get(linkId) ?? links.get(Number(linkId)) ?? null;
    return links[linkId] ?? links[String(linkId)] ?? null;
}

export function findConnectedAdvancedNode(node, graph) {
    const advInput = (node?.inputs || []).find((inp) => inp.name === ADVANCED_INPUT);
    if (!advInput || advInput.link == null) return null;
    const link = lookupLink(graph, advInput.link);
    if (!link || link.origin_id == null) return null;
    const advNode = graph?.getNodeById?.(Number(link.origin_id)) ?? graph?.getNodeById?.(link.origin_id) ?? null;
    if (!advNode) return null;
    const cls = String(advNode.comfyClass || advNode.type || "");
    return ADVANCED_TYPES.has(cls) ? advNode : null;
}

function findNode(id) {
    const graph = app?.graph;
    const last = String(id).split(":").pop(); // subgraph paths look like "12:5"
    return graph?.getNodeById?.(Number(last)) ?? graph?.getNodeById?.(Number(id)) ?? null;
}

function applyPending() {
    timer = null;
    const ids = Array.from(pending);
    pending.clear();
    const graph = app?.graph;
    for (const id of ids) {
        try {
            const node = findNode(id);
            if (!node || !MAIN_TYPES.has(String(node.comfyClass || node.type))) continue;
            const sw = (node.widgets || []).find((w) => w.name === RESET_WIDGET);
            if (!sw || !sw.value) continue; // the switch was turned off meanwhile
            resetNodeToDefaults(node);
            // v0.13.9 (item 6): also reset a connected ABC Cleaner Advanced Settings subnode.
            const advNode = findConnectedAdvancedNode(node, graph);
            if (advNode) resetNodeToDefaults(advNode);
        } catch (err) {
            console.warn("abc_cleaner: could not reset the node", err);
        }
    }
    app?.canvas?.setDirty?.(true, true);
}

function promptFinishedOk() {
    if (!pending.size || timer) return;
    timer = setTimeout(applyPending, DELAY_MS);
}

function forgetPending() {
    pending.clear();
    if (timer) {
        clearTimeout(timer);
        timer = null;
    }
}

app.registerExtension({
    name: "abc_cleaner.reset",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (!CLEANER_TYPES.has(nodeData?.name)) return;
        nodeType.__abcCleanerDefaults = collectDefaults(nodeData);
    },
    setup() {
        api.addEventListener(EVENT, (event) => {
            const id = event?.detail?.node;
            if (id !== undefined && id !== null) pending.add(String(id));
        });
        api.addEventListener("execution_start", forgetPending); // a stale id from a cancelled run
        api.addEventListener("execution_success", promptFinishedOk);
        // Older frontends have no execution_success: "executing" with a null node ends the prompt.
        api.addEventListener("executing", (event) => {
            const d = event?.detail;
            if (d === null || d === undefined || (typeof d === "object" && (d.node === null || d.node === undefined)))
                promptFinishedOk();
        });
        api.addEventListener("execution_error", forgetPending);
        api.addEventListener("execution_interrupted", forgetPending);
    },
});
