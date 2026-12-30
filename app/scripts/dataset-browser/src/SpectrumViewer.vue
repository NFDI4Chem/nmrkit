<template>
    <div>
        <Teleport v-if="bar" :to="bar">
            <button v-for="{ name, ids } in prepared.groups" :key="ids[0]" type="button" class="segment" :class="{ 'segment-on': isShown(ids) }" :aria-pressed="isShown(ids)" :title="ids.map(titleOf).join('\n')" @click="show(ids)">
                {{ name }}<span v-if="ids.length > 1" class="ml-1 text-xs font-normal tabular-nums opacity-70">{{ ids.length }}</span>
            </button>
            <button v-for="name in prepared.pending" :key="name" type="button" class="segment" :class="{ 'animate-pulse': !prepared.ready, 'segment-on': wanted === name }" :aria-pressed="wanted === name" :title="prepared.ready ? undefined : 'Loading, opens when it is there'" @click="$emit('want', wanted === name ? null : name)">{{ name }}<span v-if="!prepared.ready" class="sr-only"> loading</span></button>
        </Teleport>
        <div class="relative">
            <div ref="host" class="nmrium-host" @pointerdown.capture="press" @pointerup.capture="up" @wheel.capture.passive="$emit('touch')"></div>
            <PeakMarks v-if="host" :host="host" :signals="signals" :view="view" :bands="bands" />
        </div>
    </div>
</template>

<script setup>
/**
 * NMRium, like NmriumPanel in the BagIt viewer, but with its side panels closed at first, which
 * leaves the width to the spectrum. They open on a click.
 */
import { computed, onBeforeUnmount, onMounted, ref, shallowRef } from 'vue';
import { createElement } from 'react';
import { createRoot } from 'react-dom/client';
import { NMRium } from 'nmrium';
import PeakMarks from './PeakMarks.vue';
import { axesOf, scaleOf, shownIn, viewOf } from './assignments.js';
import { highlighting, solventBands } from './solvents.js';
import { showing } from './spectra.js';
import '@blueprintjs/core/lib/css/blueprint.css';
import '@blueprintjs/icons/lib/css/blueprint-icons.css';
import '@blueprintjs/select/lib/css/blueprint-select.css';

/** `prepared` is the result of the viewer's prepareLocalNmriumFiles; a new one needs a new `key`. */
const props = defineProps({
    prepared: { type: Object, required: true },
    /** The element for the buttons, one for each kind of spectrum, which shows all of that kind together. */
    bar: { type: Object, default: null },
    /** The peaks to mark, from signalsAt. */
    signals: { type: Array, default: () => [] },
    /** (sample, nucleus) => ppm that its scale is off, as the quick check found from the solvent. */
    moved: { type: Function, default: () => 0 },
    /** The name of the kind that the person waits for. */
    wanted: { type: String, default: null },
});

/** `want`: a kind of spectrum whose button was clicked before it was there. `touch`: something was changed in NMRium that a new state would lose. */
const emit = defineEmits(['pick', 'want', 'touch']);

const REACH = 6; // pixels around the pointer in which a peak counts as meant
let down = null;

function press(event) {
    down = event;
    if (event.target.closest('button')) {
        emit('touch');
    }
}

/** A click on a 1D spectrum, not a drag: tell between which shifts, unless it was on a button or beside the spectrum. */
function up(event) {
    const [axis, ...more] = axesOf(host.value);
    const isClick = down && Math.hypot(event.clientX - down.clientX, event.clientY - down.clientY) < 4;
    if (down && !isClick) {
        emit('touch'); // a drag zooms
    }
    if (!isClick || !axis?.across || !axis.scale || more.length) {
        return;
    }
    const origin = host.value.getBoundingClientRect();
    const [x, y] = [event.clientX - origin.x, event.clientY - origin.y];
    const { box, ticks } = axis;
    if (x >= box.left && x <= box.right && y >= box.top && y <= box.bottom) {
        const ppm = scaleOf(ticks.map(([value, pixel]) => [pixel, value]));
        emit('pick', [ppm(x - REACH), ppm(x + REACH)]);
    }
}

const panel = (open = false) => ({ display: true, visible: true, open });
const on = (...names) => Object.fromEntries(names.map((name) => [name, true]));

/** NMRium's own "embedded" workspace, except that a wide window does not open the panels. */
const workspace = {
    version: 1,
    label: 'Dataset browser',
    general: { verticalSplitterCloseThreshold: null },
    display: {
        general: {
            hidePanelOnLoad: true,
            hideHelp: true,
            hideLogs: true,
            hideWorkspaces: true,
            hideGeneralSettings: true,
        },
        panels: {
            spectraPanel: panel(true),
            informationPanel: panel(),
            peaksPanel: panel(),
            integralsPanel: panel(),
            rangesPanel: panel(),
            zonesPanel: panel(),
            processingsPanel: panel(),
        },
        toolBarButtons: on(
            'zoom', 'zoomOut', 'peakPicking', 'integral', 'rangePicking', 'zonePicking', 'autoRangeAndZonePicking',
            'slicing', 'phaseCorrection', 'phaseCorrectionTwoDimensions', 'baselineCorrection', 'apodization',
            'zeroFilling', 'fft', 'realImaginary', 'spectraStackAlignments', 'spectraCenterAlignments', 'exportAs',
        ),
    },
};

const host = ref(null);
const view = shallowRef({ nuclei: [], spectra: [], samples: new Set() });
const bands = computed(() => (highlighting.value ? solventBands(view.value.spectra, view.value.nuclei, props.moved) : []));
const shown = shallowRef(new Set());
/** NMRium writes the name on each line. With many lines the names cover each other and the signals. */
const NAMED = 8;
const crowded = Math.max(0, ...(props.prepared.groups ?? []).map(({ ids }) => ids.length)) > NAMED;
const workspaces = { datasetBrowser: crowded ? { ...workspace, spectraLabel: { visible: false, fields: [] } } : workspace };
let root = null;

let latest = null; // with what a person did in NMRium since

function render(state) {
    const { aggregator, core, owners } = props.prepared;
    const onChange = (now) => {
        latest = now;
        view.value = viewOf(now, owners);
        shown.value = shownIn(now);
    };
    root.render(createElement(NMRium, { state, aggregator, core, onChange, workspace: 'datasetBrowser', customWorkspaces: workspaces }));
}
const titleOf = (id) => props.prepared.state.data.spectra.find((s) => s.id === id)?.info.name;
const isShown = (ids) => ids.some((id) => shown.value.has(id));
const show = (ids) => render(showing(latest?.data?.spectra?.length ? { ...props.prepared.state, data: latest.data } : props.prepared.state, ids));

onMounted(() => {
    root = createRoot(host.value);
    const { state, groups } = props.prepared;
    // The name is longer if there are several with the same technique.
    const first = groups?.find(({ name }) => props.wanted && `${name} `.startsWith(`${props.wanted} `)) ?? groups?.[0];
    render(props.bar ? showing(state, first.ids) : state);
});
onBeforeUnmount(() => root?.unmount());
</script>
