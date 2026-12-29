<template>
    <div>
        <div v-if="buttons" class="flex h-9 items-start gap-1 overflow-x-auto" role="group" aria-label="Spectrum">
            <button v-for="{ name, ids } in prepared.groups" :key="ids[0]" type="button" class="chip h-7 shrink-0 whitespace-nowrap !py-0" :class="{ 'chip-on': isShown(ids) }" :aria-pressed="isShown(ids)" :title="ids.map(titleOf).join('\n')" @click="show(ids)">{{ name }}</button>
        </div>
        <div class="relative">
            <div ref="host" class="nmrium-host" @pointerdown.capture="down = $event" @pointerup.capture="up"></div>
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
    /** Open the panel that lists the spectra. */
    list: { type: Boolean, default: false },
    /** A button for each kind of spectrum, which shows all of that kind together. */
    buttons: { type: Boolean, default: false },
    /** The peaks to mark, from signalsAt. */
    signals: { type: Array, default: () => [] },
    /** (sample, nucleus) => ppm that its scale is off, as the quick check found from the solvent. */
    moved: { type: Function, default: () => 0 },
});

const emit = defineEmits(['pick']);

const REACH = 6; // pixels around the pointer in which a peak counts as meant
let down = null;

/** A click on a 1D spectrum, not a drag: tell between which shifts, unless it was on a button or beside the spectrum. */
function up(event) {
    const [axis, ...more] = axesOf(host.value);
    const isClick = down && Math.hypot(event.clientX - down.clientX, event.clientY - down.clientY) < 4;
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
const workspace = (list) => ({
    version: 1,
    label: 'Dataset browser',
    general: { verticalSplitterCloseThreshold: null },
    display: {
        general: {
            hidePanelOnLoad: !list,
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
});

const host = ref(null);
const view = shallowRef({ nuclei: [], spectra: [], samples: new Set() });
const bands = computed(() => (highlighting.value ? solventBands(view.value.spectra, view.value.nuclei, props.moved) : []));
const shown = shallowRef(new Set());
const workspaces = { datasetBrowser: workspace(props.list) };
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
    render(props.buttons ? showing(state, groups[0].ids) : state);
});
onBeforeUnmount(() => root?.unmount());
</script>
