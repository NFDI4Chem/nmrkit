<template>
    <div class="relative">
        <div ref="host" class="nmrium-host"></div>
        <PeakMarks v-if="host" :host="host" :signals="signals" :view="view" />
    </div>
</template>

<script setup>
/**
 * NMRium, like NmriumPanel in the BagIt viewer, but with its side panels closed at first, which
 * leaves the width to the spectrum. They open on a click.
 */
import { onBeforeUnmount, onMounted, ref, shallowRef } from 'vue';
import { createElement } from 'react';
import { createRoot } from 'react-dom/client';
import { NMRium } from 'nmrium';
import PeakMarks from './PeakMarks.vue';
import { viewOf } from './assignments.js';
import '@blueprintjs/core/lib/css/blueprint.css';
import '@blueprintjs/icons/lib/css/blueprint-icons.css';
import '@blueprintjs/select/lib/css/blueprint-select.css';

/** `prepared` is the result of the viewer's prepareLocalNmriumFiles; a new one needs a new `key`. */
const props = defineProps({
    prepared: { type: Object, required: true },
    /** Open the panel that lists the spectra. */
    list: { type: Boolean, default: false },
    /** The peaks to mark, from signalsAt. */
    signals: { type: Array, default: () => [] },
});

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
const view = shallowRef({ nuclei: [], samples: new Set() });
let root = null;

onMounted(() => {
    const { state, aggregator, core, owners } = props.prepared;
    const onChange = (now) => (view.value = viewOf(now, owners));
    root = createRoot(host.value);
    root.render(createElement(NMRium, { state, aggregator, core, onChange, workspace: 'datasetBrowser', customWorkspaces: { datasetBrowser: workspace(props.list) } }));
});
onBeforeUnmount(() => root?.unmount());
</script>
