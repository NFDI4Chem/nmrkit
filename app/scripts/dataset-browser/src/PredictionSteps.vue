<template>
    <section v-if="about?.networks" class="rounded-lg border border-gray-200 bg-white" aria-labelledby="steps">
        <div class="flex flex-wrap items-center gap-2 border-b border-gray-200 px-4 py-2">
            <h3 id="steps" class="font-bold">How a shift is predicted</h3>
            <button type="button" class="chip ml-auto" :disabled="busy" @click="$emit('try', EXAMPLE)">Try {{ EXAMPLE.name }}</button>
        </div>

        <div class="grid items-center gap-x-4 px-4 py-3 sm:grid-cols-[14rem_minmax(0,1fr)]">
            <figure>
                <AtomDrawing v-if="example" class="mx-auto max-w-56" :structure="found.molfile" :signals="[]" :focus="{ atoms: example.atoms }" :width="240" :height="180" />
                <p v-else class="flex h-40 items-center justify-center text-sm text-gray-500" role="status">{{ failed || 'Loading the example…' }}</p>
                <figcaption v-if="example" class="text-center text-xs text-gray-600">Example: the marked carbon of {{ EXAMPLE.name }}</figcaption>
            </figure>
            <ol class="divide-y divide-gray-100 text-sm">
                <li v-for="step in steps" :key="step.name" class="flex items-center gap-3 py-2">
                    <span class="h-9 w-1.5 shrink-0 rounded-full" :style="{ background: step.color }" aria-hidden="true"></span>
                    <span class="min-w-0 flex-1"><b>{{ step.name }}</b><span class="block text-xs text-gray-600">{{ step.text }}</span></span>
                    <span v-if="step.shift != null" class="shrink-0 text-right tabular-nums"><b :class="{ 'text-lg': step.result }">{{ step.shift.toFixed(1) }} ppm</b><span class="block text-xs text-gray-600">{{ step.note }}</span></span>
                </li>
            </ol>
        </div>

        <div class="grid gap-3 border-t border-gray-200 px-4 py-3 text-sm sm:grid-cols-2">
            <div v-if="Object.keys(about.errors).length">
                <h4 class="flex items-center gap-1.5 font-semibold">
                    Mean deviation
                    <InfoTip about="the deviation">
                        <p>Measured on compounds from papers of July 2025 to December 2026, which neither the networks nor the table had seen.</p>
                        <p>The papers do not say which peak belongs to which atom, so each shift was compared with the peak that fits it best. True errors are somewhat larger.</p>
                    </InfoTip>
                </h4>
                <p v-for="(e, nucleus) in about.errors" :key="nucleus" class="tabular-nums text-gray-700">{{ isotopes(nucleus) }}: <b>{{ e.network.toFixed(nucleus === '1H' ? 3 : 2) }} ppm</b>, lookup table {{ e.table.toFixed(nucleus === '1H' ? 3 : 2) }} ppm</p>
            </div>
            <div>
                <h4 class="font-semibold">When the two disagree</h4>
                <p class="text-gray-700">More than {{ about.far['13C'] }} ppm (¹³C) or {{ about.far['1H'] }} ppm (¹H) apart, the shift is marked <span class="rounded bg-red-100 px-1 text-xs text-red-800">differ</span> and is less certain.</p>
            </div>
        </div>
    </section>
</template>

<script setup>
/** What the prediction does, told with a real example, while there is no result yet. All numbers come from the server. */
import { computed, onMounted, ref, shallowRef } from 'vue';
import AtomDrawing from './AtomDrawing.vue';
import InfoTip from './InfoTip.vue';
import { loadAboutPrediction, predictShifts } from './api.js';
import { EXAMPLE, networkNames, tellingSignal } from './prediction.js';
import { written } from './solvents.js';
import { isotopes } from './spectra.js';

defineProps({ busy: { type: Boolean, default: false } });
defineEmits(['try']);

const TABLE = '#0d9488';
const NETWORK = '#8b5cf6';
const SHAPES = '#6b7280';

const about = shallowRef(null); // stays empty where the server has no network
const found = shallowRef(null);
const failed = ref('');
const example = computed(() => found.value && tellingSignal(found.value));

const steps = computed(() => {
    const signal = example.value;

    return [
        { name: '1. 3D shapes', color: SHAPES, text: 'Ten shapes of the molecule are made. The five lowest in energy count, the lowest most' },
        { name: '2. Neural networks', color: NETWORK, text: `They predict each shape, here in ${written(EXAMPLE.solvent)}: ${networkNames(about.value.networks)}`, shift: signal?.shift, note: signal?.within && `± ${signal.within.toFixed(1)}`, result: true },
        { name: '3. Lookup table', color: TABLE, text: signal ? `Second opinion: ${signal.spheres} of 6 spheres around the atom match known shifts` : 'Second opinion: known shifts of atoms with the same surroundings', shift: signal?.table_shift, note: 'for comparison' },
    ];
});

onMounted(async () => {
    try {
        about.value = await loadAboutPrediction();
        if (about.value.networks) {
            found.value = await predictShifts(EXAMPLE.smiles, EXAMPLE.solvent);
        }
    } catch {
        failed.value = 'The example could not be loaded.'; // the page works without it
    }
});
</script>
