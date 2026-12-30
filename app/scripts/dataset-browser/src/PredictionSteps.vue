<template>
    <section v-if="about?.weights" class="rounded-lg border border-gray-200 bg-white" aria-labelledby="steps">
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
                    <span v-if="example" class="shrink-0 text-right tabular-nums"><b :class="{ 'text-lg': step.result }">{{ step.shift.toFixed(1) }} ppm</b><span class="block text-xs text-gray-600">{{ step.note }}</span></span>
                </li>
            </ol>
        </div>

        <div class="border-t border-gray-200 px-4 py-3">
            <div class="mb-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-sm">
                <h4 class="font-semibold">Weight of CSP5, by matching spheres</h4>
                <span class="flex items-center gap-1.5 text-xs text-gray-600"><i class="h-2.5 w-2.5 rounded-sm" :style="{ background: TABLE }"></i>Lookup table</span>
                <span class="flex items-center gap-1.5 text-xs text-gray-600"><i class="h-2.5 w-2.5 rounded-sm" :style="{ background: NETWORK }"></i>CSP5</span>
                <InfoTip about="the weights">
                    <p>A sphere holds the atoms that are one bond further away. The more spheres match a known compound, the more the table counts.</p>
                    <p>The weights were chosen so that known shifts are predicted best. Where too few shifts were known to choose one, CSP5 counts alone.</p>
                </InfoTip>
            </div>
            <div class="grid gap-x-6 gap-y-3 sm:grid-cols-2">
                <div v-for="(weights, nucleus) in about.weights" :key="nucleus" class="flex items-end gap-2" role="img" :aria-label="`Weight of CSP5 for ${isotopes(nucleus)} with 1 to 6 matching spheres: ${weights.map(share).join(', ')}`">
                    <b class="w-8 pb-4 text-sm">{{ isotopes(nucleus) }}</b>
                    <div v-for="(weight, index) in weights" :key="index" class="flex-1 text-center text-xs tabular-nums text-gray-600" :title="`${index + 1} matching ${index ? 'spheres' : 'sphere'}: table ${share(1 - weight)}, CSP5 ${share(weight)}`">
                        <span class="block text-[0.6875rem]">{{ share(weight) }}</span>
                        <span class="flex h-14 flex-col gap-0.5 overflow-hidden rounded-sm">
                            <span v-if="weight" :style="{ flex: weight, background: NETWORK }"></span>
                            <span v-if="weight < 1" :style="{ flex: 1 - weight, background: TABLE }"></span>
                        </span>
                        <span class="block font-semibold" :class="nucleus === '13C' && example?.spheres === index + 1 ? 'text-gray-900 underline underline-offset-2' : ''">{{ index + 1 }}</span>
                    </div>
                </div>
            </div>
        </div>

        <div class="grid gap-3 border-t border-gray-200 px-4 py-3 text-sm sm:grid-cols-2">
            <div v-if="Object.keys(about.errors).length">
                <h4 class="flex items-center gap-1.5 font-semibold">
                    Mean deviation
                    <InfoTip about="the deviation">
                        <p>Measured on {{ Object.entries(about.errors).map(([n, e]) => `${e.signals.toLocaleString('en')} ${isotopes(n)}`).join(' and ') }} shifts that authors assigned. Their compounds were left out of the table.</p>
                        <p>CSP5 may have learned from some of these compounds, so its result can look better than it is.</p>
                    </InfoTip>
                </h4>
                <p v-for="(e, nucleus) in about.errors" :key="nucleus" class="tabular-nums text-gray-700">{{ isotopes(nucleus) }}: <b>{{ e.joined.toFixed(2) }} ppm</b>, table alone {{ e.table.toFixed(2) }} ppm</p>
            </div>
            <div>
                <h4 class="font-semibold">When the two disagree</h4>
                <p class="text-gray-700">More than {{ about.far['13C'] }} ppm (¹³C) or {{ about.far['1H'] }} ppm (¹H) apart, the shift is marked <span class="rounded bg-red-100 px-1 text-xs text-red-800">differ</span> and is doubtful.</p>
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
import { EXAMPLE, tellingSignal } from './prediction.js';
import { written } from './solvents.js';
import { isotopes } from './spectra.js';

defineProps({ busy: { type: Boolean, default: false } });
defineEmits(['try']);

const TABLE = '#0d9488';
const NETWORK = '#8b5cf6';

const about = shallowRef(null); // stays empty where the server has no CSP5
const found = shallowRef(null);
const failed = ref('');
const example = computed(() => found.value && tellingSignal(found.value));
const share = (weight) => `${Math.round(100 * weight)}%`;

const steps = computed(() => {
    const signal = example.value;
    const weight = signal && about.value.weights['13C'][signal.spheres - 1];

    return [
        { name: '1. Lookup table', color: TABLE, text: signal ? `${signal.spheres} of 6 spheres around the atom match known shifts` : 'Finds known shifts of atoms with the same surroundings', shift: signal?.table_shift, note: signal && `counts ${share(1 - weight)}` },
        { name: '2. CSP5', color: NETWORK, text: `A neural network predicts the same atom, here in ${written(EXAMPLE.solvent)}`, shift: signal?.csp5_shift, note: signal && `counts ${share(weight)}` },
        { name: '3. Combined', color: '#111827', text: 'The weighted mean of both, shown with both values', shift: signal?.shift, note: signal?.within && `± ${signal.within.toFixed(1)}`, result: true },
    ];
});

onMounted(async () => {
    try {
        about.value = await loadAboutPrediction();
        if (about.value.weights) {
            found.value = await predictShifts(EXAMPLE.smiles, EXAMPLE.solvent);
        }
    } catch {
        failed.value = 'The example could not be loaded.'; // the page works without it
    }
});
</script>
