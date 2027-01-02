<template>
    <div>
        <div class="mb-3 flex flex-wrap items-center gap-2">
            <p class="text-sm font-semibold">{{ EXAMPLE.name }} in {{ written(EXAMPLE.solvent) }}</p>
            <NucleusSwitch class="ml-auto" :value="nucleus" @turn="turnTo" />
        </div>
        <p v-if="!chosen" class="p-10 text-center text-sm text-gray-500" role="status">{{ failed || 'Predicting the example…' }}</p>
        <div v-else class="grid gap-x-6 gap-y-3 md:grid-cols-2">
            <div>
                <AtomDrawing class="mx-auto max-w-md" :structure="found.molfile" :signals="drawnSignals" :focus="{ atoms: around }" :width="380" :height="260" @keep="pick" />
                <label class="mt-1 flex items-center gap-3 text-sm">
                    <span class="shrink-0 font-semibold">{{ spheres }} {{ spheres === 1 ? 'sphere' : 'spheres' }}</span>
                    <input v-model.number="spheres" type="range" min="1" max="6" class="w-full accent-teal-600" aria-label="Spheres around the atom" />
                </label>
                <p class="text-xs text-gray-600">Lit up: atoms that the HOSE code of the chosen atom describes with this many spheres. Choose another atom in the drawing or the list.</p>
            </div>
            <div class="space-y-3 text-sm">
                <div class="flex flex-wrap gap-1.5" role="group" aria-label="Signals">
                    <button v-for="row in shown" :key="row.key" type="button" class="chip tabular-nums" :class="{ 'chip-on': row.key === chosen.key }" :aria-pressed="row.key === chosen.key" @click="key = row.key">{{ ppm(row.shift) }}</button>
                </div>
                <dl class="grid grid-cols-2 gap-3">
                    <div class="rounded-lg border border-violet-300 bg-violet-50/50 p-3">
                        <dt class="font-semibold">Neural network</dt>
                        <dd class="tabular-nums"><b class="text-xl">{{ ppm(chosen.shift) }}</b> ppm<span class="block text-gray-600">{{ chosen.within == null ? '' : `± ${ppm(chosen.within)}` }}</span></dd>
                    </div>
                    <div class="rounded-lg border border-teal-300 bg-teal-50/50 p-3">
                        <dt class="font-semibold">Lookup table</dt>
                        <dd class="tabular-nums"><b class="text-xl">{{ ppm(chosen.table_shift ?? chosen.shift) }}</b> ppm<span class="block text-gray-600">{{ chosen.spheres }} of 6 spheres match</span></dd>
                    </div>
                </dl>
                <p class="text-gray-700">The table rests on {{ supportOf(chosen) }}.</p>
                <p class="text-xs text-gray-600 [overflow-wrap:anywhere]">HOSE code: <code>{{ chosen.hose }}</code></p>
            </div>
        </div>

        <div v-if="ranges?.length" class="mt-4 border-t border-gray-100 pt-3 text-sm">
            <p class="font-semibold">Measured ¹³C shifts like that of the CH beside the acid group</p>
            <div class="mt-2 grid grid-cols-[3.5rem_minmax(0,1fr)_3rem_4.5rem] items-center gap-x-2 gap-y-1 text-xs tabular-nums">
                <span class="text-gray-600">Spheres</span><span class="flex justify-between text-gray-600"><span>0</span><span>{{ TOP }} ppm</span></span><span class="text-right text-gray-600">Median</span><span class="text-right text-gray-600">Compounds</span>
                <template v-for="e in ranges" :key="e.spheres">
                    <b>{{ e.spheres }}</b>
                    <span class="relative h-4 bg-gray-50" :title="`Middle half ${e.q1.toFixed(1)} to ${e.q3.toFixed(1)} ppm, all ${e.low.toFixed(1)} to ${e.high.toFixed(1)} ppm`">
                        <i class="absolute top-1.5 h-1 rounded bg-[#7dd3c8]" :style="from(e.low, e.high)"></i>
                        <i class="absolute top-0.5 h-3 min-w-[3px] rounded-sm bg-[#0d7a70]" :style="from(e.q1, e.q3)"></i>
                    </span>
                    <b class="text-right">{{ e.shift.toFixed(1) }}</b><span class="text-right">{{ e.compounds.toLocaleString('en') }}</span>
                </template>
            </div>
            <p class="mt-1 text-xs text-gray-600">Light: all shifts. Dark: the middle half of them.</p>
        </div>
    </div>
</template>

<script setup>
/** One molecule, predicted now by both methods, and what the table knows of one of its carbons with more and more spheres. */
import { computed, onMounted, ref, shallowRef } from 'vue';
import AtomDrawing from './AtomDrawing.vue';
import NucleusSwitch from './NucleusSwitch.vue';
import { predictShifts } from './api.js';
import { atomsAround, EXAMPLE, predictedRows, supportOf } from './prediction.js';
import { written } from './solvents.js';

defineProps({
    /** Of the lookup table, each { spheres, compounds, shift, low, q1, q3, high }. */
    ranges: { type: Array, default: null },
});

const TOP = 120; // ppm, the end of the scale
const found = shallowRef(null);
const failed = ref('');
const nucleus = ref('13C');
const key = ref(null);
const spheres = ref(3);

const rows = computed(() => (found.value ? predictedRows(found.value) : []));
const shown = computed(() => rows.value.filter((row) => row.nucleus === nucleus.value));
const chosen = computed(() => shown.value.find((row) => row.key === key.value) ?? shown.value[Math.floor(shown.value.length / 2)]);
/** The drawing has no hydrogens, so their signals stand at their carbons. */
const drawnSignals = computed(() => shown.value.map((row) => ({ ...row.signals[0], atoms: row.atoms })));
const around = computed(() => atomsAround(found.value.molfile, chosen.value.atoms[0], spheres.value));

const ppm = (value) => value.toFixed(nucleus.value === '1H' ? 2 : 1);
const from = (low, high) => ({ left: `${(100 * low) / TOP}%`, width: `${(100 * (high - low)) / TOP}%` });

function turnTo(each) {
    const same = chosen.value?.atoms[0];
    nucleus.value = each;
    key.value = shown.value.find((row) => row.atoms.includes(same))?.key ?? null;
}

function pick(place) {
    const atom = place?.atoms[0];
    key.value = shown.value.find((row) => row.atoms.includes(atom))?.key ?? key.value;
}

onMounted(async () => {
    try {
        found.value = await predictShifts(EXAMPLE.smiles, EXAMPLE.solvent);
    } catch {
        failed.value = 'The example could not be predicted. Reload the page to try again.';
    }
});
</script>
