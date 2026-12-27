<template>
    <main class="min-w-0 flex-1 space-y-4 p-4 lg:overflow-y-auto">
        <h2 class="sr-only">Prediction</h2>
        <div class="!mt-0 grid items-start gap-4 xl:grid-cols-2">
            <form class="space-y-3 rounded-lg border border-gray-200 bg-white p-4" @submit.prevent="predict">
                <StructureInput v-model="smiles" label="SMILES" />
                <p v-if="error" role="alert" class="text-sm text-red-700">{{ error }}</p>
                <div class="flex items-center gap-3">
                    <button type="submit" class="rounded-md bg-teal-600 px-3 py-1.5 text-sm font-semibold text-white disabled:opacity-50" :disabled="busy || !smiles.trim()">Predict</button>
                    <p v-if="busy" class="text-sm text-gray-500">Predicting… The first time takes a minute.</p>
                    <InfoTip class="ml-auto" about="the prediction">
                        <p>The shifts come from measured shifts of similar atoms, in our dataset and in nmrshiftdb2.</p>
                        <p>Nothing is saved, and the structure is not sent to any other service.</p>
                    </InfoTip>
                </div>
            </form>
            <section v-if="found" class="rounded-lg border border-gray-200 bg-white" aria-label="Predicted shifts">
                <div class="flex items-center gap-2 border-b border-gray-200 px-4 py-2">
                    <h3 class="font-bold">Shifts</h3>
                    <span class="rounded-full bg-amber-100 px-2 py-0.5 text-xs font-semibold text-amber-900">predicted</span>
                    <InfoTip class="ml-auto" about="the shifts">
                        <p><b>Range</b>: half of the known values lie in it.</p>
                        <p><b>Spheres</b>: how many bonds around the atom are the same in the compounds it rests on, 6 at most. With 3 or fewer the shift is only a rough guide.</p>
                        <p>Hydrogens on O, N and S are not predicted.</p>
                    </InfoTip>
                </div>
                <AtomDrawing class="mx-auto max-w-lg p-2" :structure="found.molfile" :signals="signals" :focus="focus" :width="480" :height="210" @point="pointed = $event" @keep="keep" />
                <div class="max-h-64 overflow-auto border-t border-gray-200" @pointerleave="pointed = null">
                    <table class="w-full text-sm tabular-nums">
                        <thead class="sticky top-0 bg-gray-50 text-left text-xs text-gray-600">
                            <tr>
                                <th scope="col" class="px-3 py-1 font-semibold">Atoms</th>
                                <th scope="col" class="px-2 py-1 text-right font-semibold">ppm</th>
                                <th scope="col" class="px-2 py-1 text-right font-semibold">Range</th>
                                <th scope="col" class="px-2 py-1 font-semibold">Spheres</th>
                                <th scope="col" class="px-3 py-1 text-right font-semibold">Compounds</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr
                                v-for="row in rows"
                                :key="row.key"
                                class="cursor-pointer border-t border-gray-100"
                                :class="{ 'bg-teal-50': isLit(row) }"
                                @pointerenter="pointed = row"
                                @click="keep(row)"
                            >
                                <td class="px-3 py-1">{{ row.nucleus === '1H' ? 'H on' : 'C' }} {{ row.atoms.map((n) => n + 1).join(', ') }}</td>
                                <td class="px-2 py-1 text-right font-semibold">{{ ppm(row.shift, row) }}</td>
                                <td class="whitespace-nowrap px-2 py-1 text-right text-gray-500" :title="`All values: ${ppm(row.low, row)} to ${ppm(row.high, row)} ppm`">{{ row.compounds > 1 ? `${ppm(row.q1, row)} to ${ppm(row.q3, row)}` : '' }}</td>
                                <td class="whitespace-nowrap px-2 py-1">
                                    {{ row.spheres }}
                                    <span v-if="row.rough" class="ml-1 rounded bg-amber-100 px-1 text-xs text-amber-900">rough</span>
                                </td>
                                <td class="px-3 py-1 text-right text-gray-600" :title="supportOf(row)">{{ row.compounds }}</td>
                            </tr>
                        </tbody>
                    </table>
                </div>
            </section>
        </div>
        <section v-if="found && prepared" class="space-y-2" aria-label="Predicted spectra">
            <div class="flex flex-wrap items-center gap-x-4 gap-y-1">
                <h3 class="text-base font-bold">Spectra</h3>
                <span class="rounded-full bg-amber-100 px-2 py-0.5 text-xs font-semibold text-amber-900">predicted</span>
                <select v-model.number="frequency" class="field !mt-0 !w-auto !py-1" aria-label="¹H frequency"><option v-for="mhz in FREQUENCIES" :key="mhz" :value="mhz">{{ mhz }} MHz</option></select>
                <InfoTip about="the spectra">
                    <p>Only the shifts come from data. The shape of the lines is assumed, so real multiplets can look different.</p>
                    <p>Lines are 1 Hz wide, without solvent. Couplings to hydrogens on neighbouring carbons are {{ COUPLINGS.single }} Hz, {{ COUPLINGS.aromatic }} Hz in aromatic rings and {{ COUPLINGS.double }} Hz across a double bond. ¹³C is decoupled.</p>
                </InfoTip>
            </div>
            <SpectrumViewer :key="turn" :prepared="prepared" :signals="focus?.signals" list />
        </section>
    </main>
</template>

<script setup>
import { computed, ref, shallowRef, watch } from 'vue';
import AtomDrawing from './AtomDrawing.vue';
import InfoTip from './InfoTip.vue';
import StructureInput from './StructureInput.vue';
import SpectrumViewer from './SpectrumViewer.vue';
import { predictShifts } from './api.js';
import { COUPLINGS, predictedState } from './predictedSpectra.js';
import { predictedRows, supportOf } from './prediction.js';

const smiles = ref('');
const FREQUENCIES = [300, 400, 500, 600, 800];

const found = shallowRef(null);
const frequency = ref(400);
const prepared = shallowRef(null);
const turn = ref(0);
const busy = ref(false);
const error = ref(null);
const pointed = shallowRef(null);
const kept = shallowRef(null);

const rows = computed(() => (found.value ? predictedRows(found.value) : []));
const signals = computed(() => rows.value.flatMap((row) => row.signals));
const focus = computed(() => pointed.value ?? kept.value);
const isLit = (row) => focus.value?.key === row.key || Boolean(focus.value?.key.startsWith('atom') && focus.value.signals.some((s) => row.signals.includes(s)));
const ppm = (value, { nucleus }) => value.toFixed(nucleus === '1H' ? 2 : 1);

watch([found, frequency], () => {
    prepared.value = found.value && predictedState(found.value, frequency.value);
    turn.value += 1;
});

function keep(choice) {
    kept.value = choice && choice.key !== kept.value?.key ? choice : null;
}

async function predict() {
    busy.value = true;
    error.value = null;
    kept.value = null;
    pointed.value = null;
    try {
        found.value = await predictShifts(smiles.value.trim());
    } catch (e) {
        found.value = null; // an earlier result must not pass for this structure
        error.value = e.message;
    } finally {
        busy.value = false;
    }
}
</script>
