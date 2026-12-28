<template>
    <main class="flex min-w-0 flex-1 flex-col gap-4 p-4 lg:overflow-y-auto">
        <h2 class="sr-only">Prediction</h2>
        <!-- The structure stands alone in the middle until there is something to show beside it. -->
        <div :class="found ? 'grid grid-cols-[minmax(0,1fr)] items-start gap-4 lg:grid-cols-[24rem_minmax(0,1fr)]' : 'm-auto w-full max-w-2xl'">
            <form class="space-y-3 rounded-lg border border-gray-200 bg-white p-4" @submit.prevent="predict">
                <StructureInput v-model="smiles" label="SMILES" />
                <p v-if="error" role="alert" class="text-sm text-red-700">{{ error }}</p>
                <div class="flex items-center gap-3">
                    <button type="submit" class="rounded-md bg-teal-600 px-3 py-1.5 text-sm font-semibold text-white disabled:opacity-50" :disabled="busy || !smiles.trim()">Predict</button>
                    <p v-if="busy" class="text-sm text-gray-500">Predicting… The first time takes a minute.</p>
                    <InfoTip class="ml-auto" about="the prediction">
                        <p>The shifts come from measured shifts of similar atoms, in our dataset, in nmrshiftdb2 and in NMRexp, which holds peak lists from papers. Where those know the surroundings of an atom too little, they come from calculated or predicted shifts, which are marked.</p>
                        <p>Nothing is saved, and the structure is not sent to any other service.</p>
                    </InfoTip>
                </div>
            </form>
            <section v-if="found && prepared" class="min-w-0 space-y-2 rounded-lg border border-gray-200 bg-white p-3" aria-label="Predicted spectra">
                <div class="flex flex-wrap items-center gap-x-4 gap-y-1">
                    <h3 class="font-bold">Spectra</h3>
                    <span class="rounded-full bg-amber-100 px-2 py-0.5 text-xs font-semibold text-amber-900">predicted</span>
                    <span role="group" aria-label="Nucleus" class="flex overflow-hidden rounded-md border border-gray-300 text-sm">
                        <button v-for="each in ['1H', '13C']" :key="each" type="button" class="px-3 py-1" :class="nucleus === each ? 'bg-teal-600 font-semibold text-white' : 'bg-white hover:bg-gray-50'" :aria-pressed="nucleus === each" @click="nucleus = each">{{ isotopes(each) }}</button>
                    </span>
                    <select v-model.number="frequency" class="field !mt-0 !w-auto !py-1" aria-label="¹H frequency"><option v-for="mhz in FREQUENCIES" :key="mhz" :value="mhz">{{ mhz }} MHz</option></select>
                    <InfoTip about="the spectra">
                        <p>Only the shifts come from data. The shape of the lines is assumed, so real multiplets can look different.</p>
                        <p>Lines are 1 Hz wide, without solvent. Couplings to hydrogens on neighbouring carbons are {{ COUPLINGS.single }} Hz, {{ COUPLINGS.aromatic }} Hz in aromatic rings and {{ COUPLINGS.double }} Hz across a double bond. ¹³C is decoupled.</p>
                    </InfoTip>
                </div>
                <SpectrumViewer :key="turn" :prepared="prepared" :signals="focus?.signals" />
            </section>
        </div>
        <section v-if="found" class="rounded-lg border border-gray-200 bg-white" aria-label="Predicted shifts">
            <div class="flex items-center gap-2 border-b border-gray-200 px-4 py-2">
                <h3 class="font-bold">Shifts</h3>
                <span class="rounded-full bg-amber-100 px-2 py-0.5 text-xs font-semibold text-amber-900">predicted</span>
                <InfoTip class="ml-auto" about="the shifts">
                    <p><b>±</b>: 9 of 10 such predictions are closer than this to the measured shift.</p>
                    <p><b>Spheres</b>: how many bonds around the atom are the same in the compounds it rests on, 6 at most. With 3 or fewer the shift is only a rough guide.</p>
                    <p><b>COCONUT</b>: the shift rests on natural products whose own shifts were predicted, not measured.</p>
                    <p><b>DFT8K</b>: the shift rests on shifts that were calculated from the structure, not measured.</p>
                    <p><b>HOSE code</b>: the surroundings of the atom, sphere by sphere, that were found in the table. For a hydrogen it is the code of its carbon.</p>
                    <p>Hydrogens on O, N and S are not predicted.</p>
                </InfoTip>
            </div>
            <div class="grid items-center lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
                <AtomDrawing class="mx-auto w-full max-w-xl p-2" :structure="found.full_molfile" :numbered-up-to="found.hydrogens.length" :signals="signals" :focus="focus" :width="480" :height="380" @point="pointed = $event" @keep="keep" />
                <div class="max-h-[28rem] overflow-auto lg:h-full border-t border-gray-200 lg:border-l lg:border-t-0" @pointerleave="pointed = null">
                    <table class="w-full text-sm tabular-nums">
                        <thead class="sticky top-0 bg-gray-50 text-left text-xs text-gray-600">
                            <tr>
                                <th scope="col" class="px-3 py-1 font-semibold">Atoms</th>
                                <th scope="col" class="px-2 py-1 text-right font-semibold">ppm</th>
                                <th scope="col" class="px-2 py-1 text-right font-semibold">±</th>
                                <th scope="col" class="px-2 py-1 font-semibold">Spheres</th>
                                <th scope="col" class="px-2 py-1 text-right font-semibold">Compounds</th>
                                <th scope="col" class="px-3 py-1 font-semibold">HOSE code</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr
                                v-for="row in rows"
                                :key="row.key"
                                class="cursor-pointer border-t border-gray-100"
                                :class="{ 'bg-teal-50': isLit(row) }"
                                @pointerenter="pointed = drawn(row)"
                                @click="choose(row)"
                            >
                                <td class="px-3 py-1">{{ row.nucleus === '1H' ? 'H on' : 'C' }} {{ row.atoms.map((n) => n + 1).join(', ') }}</td>
                                <td class="px-2 py-1 text-right font-semibold">{{ ppm(row.shift, row) }}</td>
                                <td class="whitespace-nowrap px-2 py-1 text-right text-gray-500" :title="`Known values: ${ppm(row.low, row)} to ${ppm(row.high, row)} ppm`">{{ row.within == null ? '' : ppm(row.within, row) }}</td>
                                <td class="whitespace-nowrap px-2 py-1">
                                    {{ row.spheres }}
                                    <span v-if="row.rough" class="ml-1 rounded bg-amber-100 px-1 text-xs text-amber-900">rough</span>
                                </td>
                                <td class="px-2 py-1 text-right text-gray-600" :title="supportOf(row)">
                                    <span v-if="row.origin === 'coconut'" class="mr-1 rounded bg-violet-100 px-1 text-xs text-violet-900">COCONUT</span>
                                    <span v-if="row.origin === 'dft8k'" class="mr-1 rounded bg-violet-100 px-1 text-xs text-violet-900">DFT8K, calculated</span>{{ row.compounds }}
                                </td>
                                <td class="min-w-72 px-3 py-1 font-mono text-xs text-gray-700 [overflow-wrap:anywhere]">{{ row.hose }}</td>
                            </tr>
                        </tbody>
                    </table>
                </div>
            </div>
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
import { isotopes } from './spectra.js';

const smiles = ref('');
const FREQUENCIES = [300, 400, 500, 600, 800];

const found = shallowRef(null);
const frequency = ref(400);
const nucleus = ref('1H'); // the spectrum in front
const prepared = shallowRef(null);
const turn = ref(0);
const busy = ref(false);
const error = ref(null);
const pointed = shallowRef(null);
const kept = shallowRef(null);

const rows = computed(() => (found.value ? predictedRows(found.value) : []));
const signals = computed(() => rows.value.flatMap((row) => row.signals));
const focus = computed(() => pointed.value ?? kept.value);
/** A row as the drawing takes it. */
const drawn = (row) => ({ ...row, atoms: row.lit });
const isLit = (row) => focus.value?.key === row.key || Boolean(focus.value?.key.startsWith('atom') && focus.value.signals.some((s) => row.signals.includes(s)));
const ppm = (value, { nucleus }) => value.toFixed(nucleus === '1H' ? 2 : 1);

watch([found, frequency, nucleus], () => {
    prepared.value = found.value && predictedState(found.value, frequency.value, nucleus.value);
    turn.value += 1;
});

function keep(choice) {
    kept.value = choice && choice.key !== kept.value?.key ? choice : null;
}

/** A click on a row also brings the spectrum with its peak to the front. */
function choose(row) {
    keep(drawn(row));
    nucleus.value = row.nucleus;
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
