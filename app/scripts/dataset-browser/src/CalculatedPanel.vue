<template>
    <section class="flex flex-col text-sm" aria-label="Calculated shifts and geometry">
        <div class="flex flex-wrap items-center gap-1.5 px-3 py-1.5">
            <form v-if="found.connected && !found.problem" class="flex flex-wrap items-center gap-1.5" @submit.prevent="submit">
                <select v-model="solvent" class="field !mt-0 !w-auto !py-0.5" aria-label="Solvent of the calculation">
                    <option v-for="(name, key) in found.solvents" :key="key" :value="key">{{ name }}</option>
                </select>
                <select v-model="method" class="field !mt-0 !w-auto !py-0.5" aria-label="Method">
                    <option v-for="(name, key) in found.methods" :key="key" :value="key">{{ name }}</option>
                </select>
                <button type="submit" class="rounded-md bg-teal-600 px-3 py-0.5 font-semibold text-white disabled:opacity-50" :disabled="busy || Boolean(same)" :title="same ? 'Submitted before' : undefined">{{ busy ? 'Submitting…' : 'Calculate' }}</button>
            </form>
            <p v-else class="text-gray-600">{{ found.problem || 'Not connected to Nutmeg.' }}</p>
            <InfoTip about="the calculation">
                <p>Nutmeg optimises the geometry and calculates the ¹H and ¹³C shifts with density functional theory. It takes from half an hour to many hours, and longer for large molecules. You can close the page; the results are here when you come back.</p>
                <p>One conformer is calculated. Flexible molecules can differ more from the measurement.</p>
                <p><b>PBE0</b> optimises the geometry in the chosen solvent, <b>B3LYP</b> without solvent. The shifts always include it.</p>
                <p>The structure and the compound's id are sent to Nutmeg. The results are stored apart from the measured data.</p>
            </InfoTip>
            <span v-if="found.calculations.length" class="mx-1 h-5 w-px bg-gray-200" aria-hidden="true"></span>
            <button v-for="each in found.calculations" :key="keyOf(each)" type="button" class="chip !py-0.5" :class="{ 'chip-on': each === current }" :aria-pressed="each === current" @click="$emit('choose', keyOf(each))">
                {{ found.solvents[each.solvent] }}, {{ each.method.toUpperCase() }}<template v-if="each.status !== 'complete'"> ({{ each.status === 'failed' ? 'failed' : each.state.startsWith('Running') ? 'running' : 'waiting' }})</template>
            </button>
        </div>
        <p v-if="error" role="alert" class="px-3 pb-1.5 text-red-700">{{ error }}</p>
        <template v-if="current">
            <p v-if="current.status === 'failed'" class="border-t border-gray-100 px-3 py-2 text-red-700">Failed: {{ current.error }}</p>
            <p v-else-if="current.status !== 'complete'" role="status" class="border-t border-gray-100 px-3 py-2 text-gray-700">
                {{ current.state || 'Submitted' }}. Submitted {{ when(current.submitted) }} by {{ current.person }}.
                <a :href="current.service" class="text-teal-700 underline" target="_blank" rel="noopener noreferrer">Open in Nutmeg ↗</a>
            </p>
            <div v-else class="grid min-h-0 flex-1 border-t border-gray-100 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
                <div class="flex min-h-0 flex-col">
                    <div class="flex flex-wrap items-center gap-x-3 gap-y-0.5 px-3 py-1 text-xs">
                        <span class="rounded-full bg-amber-100 px-2 py-0.5 font-semibold text-amber-900">calculated</span>
                        <span v-for="mean in means" :key="mean.nucleus">{{ isotopes(mean.nucleus) }} off by <b>{{ mean.off.toFixed(mean.nucleus === '1H' ? 2 : 1) }}</b> ppm</span>
                        <InfoTip about="the comparison">
                            <p>The mean difference between calculated and measured shifts.<template v-if="current.expected_error['13C']"> For the test set of this method it is {{ current.expected_error['1H'] }} ppm for ¹H and {{ current.expected_error['13C'] }} ppm for ¹³C.</template></p>
                            <p>Measured shifts are those assigned on this page, by users, authors or the program, in this order{{ sameSolvent ? ', in the same solvent' : '. None are in this solvent, so the others are used' }}. Hydrogens on O and N are often far off.</p>
                            <p>Shifts of equivalent atoms are averaged. The shape of the calculated lines is assumed.</p>
                        </InfoTip>
                        <span v-if="current.guessed_stereo" class="font-semibold text-amber-800">One of several stereoisomers</span>
                        <InfoTip v-if="current.guessed_stereo" about="the stereoisomers">The structure leaves {{ current.guessed_stereo }} {{ current.guessed_stereo === 1 ? 'stereocentre or double bond' : 'stereocentres or double bonds' }} open. The program chose one isomer, which may not be the one that was measured.</InfoTip>
                        <span v-if="current.outdated" class="font-semibold text-amber-800">For an earlier structure</span>
                    </div>
                    <div class="min-h-0 flex-1 overflow-auto" @pointerleave="$emit('point', null)">
                        <table class="w-full tabular-nums">
                            <thead class="sticky top-0 z-10 bg-gray-50 text-xs text-gray-600">
                                <tr>
                                    <th scope="col" class="px-3 py-1 text-left font-semibold">Atoms</th>
                                    <th scope="col" class="px-2 py-1 text-right font-semibold" :style="{ color: COLORS.calculated }">Calculated</th>
                                    <th scope="col" class="px-2 py-1 text-right font-semibold">Measured</th>
                                    <th scope="col" class="px-3 py-1 text-right font-semibold">Difference</th>
                                </tr>
                            </thead>
                            <tbody>
                                <tr v-for="row in rows" :key="row.key" class="cursor-pointer border-t border-gray-100" :class="{ 'bg-teal-50': isLit(row) }" @pointerenter="$emit('point', row)" @click="$emit('keep', row)">
                                    <td class="px-3 py-1">{{ row.nucleus === '1H' ? 'H on' : 'C' }} {{ row.atoms.map((n) => n + 1).join(', ') }}</td>
                                    <td class="px-2 py-1 text-right font-semibold">{{ ppm(row.calculated, row) }}</td>
                                    <td class="px-2 py-1 text-right">{{ ppm(row.measured, row) }}</td>
                                    <td class="px-3 py-1 text-right">
                                        <span class="rounded px-1" :style="{ background: row.nucleus === '13C' ? missOf(row.off === null ? null : Math.abs(row.off))?.color : undefined }">{{ row.off > 0 ? '+' : '' }}{{ ppm(row.off, row) }}</span>
                                    </td>
                                </tr>
                            </tbody>
                        </table>
                    </div>
                </div>
                <div class="relative min-h-64 border-t border-gray-100 md:border-l md:border-t-0">
                    <GeometryViewer :key="keyOf(current)" class="h-full" :molfile="current.geometry" :lit="lit" @point="pointAtom" />
                    <a :href="`/api/compounds/${compound}/calculations/${keyOf(current)}.sdf`" class="absolute right-1 top-1 rounded border border-gray-300 bg-white px-1.5 py-0.5 text-xs text-gray-700 hover:border-teal-600" download>Download SDF</a>
                </div>
            </div>
        </template>
    </section>
</template>

<script setup>
/** Calculations by Nutmeg: submit one, follow it, and compare its results with the measured shifts. */
import { computed, onBeforeUnmount, onMounted, ref } from 'vue';
import GeometryViewer from './GeometryViewer.vue';
import InfoTip from './InfoTip.vue';
import { loadCalculations, submitCalculation } from './api.js';
import { meanOff, solventFor } from './calculations.js';
import { COLORS, missOf } from './origins.js';
import { isotopes } from './spectra.js';

const props = defineProps({
    compound: { type: String, required: true },
    /** The server's answer to /calculations. */
    found: { type: Object, required: true },
    /** The one that is open, of found.calculations. */
    current: { type: Object, default: null },
    /** From calculatedRows. */
    rows: { type: Array, required: true },
    /** The names of the solvents that were measured in, the most important first. */
    measured: { type: Array, required: true },
    sameSolvent: { type: Boolean, default: true },
    /** What is lit up: { key, atoms, signals }. */
    focus: { type: Object, default: null },
});
const emit = defineEmits(['loaded', 'choose', 'point', 'keep']);

const AGAIN = 30_000; // ms between two looks at a job
const solvent = ref(solventFor(props.found.solvents, props.measured));
const method = ref(Object.keys(props.found.methods)[0]);
const busy = ref(false);
const error = ref('');

const keyOf = ({ solvent: s, method: m }) => `${s}-${m}`;
const same = computed(() => props.found.calculations.find((c) => keyOf(c) === `${solvent.value}-${method.value}` && c.status !== 'failed' && !c.outdated));
const means = computed(() => ['1H', '13C'].map((nucleus) => ({ nucleus, off: meanOff(props.rows, nucleus) })).filter(({ off }) => off !== null));
const isLit = (row) => props.focus?.key === row.key || Boolean(props.focus?.key.startsWith('atom') && props.focus.atoms.some((n) => row.atoms.includes(n)));
const lit = computed(() => props.rows.filter(isLit).flatMap((row) => row.members));
const ppm = (value, { nucleus }) => (value === null ? '–' : value.toFixed(nucleus === '1H' ? 2 : 1));
const when = (time) => new Date(time).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' });

const pointAtom = (n) => emit('point', props.rows.find((row) => row.members.includes(n)) ?? null);

async function submit() {
    busy.value = true;
    error.value = '';
    const wanted = { solvent: solvent.value, method: method.value };
    try {
        emit('loaded', await submitCalculation(props.compound, wanted));
        emit('choose', keyOf(wanted));
    } catch (e) {
        error.value = e.message;
    } finally {
        busy.value = false;
    }
}

let timer = 0;
let asking = false;
async function look() {
    if (asking || document.hidden || busy.value || !props.found.calculations.some((c) => c.status === 'submitted')) {
        return;
    }
    asking = true;
    try {
        emit('loaded', await loadCalculations(props.compound));
    } catch {
        // the next look may work
    } finally {
        asking = false;
    }
}
onMounted(() => (timer = window.setInterval(look, AGAIN)));
onBeforeUnmount(() => window.clearInterval(timer));
</script>
