<template>
    <section class="flex min-h-0 flex-col" aria-label="Assign peaks">
        <div class="flex flex-wrap items-center gap-2 px-3 py-1.5">
            <select class="field !mt-0 !w-auto !py-0.5" aria-label="Spectrum" :value="spectra.indexOf(spectrum)" @change="$emit('choose', spectra[$event.target.value])">
                <option v-for="(s, index) in spectra" :key="`${s.sample} ${s.key}`" :value="index">{{ severalSamples ? `${s.sample} ` : '' }}{{ isotopes(s.title) }} {{ s.label }}</option>
            </select>
            <InfoTip about="assigning peaks">
                <p>Choose a peak in the table or click it in the spectrum. Then click its atoms in the structure.</p>
                <p>A click takes all equivalent atoms. Hold Shift to take one alone.</p>
                <p>✓ confirms an automatic assignment, and ✕ says it is wrong. On your own, ✕ removes it.</p>
            </InfoTip>
            <button v-if="bulk && unconfirmed.length > 1" type="button" class="chip !py-0.5" @click="work.confirmAll()">Confirm all {{ unconfirmed.length }} automatic</button>
            <span v-if="lost" class="text-xs text-amber-800" title="They are kept, but not shown">{{ lost }} for an earlier structure</span>
            <span class="ml-auto text-xs" :class="error ? 'text-red-700' : 'text-gray-500'" role="status">{{ error || (saving ? 'Saving…' : mine ? 'Saved' : '') }}</span>
        </div>
        <p v-if="!rows.length" class="border-t border-gray-100 px-3 py-4 text-sm text-gray-600">{{ spectrum ? 'Click a peak in the spectrum.' : 'Loading…' }}</p>
        <div v-else ref="box" class="min-h-0 flex-1 overflow-auto" @pointerleave="$emit('point', null)">
            <table class="w-full text-sm tabular-nums">
                <thead class="sticky top-0 z-10 bg-gray-50 text-left text-xs text-gray-600">
                    <tr>
                        <th scope="col" class="px-3 py-1 font-semibold">ppm</th>
                        <th scope="col" class="w-full px-2 py-1 font-semibold">Atoms</th>
                        <th scope="col" class="px-3 py-1"><span class="sr-only">Change</span></th>
                    </tr>
                </thead>
                <tbody>
                    <tr
                        v-for="row in rows"
                        :key="row.shift"
                        class="h-8 cursor-pointer border-t border-gray-100"
                        :class="{ 'bg-teal-50': row === active }"
                        :aria-selected="row === active"
                        @pointerenter="$emit('point', row === active ? null : work.focusOf(row))"
                        @click="choose(row)"
                    >
                        <td class="px-3">{{ row.shift.toFixed(spectrum.nuclei === '1H' ? 2 : 1) }}</td>
                        <td class="px-2">
                            <span v-if="row.mine?.atoms.length" class="font-semibold" :style="{ color: COLORS.user }">{{ names(row.mine.atoms) }}</span>
                            <span v-else-if="row.mine" class="text-gray-500"><s>{{ names(row.automatic) }}</s> wrong</span>
                            <span v-else-if="row.automatic.length" :style="{ color: COLORS['quick check'] }">{{ names(row.automatic) }} <span class="text-xs">automatic</span></span>
                            <span v-if="row === active && !row.mine?.atoms.length" class="ml-1 text-xs text-teal-700">Click its atoms in the structure</span>
                            <span v-for="other in othersAt(row)" :key="other.person" class="ml-2 text-xs text-gray-600">{{ other.person }}: {{ other.atoms.length ? names(other.atoms) : 'wrong' }}</span>
                        </td>
                        <td class="whitespace-nowrap px-3 text-right" @click.stop>
                            <button v-if="!row.mine && row.automatic.length" type="button" class="act" title="Confirm" :aria-label="`Confirm the assignment at ${row.shift.toFixed(2)} ppm`" @click="work.confirm(row)">✓</button>
                            <button v-if="!row.mine && row.automatic.length" type="button" class="act" title="This is wrong" :aria-label="`Reject the assignment at ${row.shift.toFixed(2)} ppm`" @click="work.reject(row)">✕</button>
                            <button v-if="row.mine" type="button" class="act" title="Remove" :aria-label="`Remove your assignment at ${row.shift.toFixed(2)} ppm`" @click="work.remove(row)">✕</button>
                        </td>
                    </tr>
                </tbody>
            </table>
        </div>
    </section>
</template>

<script setup>
/** The peaks of one spectrum, to assign to atoms. */
import { computed, nextTick, ref, watch } from 'vue';
import InfoTip from './InfoTip.vue';
import { COLORS } from './origins.js';
import { isotopes } from './spectra.js';
import { SAME_PEAK } from './users.js';

const props = defineProps({
    /** From useAssigning. */
    work: { type: Object, required: true },
    /** Whether all automatic assignments can be confirmed at once. Not where several people check the same compounds. */
    bulk: { type: Boolean, default: false },
});
const emit = defineEmits(['point', 'choose']);

const { spectra, spectrum, rows, others, lost, active, unconfirmed, error, saving } = props.work;
const box = ref(null);
const mine = computed(() => rows.value.some((row) => row.mine));
const severalSamples = computed(() => new Set(spectra.value.map((s) => s.sample)).size > 1);
const names = (atoms) => `${spectrum.value.nuclei === '1H' ? 'H on' : 'C'} ${atoms.map((n) => n + 1).join(', ')}`;
const othersAt = ({ shift }) =>
    others.value.flatMap(({ person, assignments }) =>
        assignments.filter((a) => a.nucleus === spectrum.value.nuclei && Math.abs(a.shift - shift) <= SAME_PEAK[a.nucleus]).map(({ atoms }) => ({ person, atoms })),
    );

function choose(row) {
    props.work.activate(row);
    emit('point', null);
}

// A peak chosen in the spectrum brings its row into view.
watch(active, async (row) => {
    if (row) {
        await nextTick();
        box.value?.querySelector('[aria-selected=true]')?.scrollIntoView({ block: 'nearest' });
    }
});
</script>
