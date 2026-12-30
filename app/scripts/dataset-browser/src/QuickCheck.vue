<template>
    <section class="overflow-auto px-3 py-2 text-sm" aria-label="Quick check">
        <div class="float-right flex h-4 items-center gap-2">
            <InfoTip about="the quick check">A program compares the observed 1D signals with predicted shifts. It flags possible errors. It does not prove a structure.</InfoTip>
            <a :href="`/api/compounds/${id}/quickcheck.html`" class="text-xs font-semibold text-teal-700 hover:underline" target="_blank" rel="noopener">Full report ↗</a>
        </div>
        <div v-for="sample in check.samples" :key="sample.sample" class="mb-3">
            <h4 class="font-mono text-xs font-semibold">{{ sample.sample }}</h4>
            <p v-for="note in sample.notes" :key="note" class="text-xs text-gray-600">{{ note }}</p>
            <p v-if="!sample.results.length && !sample.notes.length" class="text-xs text-gray-600">No comparable data</p>
            <div v-for="result in sample.results" :key="result.nucleus" class="mt-1 grid grid-cols-[6.5rem_minmax(0,1fr)] gap-x-3">
                <div><b>{{ isotopes(result.nucleus) }}</b> <Verdict :verdict="result.verdict" /><span class="block text-xs text-gray-500">{{ solventOf(result.solvent) }}</span></div>
                <div class="text-xs text-gray-700">
                    <p class="first-letter:uppercase">{{ result.reason }}{{ result.mean_deviation === null ? '' : `, mean deviation ${result.mean_deviation} ppm` }}</p>
                    <p v-if="result.moved" title="The solvent signal was not at its reference shift">Shift reference corrected by {{ result.moved }} ppm</p>
                    <p v-if="result.unexplained.length">
                        Unexplained:
                        <button
                            v-for="(shift, index) in result.unexplained"
                            :key="index"
                            type="button"
                            class="mr-1 rounded border border-gray-300 px-1 tabular-nums hover:border-teal-600"
                            title="Mark it in the spectrum"
                            @pointerenter="$emit('point', markOf(sample.sample, result.nucleus, shift))"
                            @pointerleave="$emit('point', null)"
                            @click="$emit('keep', markOf(sample.sample, result.nucleus, shift))"
                        >
                            {{ shift.toFixed(result.nucleus === '1H' ? 2 : 1) }}
                        </button>
                    </p>
                </div>
            </div>
        </div>
    </section>
</template>

<script setup>
import InfoTip from './InfoTip.vue';
import Verdict from './Verdict.vue';
import { solventOf } from './solvents.js';
import { isotopes } from './spectra.js';

defineProps({
    id: { type: String, required: true },
    /** From the server: { verdict, samples }. */
    check: { type: Object, required: true },
});
defineEmits(['point', 'keep']);

const markOf = (sample, nucleus, shift) => ({
    key: `unexplained ${sample} ${nucleus} ${shift}`,
    atoms: [],
    signals: [{ sample, nucleus, shift, atoms: [], origin: 'unexplained', status: 'good' }],
});
</script>
