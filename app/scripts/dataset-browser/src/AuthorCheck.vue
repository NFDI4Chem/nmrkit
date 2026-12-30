<template>
    <div class="rounded-lg border border-gray-200" role="group" aria-label="Check of the authors' assignments">
        <div class="flex flex-wrap items-center gap-2 px-3 py-2">
            <h5 class="font-semibold">Authors' assignments</h5>
            <Verdict :verdict="VERDICTS[check.result]" />
        </div>
        <ul v-if="remarks.length" class="space-y-1 px-3 pb-2 text-xs">
            <li v-for="remark in remarks" :key="remark.key" class="cursor-pointer rounded px-2 py-1" :class="remark.swap ? 'bg-red-50 text-red-900' : 'bg-amber-50 text-amber-900'" @pointerenter="$emit('point', remark)" @pointerleave="$emit('point', null)" @click="$emit('keep', remark)">{{ remark.text }}</li>
        </ul>
        <div v-if="doubtful.length" class="overflow-x-auto" @pointerleave="$emit('point', null)">
            <table class="w-full text-xs tabular-nums">
                <thead class="bg-gray-50 text-gray-600">
                    <tr>
                        <th scope="col" class="px-3 py-1 text-left font-semibold">Atoms</th>
                        <th scope="col" class="px-2 py-1 text-right font-semibold">δ obs. (ppm)</th>
                        <th scope="col" class="px-2 py-1 text-right font-semibold">δ pred. (ppm)</th>
                        <th scope="col" class="px-2 py-1 text-right font-semibold">Δδ</th>
                        <th scope="col" class="px-3 py-1 text-left font-semibold">Result</th>
                    </tr>
                </thead>
                <tbody>
                    <tr v-for="row in doubtful" :key="row.key" class="cursor-pointer border-t border-gray-100 hover:bg-teal-50" @pointerenter="$emit('point', row)" @click="$emit('keep', row)">
                        <td class="px-3 py-1">{{ nameOf(row.nucleus, row.atoms) }}</td>
                        <td class="px-2 py-1 text-right">{{ ppm(row.shift, row.nucleus) }}</td>
                        <td class="px-2 py-1 text-right">{{ ppm(row.predicted, row.nucleus) }}</td>
                        <td class="px-2 py-1 text-right">{{ row.predicted === null ? '–' : ppm(row.shift - row.predicted, row.nucleus) }}</td>
                        <td class="px-3 py-1">{{ row.status === 'fail' ? 'mismatch' : 'borderline' }}</td>
                    </tr>
                </tbody>
            </table>
        </div>
    </div>
</template>

<script setup>
/** What the check says about the peaks that the authors assigned: possible exchanges, other faults, and the shifts that are off. */
import { computed } from 'vue';
import Verdict from './Verdict.vue';
import { remarksOf } from './authorCheck.js';
import { isotopes } from './spectra.js';

const props = defineProps({
    /** From the server: { result, rows, swaps, issues, offset }. */
    check: { type: Object, required: true },
    sample: { type: String, required: true },
});
defineEmits(['point', 'keep']);

const VERDICTS = { consistent: 'fits', review: 'look at it', inconsistent: 'does not fit', not_assessable: 'cannot tell' };
const ppm = (shift, nucleus) => shift?.toFixed(nucleus === '1H' ? 2 : 1) ?? '–';
const nameOf = (nucleus, atoms) => `${isotopes(nucleus)} ${atoms.map((n) => n + 1).join(', ')}`;
const signalOf = (row) => ({ ...row, sample: props.sample, origin: 'author' });
const doubtful = computed(() => props.check.rows.filter((r) => ['review', 'fail'].includes(r.status)).map((row) => ({ ...row, key: `author ${props.sample} ${row.nucleus} ${row.atoms} ${row.shift}`, signals: [signalOf(row)] })));
const remarks = computed(() =>
    remarksOf(props.check).map((remark, i) => ({
        ...remark,
        key: `remark ${props.sample} ${i}`,
        signals: props.check.rows.filter((r) => r.nucleus === remark.nucleus && r.atoms.some((n) => remark.atoms.includes(n))).map(signalOf),
    })),
);
</script>
