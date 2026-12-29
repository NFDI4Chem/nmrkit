<template>
    <div>
        <p class="text-sm text-gray-600">Median {{ Math.round(median(found.weights)) }} g/mol, from {{ Math.round(Math.min(...found.weights)) }} to {{ Math.round(Math.max(...found.weights)) }}</p>
        <div class="mt-3 flex gap-0.5" role="img" :aria-label="`Compounds by molecular weight. ${found.steps.filter((s) => s.count).map(describe).join('; ')}`">
            <div v-for="step in found.steps" :key="step.from" class="min-w-0 max-w-16 flex-1" :title="describe(step)">
                <div class="flex h-40 flex-col justify-end border-b border-gray-400 hover:bg-gray-100">
                    <span v-if="step.count" class="text-center text-xs tabular-nums text-gray-700">{{ step.count }}</span>
                    <span class="flex flex-col-reverse gap-0.5 overflow-hidden rounded-t" :style="{ height: `${(85 * step.count) / highest}%` }">
                        <span v-for="r in step.results" :key="r.key" class="min-h-[3px]" :style="{ flex: r.count, background: RESULTS[r.key].color }"></span>
                    </span>
                </div>
                <span class="block text-xs tabular-nums text-gray-600">{{ step.from % 40 ? '&nbsp;' : step.from }}</span>
            </div>
        </div>
        <div class="mt-1 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-gray-600">
            <span>Molecular weight in g/mol, in steps of 20</span>
            <span v-for="{ key } in countResults(runs)" :key="key"><span class="mr-1.5 inline-block h-2.5 w-2.5 rounded-sm" :style="{ background: RESULTS[key].color }" aria-hidden="true"></span>{{ RESULTS[key].label }}</span>
        </div>
    </div>
</template>

<script setup>
/** How heavy the compounds of the runs are, and how the runs ended. */
import { computed } from 'vue';
import { byWeight, countResults, median, RESULTS } from './ailsa.js';

const props = defineProps({
    runs: { type: Array, required: true },
});

const found = computed(() => byWeight(props.runs));
const highest = computed(() => Math.max(...found.value.steps.map((s) => s.count)));
const describe = ({ from, to, results }) => `${from} to ${to} g/mol: ${results.map((r) => `${r.count} ${RESULTS[r.key].label.toLowerCase()}`).join(', ') || 'none'}`;
</script>
