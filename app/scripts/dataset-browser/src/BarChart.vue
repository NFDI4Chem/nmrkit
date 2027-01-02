<template>
    <figure class="min-w-0">
        <figcaption class="mb-2 text-sm font-semibold text-gray-900">{{ title }}</figcaption>
        <ul v-if="series.length > 1" class="mb-2 flex flex-wrap gap-x-4 text-xs text-gray-600">
            <li v-for="each in series" :key="each.name"><i class="mr-1.5 inline-block h-2.5 w-2.5 rounded-sm" :style="{ background: each.color }"></i>{{ each.name }}</li>
        </ul>
        <dl class="grid items-center gap-x-2 text-xs tabular-nums" :class="wide ? 'gap-y-0.5' : 'grid-cols-[auto_minmax(0,1fr)] gap-y-2'">
            <template v-for="row in rows" :key="row.name">
                <dt class="text-gray-700" :class="{ 'mt-1.5': wide }">{{ row.name }}</dt>
                <dd class="space-y-0.5">
                    <div v-for="(bar, i) in row.bars" :key="i" class="relative h-3.5" :title="said(row, bar, i)">
                        <template v-if="bar">
                            <span class="absolute inset-y-0.5 left-0 rounded-r" :style="{ width: at(bar.value), background: bar.color ?? series[i].color }"></span>
                            <span v-if="bar.low != null" class="absolute top-1/2 h-px bg-gray-800" :style="{ left: at(bar.low), width: at(bar.high - bar.low) }"><i class="tick left-0"></i><i class="tick right-0"></i></span>
                            <span class="absolute inset-y-0 pl-1.5 leading-[0.875rem] text-gray-900" :style="{ left: at(bar.high ?? bar.value) }"><span class="sr-only">{{ series[i].name }}: </span>{{ text(bar.value) }}</span>
                        </template>
                    </div>
                </dd>
            </template>
        </dl>
    </figure>
</template>

<script setup>
/** Horizontal bars, one or more for each row, with 95% intervals where they are known. */
import { computed } from 'vue';

const props = defineProps({
    title: { type: String, required: true },
    /** What the bars of each row stand for, in their order: { name, color }. */
    series: { type: Array, required: true },
    /** Each { name, bars: [{ value, low, high, color }] }; a bar may be null. */
    rows: { type: Array, required: true },
    text: { type: Function, required: true },
    /** Names above their bars, for long ones. */
    wide: { type: Boolean, default: false },
});

const most = computed(() => Math.max(...props.rows.flatMap(({ bars }) => bars.filter(Boolean).map((bar) => bar.high ?? bar.value))));
const at = (value) => `${(80 * value) / most.value}%`; // the rest is for the numbers
const said = (row, bar, i) => (bar ? `${row.name}, ${props.series[i].name}: ${props.text(bar.value)}${bar.low == null ? '' : ` (${props.text(bar.low)} to ${props.text(bar.high)})`}` : undefined);
</script>

<style scoped>
.tick {
    @apply absolute -top-1 h-2 w-px bg-gray-800;
}
</style>
