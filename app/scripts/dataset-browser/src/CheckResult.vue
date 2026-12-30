<template>
    <div class="min-w-0 rounded-lg border border-gray-200 p-3" role="group" :aria-label="`${result.nucleus} of ${sample}`">
        <div class="flex items-center gap-3">
            <svg v-if="result.score" viewBox="0 0 36 36" class="h-14 w-14 shrink-0" role="img" :aria-label="`Score ${result.score} of 10`">
                <title>Score {{ result.score }} of 10</title>
                <circle cx="18" cy="18" r="15.9155" fill="none" stroke="#e5e7eb" stroke-width="3.5" />
                <circle cx="18" cy="18" r="15.9155" fill="none" stroke-width="3.5" stroke-linecap="round" transform="rotate(-90 18 18)" :stroke="ringOf(result.score)" :stroke-dasharray="`${result.score * 10} 100`" />
                <text x="18" y="19" text-anchor="middle" dominant-baseline="middle" class="fill-gray-900 text-[11px] font-bold">{{ result.score }}<tspan class="fill-gray-500 text-[5px] font-normal">/10</tspan></text>
            </svg>
            <div class="min-w-0 flex-1">
                <div class="flex flex-wrap items-center gap-x-2 gap-y-1">
                    <h5 class="text-base font-bold">{{ isotopes(result.nucleus) }}</h5>
                    <Verdict :verdict="result.verdict" />
                    <span class="ml-auto text-xs text-gray-500">{{ written(solventOf(result.solvent)) }}</span>
                </div>
                <template v-if="shares">
                    <div class="mt-1.5 flex h-1.5 gap-px overflow-hidden rounded-full bg-gray-100" aria-hidden="true"><span v-for="{ key, color, width } in shares.parts" :key="key" :style="{ width, background: color }"></span></div>
                    <p class="mt-1 text-xs text-gray-600">{{ shares.text }}<template v-if="result.mean_deviation !== null">. Mean deviation {{ result.mean_deviation }} ppm</template></p>
                    <p v-if="result.unexplained.length" class="text-xs" :class="isGood ? 'text-gray-600' : 'font-semibold text-amber-800'">{{ result.unexplained.length }} of {{ result.peaks.length }} peaks unexplained</p>
                </template>
            </div>
        </div>
        <p v-if="remark" class="mt-1 text-sm text-gray-700">{{ remark }}</p>
        <dl v-if="result.expected && !shares" class="mt-2 grid grid-cols-3 gap-2">
            <div v-for="{ name, value, of, bad } in numbers" :key="name">
                <dd class="text-lg font-bold leading-tight tabular-nums" :class="bad ? 'text-amber-800' : 'text-gray-900'">{{ value }}<span class="ml-1 text-xs font-normal text-gray-500">{{ of }}</span></dd>
                <dt class="text-xs text-gray-600">{{ name }}</dt>
            </div>
        </dl>
        <svg v-if="plot" class="mt-2 h-28 w-full" role="img" :aria-label="`Observed and predicted ${result.nucleus} shifts`" @pointerleave="$emit('point', null)">
            <g v-for="tick in plot.ticks" :key="tick.ppm">
                <line :x1="`${tick.x}%`" :x2="`${tick.x}%`" y1="0" y2="94" stroke="#e5e7eb" />
                <text :x="`${tick.x}%`" y="108" text-anchor="middle" class="fill-gray-500 text-[11px]">{{ tick.ppm }}</text>
            </g>
            <line v-for="{ shift, x, odd } in plot.observed" :key="shift" :x1="`${x}%`" :x2="`${x}%`" y1="4" y2="36" stroke-width="2" :stroke="odd ? COLORS.unexplained : COLORS['quick check']" />
            <g v-for="{ signal, x, to } in plot.predicted" :key="signal.atoms.join()">
                <line v-if="to !== null" :x1="`${to}%`" :x2="`${x}%`" y1="36" y2="58" :stroke="signal.status === 'far' ? COLORS.unexplained : '#9ca3af'" />
                <line :x1="`${x}%`" :x2="`${x}%`" y1="58" y2="90" stroke-width="2" :stroke="COLORS.predicted" :stroke-dasharray="to === null ? '3 3' : undefined" />
            </g>
            <!-- Wide enough to hit. -->
            <line v-for="{ shift, x } in plot.observed.filter((p) => p.odd)" :key="`at ${shift}`" :x1="`${x}%`" :x2="`${x}%`" y1="0" y2="40" stroke="transparent" stroke-width="9" class="cursor-pointer" @pointerenter="$emit('point', oddMark(shift))" @click="$emit('keep', oddMark(shift))"><title>{{ ppm(shift) }} ppm, unexplained</title></line>
            <line v-for="{ signal, x } in plot.predicted" :key="`at ${signal.atoms.join()}`" :x1="`${x}%`" :x2="`${x}%`" y1="42" y2="94" stroke="transparent" stroke-width="9" class="cursor-pointer" @pointerenter="$emit('point', markOf(signal))" @click="$emit('keep', markOf(signal))"><title>{{ describe(signal) }}</title></line>
        </svg>
        <dl class="space-y-1 text-xs empty:hidden">
            <div v-if="missing.length" class="flex flex-wrap items-baseline gap-1">
                <dt class="font-semibold text-gray-700">Not found:</dt>
                <dd v-for="signal in missing" :key="signal.atoms.join()">
                    <button type="button" class="shift" :title="`Predicted at ${ppm(signal.predicted)} ppm`" @pointerenter="$emit('point', markOf(signal))" @pointerleave="$emit('point', null)" @click="$emit('keep', markOf(signal))">{{ atomsOf(signal) }}</button>
                </dd>
            </div>
            <div v-if="result.unexplained.length" class="flex flex-wrap items-baseline gap-1">
                <dt class="font-semibold text-gray-700">Unexplained:</dt>
                <dd v-for="(shift, index) in result.unexplained" :key="index">
                    <button type="button" class="shift" title="Mark it in the spectrum" @pointerenter="$emit('point', oddMark(shift))" @pointerleave="$emit('point', null)" @click="$emit('keep', oddMark(shift))">{{ ppm(shift) }}</button>
                </dd>
            </div>
            <div v-if="result.moved" title="The solvent signal was not at its reference shift">
                <dt class="inline font-semibold text-gray-700">Shift reference:</dt> <dd class="inline">corrected by {{ result.moved }} ppm</dd>
            </div>
        </dl>
    </div>
</template>

<script setup>
/** What the quick check found in the spectrum of one nucleus: the numbers, both rows of lines, and what does not agree. */
import { computed } from 'vue';
import Verdict from './Verdict.vue';
import { plotOf, remarkOf, sharesOf } from './checkPlot.js';
import { COLORS } from './origins.js';
import { solventOf, written } from './solvents.js';
import { isotopes } from './spectra.js';

const props = defineProps({
    sample: { type: String, required: true },
    result: { type: Object, required: true },
    /** Those that the check looked for in this spectrum. */
    signals: { type: Array, required: true },
});
defineEmits(['point', 'keep']);

const isGood = computed(() => props.result.verdict === 'fits');
const ringOf = (score) => (score >= 8 ? '#16a34a' : score >= 5 ? '#f59e0b' : '#dc2626');
/** Older results have no score. */
const shares = computed(() => (props.result.counts ? sharesOf(props.result.counts) : null));
const remark = computed(() => remarkOf(props.result.reason));
const plot = computed(() => plotOf(props.result, props.signals));
const missing = computed(() => props.signals.filter((s) => s.status === 'not found'));
const numbers = computed(() => {
    const { found, expected, unexplained, peaks, mean_deviation: off } = props.result;

    return [
        { name: 'signals found', value: found, of: `of ${expected}`, bad: !isGood.value && found < expected },
        { name: 'peaks unexplained', value: unexplained.length, of: `of ${peaks.length}`, bad: !isGood.value && unexplained.length > 0 },
        { name: 'mean deviation', value: off ?? '–', of: off === null ? '' : 'ppm', bad: remark.value.includes('mean deviation') },
    ];
});

const ppm = (shift) => shift.toFixed(props.result.nucleus === '1H' ? 2 : 1);
const atomsOf = ({ atoms }) => `${props.result.nucleus === '1H' ? 'H on' : 'C'} ${atoms.map((n) => n + 1).join(', ')}`;
const describe = (signal) => `${atomsOf(signal)}: predicted ${ppm(signal.predicted)} ppm, ${signal.shift === null ? signal.status : `observed ${ppm(signal.shift + props.result.moved)} ppm`}`;
const markOf = (signal) => ({ key: `check ${props.sample} ${signal.nucleus} ${signal.atoms}`, atoms: signal.atoms, signals: [signal] });
const oddMark = (shift) => ({
    key: `unexplained ${props.sample} ${props.result.nucleus} ${shift}`,
    atoms: [],
    signals: [{ sample: props.sample, nucleus: props.result.nucleus, shift, atoms: [], origin: 'unexplained', status: 'good' }],
});
</script>

<style scoped>
.shift {
    @apply rounded border border-gray-300 bg-white px-1 tabular-nums hover:border-teal-600;
}
</style>
