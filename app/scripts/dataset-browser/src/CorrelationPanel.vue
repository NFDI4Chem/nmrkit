<template>
    <section class="flex min-h-0 flex-col" aria-label="Correlations">
        <div class="flex flex-wrap items-center gap-1.5 px-3 py-1.5">
            <button v-for="choice in filters" :key="choice.key" type="button" class="chip !py-0.5" :class="{ 'chip-on': filter === choice.key }" :aria-pressed="filter === choice.key" @click="$emit('update:filter', choice.key)">
                <span v-if="TYPES[choice.key]" :style="{ color: filter === choice.key ? undefined : TYPES[choice.key].color }" aria-hidden="true">{{ TYPES[choice.key].mark }}</span>
                {{ choice.name }} ({{ choice.count }})
            </button>
            <span class="ml-auto text-xs font-semibold" :style="{ color: COLORS[byAilsa ? 'ailsa' : 'quick check'] }">{{ byAilsa ? 'AILSA' : 'Automatic' }}</span>
            <InfoTip about="the correlations">
                <p v-if="byAilsa">These are the correlations that AILSA gave to the structure generator in its last round. It found the structures that meet them all.</p>
                <p v-else>A program picked these 2D peaks and matched them with the assigned shifts. They are not reviewed. Matches over more than 3 bonds are often wrong.</p>
                <p>Ambiguous peaks fit several atoms. They are hollow in the matrix.</p>
                <p v-if="unmatched">Left out, because they fit no assigned shift: {{ unmatched }}.</p>
            </InfoTip>
            <span class="inline-flex overflow-hidden rounded-md border border-gray-300 text-sm" role="group" aria-label="Show as">
                <button v-for="(name, key) in { list: 'List', matrix: 'Matrix' }" :key="key" type="button" class="px-2 py-0.5" :class="as === key ? 'bg-teal-600 text-white' : 'bg-white hover:text-teal-700'" :aria-pressed="as === key" @click="$emit('update:as', key)">{{ name }}</button>
            </span>
        </div>
        <p v-if="!shown.length" class="px-3 py-4 text-sm text-gray-600">{{ empty }}</p>
        <div v-else ref="box" class="min-h-0 flex-1 overflow-auto border-t border-gray-100" @pointerleave="$emit('point', null)">
            <table v-if="as === 'list'" class="w-full text-sm tabular-nums">
                <thead class="sticky top-0 z-10 bg-gray-50 text-left text-xs text-gray-600">
                    <tr>
                        <th scope="col" class="px-3 py-1 font-semibold">Type</th>
                        <th scope="col" class="px-2 py-1 font-semibold">From</th>
                        <th scope="col" class="px-2 py-1 font-semibold">To</th>
                        <th scope="col" class="px-2 py-1 font-semibold">Peak (ppm)</th>
                        <th scope="col" class="px-2 py-1 font-semibold" title="Between the atoms, counted from the hydrogen">Bonds</th>
                        <th scope="col" class="px-3 py-1 font-semibold" title="Who assigned the shifts that the peak was matched with">Shifts by</th>
                    </tr>
                </thead>
                <tbody>
                    <tr
                        v-for="c in shown"
                        :key="c.key"
                        class="cursor-pointer border-t border-gray-100"
                        :class="{ 'bg-teal-50': isLit(c, focus) }"
                        :data-lit="isLit(c, focus) || undefined"
                        @pointerenter="$emit('point', focusOf(c))"
                        @click="$emit('keep', focusOf(c))"
                    >
                        <td class="whitespace-nowrap px-3 py-1 font-semibold" :style="{ color: TYPES[c.type].color }">{{ TYPES[c.type].mark }} {{ c.type }}</td>
                        <td class="px-2 py-1">{{ either(c, ({ from }) => `H on ${numbers(from)}`) }}</td>
                        <td class="px-2 py-1">{{ either(c, ({ to }) => `${c.type === 'COSY' ? 'H on' : 'C'} ${numbers(to)}`) }}</td>
                        <td class="whitespace-nowrap px-2 py-1 text-gray-600">{{ place(c) }}<span v-if="c.peaks.length > 1" class="text-xs"> ×{{ c.peaks.length }}</span></td>
                        <td class="px-2 py-1">
                            <span class="rounded px-1" :class="{ 'bg-amber-100 text-amber-900': c.type !== 'HSQC' && isBeyond(c) }">{{ either(c, ({ bonds }) => bonds ?? 'no path') }}</span>
                        </td>
                        <td class="px-3 py-1 text-xs"><span v-for="(origin, index) in [...c.origins].sort()" :key="origin" :style="{ color: COLORS[origin] }">{{ index ? ', ' : '' }}{{ LABELS[origin] }}</span></td>
                    </tr>
                </tbody>
            </table>
            <table v-else class="border-separate border-spacing-0 text-xs tabular-nums">
                <thead>
                    <tr>
                        <th class="sticky left-0 top-0 z-20 border-b border-r border-gray-200 bg-gray-50 px-2 py-1 text-left font-semibold">C \ H on</th>
                        <th v-for="proton in matrix.protons" :key="String(proton.atoms)" scope="col" class="sticky top-0 z-10 border-b border-gray-200 bg-gray-50 px-1.5 py-1 text-center font-semibold" :class="{ '!bg-teal-100': touches(proton) }">
                            {{ numbers(proton.atoms) }}<span class="block font-normal text-gray-500">{{ proton.shift.toFixed(2) }}</span>
                        </th>
                    </tr>
                </thead>
                <tbody>
                    <tr v-for="carbon in matrix.carbons" :key="String(carbon.atoms)">
                        <th scope="row" class="sticky left-0 z-10 whitespace-nowrap border-b border-r border-gray-200 bg-gray-50 px-2 py-0.5 text-left font-semibold" :class="{ '!bg-teal-100': touches(carbon) }">
                            {{ numbers(carbon.atoms) }} <span class="font-normal text-gray-500">{{ carbon.shift.toFixed(1) }}</span>
                        </th>
                        <td v-for="proton in matrix.protons" :key="String(proton.atoms)" class="border-b border-r border-gray-100 px-1 py-0.5 text-center text-sm leading-none">
                            <button
                                v-for="c in matrix.at(carbon, proton)"
                                :key="c.key"
                                type="button"
                                class="rounded px-0.5"
                                :class="{ 'bg-teal-200': isLit(c, focus) }"
                                :style="{ color: TYPES[c.type].color }"
                                :title="`${c.type} at ${place(c)} ppm${c.pairs.length > 1 ? ', fits several atoms' : ''}`"
                                @pointerenter="$emit('point', focusOf(c))"
                                @click="$emit('keep', focusOf(c))"
                            >
                                {{ c.pairs.length > 1 ? HOLLOW[c.type] : TYPES[c.type].mark }}
                            </button>
                        </td>
                    </tr>
                </tbody>
            </table>
        </div>
    </section>
</template>

<script setup>
/** What the 2D peaks connect, as a list like the AILSA benchmark explorer's or as a matrix like Sherlock's. */
import { computed, nextTick, ref, watch } from 'vue';
import InfoTip from './InfoTip.vue';
import { chosen, FILTERS, focusOf, isBeyond, isLit, matrixOf, TYPES } from './correlations.js';
import { COLORS, LABELS } from './origins.js';

const props = defineProps({
    /** From correlate. */
    found: { type: Object, required: true },
    /** From peakRows. */
    rows: { type: Array, required: true },
    /** Whether the samples have any stored 2D peaks. */
    picked: { type: Boolean, required: true },
    filter: { type: String, required: true },
    as: { type: String, required: true },
    focus: { type: Object, default: null },
    /** Whether AILSA's agents chose them. */
    byAilsa: { type: Boolean, default: false },
});
defineEmits(['point', 'keep', 'update:filter', 'update:as']);

const HOLLOW = { HMBC: '○', COSY: '△', HSQC: '□' };

const box = ref(null);
const filters = computed(() => FILTERS.map((f) => ({ ...f, count: chosen(props.found, f.key).length })).filter((f) => f.key === 'all' || f.count));
const shown = computed(() => chosen(props.found, props.filter));
const matrix = computed(() => matrixOf(shown.value, props.rows));
const empty = computed(() =>
    props.picked ? 'No 2D peak fits the assigned shifts.' : 'No 2D peaks picked yet.',
);
const unmatched = computed(() => {
    const counts = new Map();
    props.found.unmatched.forEach(({ type }) => counts.set(type, (counts.get(type) ?? 0) + 1));

    return [...counts].map(([type, count]) => `${count} ${type}`).join(', ');
});
const lit = computed(() => new Set(props.focus?.atoms ?? []));
const touches = ({ atoms }) => atoms.some((n) => lit.value.has(n));

const numbers = (atoms) => atoms.map((n) => n + 1).join(', ');
const either = ({ pairs }, text) => [...new Set(pairs.map(text))].join(' or ');
const ppm = (value, digits) => value?.toFixed(digits) ?? '–';
const place = ({ type, peaks: [{ at: [x, y] }] }) => `${ppm(x, 2)}, ${ppm(y, type === 'COSY' ? 2 : 1)}`;

// An atom under the pointer brings its rows into view.
watch(
    () => props.focus,
    async (focus) => {
        if (focus?.key.startsWith('atom')) {
            await nextTick();
            box.value?.querySelector('[data-lit]')?.scrollIntoView({ block: 'nearest' });
        }
    },
);
</script>
