<template>
    <div class="grid gap-3 lg:grid-cols-[22rem_minmax(0,1fr)]">
        <figure class="self-start rounded-lg border border-gray-200 bg-white p-1 lg:sticky lg:top-0">
            <AtomDrawing :structure="structure" :signals="signals" :discs="discs" :focus="focus" :width="340" :height="260" @point="$emit('point', $event)" @keep="$emit('keep', $event)" />
            <figcaption v-if="legend.length" class="flex flex-wrap gap-x-3 px-2 pb-1 text-xs text-gray-600">
                <span v-for="{ name, color } in legend" :key="name" class="flex items-center gap-1"><span class="h-2.5 w-2.5 rounded-full" :style="{ background: `${color}73` }"></span>{{ name }}</span>
            </figcaption>
        </figure>
        <div class="max-h-96 min-w-0 overflow-auto rounded-lg border border-gray-200" tabindex="0" role="region" aria-label="Shift comparison" @pointerleave="$emit('point', null)">
            <table class="w-full text-xs tabular-nums">
                <thead class="sticky top-0 z-10 bg-gray-50 text-gray-600">
                    <tr>
                        <th scope="col" class="px-3 py-1.5 text-left font-semibold">Atoms</th>
                        <th scope="col" class="px-2 py-1.5 text-right font-semibold">δ obs. (ppm)</th>
                        <th scope="col" class="px-2 py-1.5 text-right font-semibold">δ pred. (ppm)</th>
                        <th scope="col" class="px-2 py-1.5 text-right font-semibold">|Δδ|</th>
                        <th scope="col" class="px-2 py-1.5 text-left font-semibold">Result</th>
                        <th scope="col" class="px-2 py-1.5 text-right font-semibold" title="How many bonds around the atom match known surroundings (0 to 6). The more, the more reliable the prediction.">Spheres</th>
                        <th scope="col" class="px-3 py-1.5 text-left font-semibold">HOSE code</th>
                    </tr>
                </thead>
                <tbody v-for="{ nucleus, rows } in groups" :key="nucleus">
                    <tr class="border-t border-gray-200 bg-gray-50"><th colspan="7" scope="rowgroup" class="px-3 py-1 text-left font-semibold">{{ isotopes(nucleus) }}</th></tr>
                    <tr v-for="row in rows" :key="row.key" class="cursor-pointer border-t border-gray-100 hover:bg-teal-50" :class="{ 'bg-teal-50': isLit(row) }" @pointerenter="$emit('point', row)" @click="$emit('keep', row)">
                        <td class="px-3 py-1">{{ row.name }}</td>
                        <td class="px-2 py-1 text-right">{{ ppm(row.observed, nucleus) }}</td>
                        <td class="px-2 py-1 text-right" :title="row.about">{{ ppm(row.predicted, nucleus) }}</td>
                        <td class="px-2 py-1 text-right">{{ ppm(row.off, nucleus) }}</td>
                        <td class="whitespace-nowrap px-2 py-1"><span class="mr-1 inline-block h-2 w-2 rounded-full" :style="{ background: MATCHES[row.match].color }"></span>{{ MATCHES[row.match].name }}</td>
                        <td class="px-2 py-1 text-right">{{ row.spheres ?? '–' }}</td>
                        <td class="max-w-48 truncate px-3 py-1 font-mono text-gray-600" :title="row.hose">{{ row.hose || '–' }}</td>
                    </tr>
                </tbody>
            </table>
        </div>
    </div>
</template>

<script setup>
/** Every signal of one sample beside its prediction, and the atoms that do not match in the structure, as nmrXiv shows them. */
import { computed } from 'vue';
import AtomDrawing from './AtomDrawing.vue';
import { discsOf, MATCHES } from './checkPlot.js';
import { isotopes } from './spectra.js';

const props = defineProps({
    structure: { type: String, required: true },
    signals: { type: Array, required: true },
    focus: { type: Object, default: null },
});
defineEmits(['point', 'keep']);

const discs = computed(() => discsOf(props.signals));
const legend = computed(() => ['borderline', 'mismatch', 'missing'].filter((match) => props.signals.some((s) => s.match === match)).map((match) => MATCHES[match]));
const ppm = (shift, nucleus) => shift?.toFixed(nucleus === '1H' ? 2 : 1) ?? '–';
const groups = computed(() =>
    ['13C', '1H']
        .map((nucleus) => ({
            nucleus,
            rows: props.signals
                .filter((s) => s.nucleus === nucleus)
                .map((s) => ({
                    ...s,
                    key: `match ${s.sample} ${nucleus} ${s.atoms}`,
                    signals: [s],
                    name: `${nucleus === '1H' ? 'H on' : 'C'} ${s.atoms.map((n) => n + 1).join(', ')}`,
                    observed: s.shift === null ? null : s.shift + (s.moved ?? 0),
                    about: [
                        ['Table', s.table],
                        ['CSP5', s.csp5],
                    ]
                        .filter(([, shift]) => shift != null)
                        .map(([name, shift]) => `${name} ${ppm(shift, nucleus)}`)
                        .concat(s.low != null && s.high != null && s.low < s.high ? `expected ${ppm(s.low, nucleus)} to ${ppm(s.high, nucleus)}` : [])
                        .join(', '),
                })),
        }))
        .filter(({ rows }) => rows.length),
);
const isLit = (row) => props.focus?.signals.some((s) => s.sample === row.sample && s.nucleus === row.nucleus && String(s.atoms) === String(row.atoms));
</script>
