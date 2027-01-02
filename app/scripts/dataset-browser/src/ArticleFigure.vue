<template>
    <div v-if="name === 'workflow'" class="grid gap-3 text-sm md:grid-cols-[8rem_minmax(0,1fr)_11rem] md:items-stretch">
        <div class="box flex flex-col justify-center border-gray-300"><b>Structure</b><span class="text-gray-600">and the solvent</span></div>
        <div class="space-y-3">
            <ol class="box grid gap-3 border-violet-300 bg-violet-50/50 sm:grid-cols-3">
                <li><b>Conformers</b><span class="block text-gray-600">Ten are made, the five lowest in energy are used</span></li>
                <li><b>Neural network</b><span class="block text-gray-600">Predicts every atom in each conformer</span></li>
                <li><b>Average</b><span class="block text-gray-600">By Boltzmann weights, and over equivalent atoms</span></li>
            </ol>
            <ol class="box grid gap-3 border-teal-300 bg-teal-50/50 sm:grid-cols-3">
                <li><b>HOSE code</b><span class="block text-gray-600">Describes each atom, with up to six spheres</span></li>
                <li><b>Lookup table</b><span class="block text-gray-600">Finds the longest code that is known</span></li>
                <li><b>Median</b><span class="block text-gray-600">Of the shifts of all compounds with this code</span></li>
            </ol>
        </div>
        <div class="box flex flex-col justify-center gap-2 border-gray-300">
            <span><b>Shift and ±</b><span class="block text-gray-600">From the network</span></span>
            <span><b>Second value</b><span class="block text-gray-600">From the table. Values far apart are marked <span class="whitespace-nowrap rounded bg-red-100 px-1 text-xs text-red-800">differ</span></span></span>
        </div>
    </div>

    <ExampleFigure v-else-if="name === 'spheres'" :ranges="table?.example" />

    <p v-else-if="LIVE.includes(name) && !table" class="p-6 text-center text-sm text-gray-500" role="status">{{ waiting ? 'Loading…' : 'The figures of the lookup table could not be loaded.' }}</p>

    <div v-else-if="name === 'sources'" class="overflow-x-auto">
        <table class="block w-full text-right text-xs tabular-nums sm:table sm:text-sm">
            <thead class="block text-xs text-gray-600 sm:table-header-group"><tr class="grid grid-cols-3 sm:table-row"><th scope="col" class="col-span-3 py-1.5 text-left sm:table-cell">Source</th><th scope="col" class="sm:px-2">Constitutions</th><th scope="col" class="sm:px-2">¹³C shifts</th><th scope="col" class="sm:px-2">¹H shifts</th><th scope="col" class="hidden pl-2 text-left sm:table-cell">Licence</th></tr></thead>
            <tbody class="block sm:table-row-group">
                <tr v-for="s in table.sources.filter((each) => SOURCES[each.origin])" :key="s.origin" class="grid grid-cols-3 border-t border-gray-100 align-top sm:table-row">
                    <th scope="row" class="col-span-3 pt-1.5 text-left font-semibold sm:table-cell sm:pb-1.5">{{ SOURCES[s.origin].name }} <span class="rounded px-1.5 text-xs font-semibold text-gray-900" :class="SOURCES[s.origin].kind === 'measured' ? 'bg-teal-100' : 'bg-amber-100'">{{ SOURCES[s.origin].kind }}</span><span class="block text-xs font-normal text-gray-600 sm:hidden">{{ SOURCES[s.origin].licence }}</span></th>
                    <td class="py-1.5 sm:px-2">{{ count(s.constitutions) }}</td><td class="py-1.5 sm:px-2">{{ count(s['13C']) }}</td><td class="py-1.5 sm:px-2">{{ count(s['1H']) }}</td>
                    <td class="hidden py-1.5 pl-2 text-left text-gray-700 sm:table-cell">{{ SOURCES[s.origin].licence }}</td>
                </tr>
            </tbody>
        </table>
    </div>

    <div v-else-if="name === 'table_steps'" class="space-y-5">
        <div class="flex flex-wrap gap-1.5" role="group" aria-label="Tested on">
            <button v-for="[id, label] in TESTS" :key="id" type="button" class="chip" :class="{ 'chip-on': test === id }" :aria-pressed="test === id" @click="test = id">{{ label }}</button>
        </div>
        <div class="grid gap-x-8 gap-y-5 md:grid-cols-2">
            <BarChart v-for="n in NUCLEI" :key="n" wide :title="`${isotopes(n)}, mean error (ppm), ${count(tested(n, 'cumulative')?.signals)} signals`" :series="[TABLE]" :rows="STEPS.filter(([id, , only]) => (!only || only === n) && tested(n, id)).map(([id, label]) => ({ name: label, bars: [{ value: tested(n, id).mean_error }] }))" :text="digits(n)" />
            <BarChart v-for="n in NUCLEI" :key="`${n} spheres`" :title="`${isotopes(n)}, median error (ppm) by number of matching spheres`" :series="[TABLE]" :rows="(tested(n, 'cumulative')?.by_spheres ?? []).map((e) => ({ name: `${e.spheres} (n = ${count(e.signals)})`, bars: [{ value: e.median_error }] }))" :text="digits(n)" />
        </div>
    </div>

    <div v-else-if="name === 'coverage'" class="grid gap-x-8 gap-y-5 md:grid-cols-2">
        <BarChart v-for="n in NUCLEI" :key="n" :title="`${isotopes(n)}, plain codes in thousands`" :series="[{ ...TABLE, name: 'measured shifts' }, { name: n === '13C' ? 'predicted shifts only' : 'calculated shifts only', color: OTHER }]" :rows="table.coverage.filter((e) => e.nucleus === n && e.kind === '2D').map((e) => ({ name: String(e.spheres), bars: [{ value: e.measured }, { value: e.calculated_only + e.predicted_only }] }))" :text="thousands" />
    </div>

    <div v-else-if="name === 'multiplets'" class="overflow-x-auto">
        <p class="mb-1 text-sm font-semibold">¹H of the CH beside the acid group: reported patterns</p>
        <table class="w-full text-left text-sm tabular-nums">
            <thead class="text-xs text-gray-600"><tr><th scope="col" class="py-1.5 pr-3">Spheres</th><th scope="col" class="pr-3">Most frequent</th><th scope="col" class="pr-3">Second</th><th scope="col" class="pr-3">Third</th><th scope="col" class="text-right">Compounds</th></tr></thead>
            <tbody>
                <tr v-for="e in table.multiplets?.example" :key="e.spheres" class="border-t border-gray-100 align-top">
                    <th scope="row" class="py-1.5 pr-3 font-normal">{{ e.spheres }}</th>
                    <td v-for="i in 3" :key="i" class="py-1.5 pr-3"><template v-if="e.patterns[i - 1]"><b>{{ e.patterns[i - 1][0] }}</b> {{ Math.round(100 * Math.min(1, e.patterns[i - 1][1] / e.compounds)) }}%<span v-if="e.patterns[i - 1].length > 2" class="block whitespace-nowrap text-xs text-gray-600">J = {{ e.patterns[i - 1].slice(2).map((j) => j.toFixed(1)).join(', ') }} Hz</span></template><template v-else>–</template></td>
                    <td class="py-1.5 text-right">{{ count(e.compounds) }}</td>
                </tr>
            </tbody>
        </table>
    </div>

    <div v-else-if="name === 'agreement' || name === 'similarity'" class="grid gap-x-8 gap-y-5 md:grid-cols-2">
        <BarChart v-for="n in NUCLEI" :key="n" :title="`${isotopes(n)}, mean list error (ppm) by ${name === 'agreement' ? 'matching spheres' : 'similarity'}`" :series="[NETWORK, TABLE]" :rows="(name === 'agreement' ? AGREEMENT : SIMILARITY)[n].map((e) => ({ name: e.name, bars: [barOf(e.network), barOf(e.table)] }))" :text="three" />
    </div>

    <div v-else-if="name === 'benchmark'" class="grid gap-x-8 gap-y-5 md:grid-cols-2">
        <BarChart v-for="n in NUCLEI" :key="n" wide :title="`${isotopes(n)}, mean list error (ppm)`" :series="[{ ...NETWORK, name: 'Mean' }]" :rows="BENCHMARK[n].map(([label, ...value]) => ({ name: label, bars: [{ ...barOf(value), color: label === 'Lookup table' ? TABLE.color : NETWORK.color }] }))" :text="three" />
    </div>

    <div v-else-if="name === 'training'" class="grid gap-x-8 gap-y-5 md:grid-cols-2">
        <BarChart v-for="(rows, label) in TRAINING" :key="label" wide :title="label" :series="[NETWORK]" :rows="rows.map(([of, value], i) => ({ name: of, bars: [{ value, color: i ? NETWORK.color : '#6b7280' }] }))" :text="digits('1H')" />
    </div>

    <BarChart v-else-if="name === 'far_off'" title="Share of ¹³C signals more than 3 ppm off" :series="[NETWORK]" :rows="FAR_OFF.map(([of, value]) => ({ name: of, bars: [{ value, color: of === 'all carbons' ? '#6b7280' : NETWORK.color }] }))" :text="percent" />

    <div v-else-if="name === 'causes'" class="space-y-3 text-sm">
        <ul class="flex flex-wrap gap-x-4 text-xs text-gray-600"><li v-for="[of, color] in KINDS" :key="of"><i class="mr-1.5 inline-block h-2.5 w-2.5 rounded-sm" :style="{ background: color }"></i>{{ of }}</li></ul>
        <div v-for="[of, n, shares] in CAUSES" :key="of">
            <p class="text-xs text-gray-700">{{ of }} (n = {{ count(n) }})</p>
            <div class="mt-0.5 flex gap-0.5">
                <div v-for="(share, i) in shares" :key="i" class="h-6 overflow-hidden rounded-sm text-center text-xs font-semibold leading-6" :style="{ width: `${share}%`, background: KINDS[i][1], color: KINDS[i][2] }" :title="`${KINDS[i][0]}: ${share}%`"><template v-if="share >= 5">{{ share }}%</template><span v-else class="sr-only">{{ KINDS[i][0] }}: {{ share }}%</span></div>
            </div>
        </div>
    </div>
</template>

<script setup>
/** A figure of the article on the prediction. What the lookup table holds comes from the server, the results of the experiments from article/results.js. */
import { ref } from 'vue';
import BarChart from './BarChart.vue';
import ExampleFigure from './ExampleFigure.vue';
import { AGREEMENT, BENCHMARK, CAUSES, FAR_OFF, SIMILARITY, TRAINING } from './article/results.js';
import { isotopes } from './spectra.js';

const props = defineProps({
    name: { type: String, required: true },
    /** What the server tells of the lookup table. */
    table: { type: Object, default: null },
    waiting: { type: Boolean, default: false },
});

const NUCLEI = ['13C', '1H'];
const NETWORK = { name: 'neural network', color: '#8b5cf6' };
const TABLE = { name: 'lookup table', color: '#0d9488' };
const OTHER = '#d97706';
const LIVE = ['sources', 'table_steps', 'coverage', 'multiplets'];
const SOURCES = {
    automatic: { name: 'This dataset, assigned automatically', kind: 'measured', licence: 'Set by each sample' },
    author: { name: 'This dataset, assigned by authors', kind: 'measured', licence: 'Set by each sample' },
    nmrshiftdb2: { name: 'nmrshiftdb2', kind: 'measured', licence: 'nmrshiftdb2 licence' },
    nmrexp: { name: 'NMRexp, peak lists of papers', kind: 'measured', licence: 'CC BY 4.0' },
    dft8k: { name: 'DFT8K', kind: 'calculated', licence: 'MIT' },
    coconut: { name: 'COCONUT, natural products', kind: 'predicted', licence: 'CC BY 4.0' },
};
const TESTS = [['dataset, assigned by authors', 'Assigned by authors'], ['nmrshiftdb2', 'nmrshiftdb2'], ['dataset, matched by program', 'Assigned automatically']];
const STEPS = [['dataset', 'This dataset'], ['measured', 'This dataset, nmrshiftdb2'], ['measured with NMRexp', '+ NMRexp'], ['DFT8K added', '+ DFT8K', '1H'], ['cumulative', '+ COCONUT', '13C']];
const KINDS = [['published list', '#0d9488', '#fff'], ['pairing', '#d97706', '#fff'], ['network', '#8b5cf6', '#fff'], ['unclear', '#d1d5db', '#111827']];

const test = ref(TESTS[0][0]);
const tested = (nucleus, table) => props.table.tests.find((e) => e.tested_on === test.value && e.nucleus === nucleus && e.table === table);
const barOf = (value) => (Array.isArray(value) ? { value: value[0], low: value[1], high: value[2] } : { value });
const count = (n) => (n ? n.toLocaleString('en') : '–');
const thousands = (n) => (n / 1000).toLocaleString('en', { maximumFractionDigits: n < 100_000 ? 1 : 0 });
const percent = (value) => `${(100 * value).toFixed(value < 0.05 ? 1 : 0)}%`;
const three = (value) => value.toPrecision(3);
const digits = (nucleus) => (value) => value.toFixed(nucleus === '1H' ? 3 : 2);
</script>

<style scoped>
.box {
    @apply rounded-lg border p-3;
}
</style>
