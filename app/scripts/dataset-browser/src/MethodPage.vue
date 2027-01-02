<template>
    <main class="min-w-0 flex-1 p-4 pb-16 lg:overflow-y-auto">
        <div class="mx-auto max-w-5xl space-y-4">
            <header class="flex flex-wrap items-end gap-3">
                <div class="min-w-0 flex-1 basis-80">
                    <h2 class="text-xl font-bold">How shifts are predicted</h2>
                    <p class="mt-1 max-w-3xl text-gray-700">
                        Two different methods look at every atom. Neural networks give the shift. The lookup table says what has been measured for atoms like it, as a check.
                    </p>
                </div>
                <a href="#prediction" class="rounded-md bg-teal-600 px-3 py-1.5 text-sm font-semibold text-white hover:bg-teal-700">Predict a structure</a>
            </header>

            <p v-if="failed" role="alert" class="rounded-lg border border-gray-200 bg-white p-4 text-sm text-gray-700">{{ failed }}</p>
            <p v-else-if="about && !about.networks" class="rounded-lg border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">This server has no neural network, so its predictions come from the lookup table alone.</p>

            <section class="card" aria-labelledby="m-way">
                <h3 id="m-way" class="title">From structure to shift</h3>
                <div class="grid gap-3 p-4 md:grid-cols-[10rem_minmax(0,1fr)_12rem] md:items-stretch">
                    <div class="box flex flex-col justify-center border-gray-300"><b>Structure</b><span class="text-gray-600">SMILES or drawing, and the solvent</span></div>
                    <div class="space-y-3">
                        <ol class="box grid gap-3 border-violet-300 bg-violet-50/50 sm:grid-cols-3">
                            <li><b>3D shapes</b><span class="block text-gray-600">Ten conformers are made, the five lowest in energy are used</span></li>
                            <li><b>Neural network</b><span class="block text-gray-600">Predicts every atom in each shape</span></li>
                            <li><b>Average</b><span class="block text-gray-600">By Boltzmann shares at 25 °C, and over equivalent atoms</span></li>
                        </ol>
                        <ol class="box grid gap-3 border-teal-300 bg-teal-50/50 sm:grid-cols-3">
                            <li><b>HOSE code</b><span class="block text-gray-600">Writes down the surroundings of each atom, up to six bonds away</span></li>
                            <li><b>Lookup table</b><span class="block text-gray-600">Finds the longest code that is known</span></li>
                            <li><b>Median</b><span class="block text-gray-600">Of the shifts of all compounds with this code</span></li>
                        </ol>
                    </div>
                    <div class="box flex flex-col justify-center gap-2 border-gray-300">
                        <span><b>Shift and ±</b><span class="block text-gray-600">From the network</span></span>
                        <span><b>Second opinion</b><span class="block text-gray-600">From the table. If the two are far apart, the shift is marked <span class="rounded bg-red-100 px-1 text-xs text-red-800">differ</span></span></span>
                    </div>
                </div>
            </section>

            <section class="card" aria-labelledby="m-example">
                <div class="title flex flex-wrap items-center gap-2">
                    <h3 id="m-example">Example: {{ EXAMPLE.name }} in {{ written(EXAMPLE.solvent) }}</h3>
                    <span role="group" aria-label="Nucleus" class="ml-auto flex overflow-hidden rounded-md border border-gray-300 text-sm font-normal">
                        <button v-for="each in ['13C', '1H']" :key="each" type="button" class="px-3 py-0.5" :class="nucleus === each ? 'bg-teal-600 font-semibold text-white' : 'bg-white hover:bg-gray-50'" :aria-pressed="nucleus === each" @click="turnTo(each)">{{ isotopes(each) }}</button>
                    </span>
                </div>
                <p v-if="!chosen" class="p-10 text-center text-sm text-gray-500" role="status">{{ failed ? 'The example could not be loaded.' : 'Predicting the example…' }}</p>
                <div v-else class="grid gap-x-6 gap-y-3 p-4 md:grid-cols-2">
                    <div>
                        <AtomDrawing class="mx-auto max-w-md" :structure="found.molfile" :signals="drawnSignals" :focus="{ atoms: around }" :width="380" :height="260" @keep="pick" />
                        <label class="mt-1 flex items-center gap-3 text-sm">
                            <span class="shrink-0 font-semibold">{{ spheres }} {{ spheres === 1 ? 'sphere' : 'spheres' }}</span>
                            <input v-model.number="spheres" type="range" min="1" max="6" class="w-full accent-teal-600" aria-label="Spheres around the atom" />
                        </label>
                        <p class="text-xs text-gray-600">Lit up: atoms that the HOSE code of the chosen atom describes with this many spheres. Choose another atom in the drawing or the list.</p>
                    </div>
                    <div class="space-y-3 text-sm">
                        <div class="flex flex-wrap gap-1.5" role="group" aria-label="Signals">
                            <button v-for="row in shown" :key="row.key" type="button" class="chip tabular-nums" :class="{ 'chip-on': row.key === chosen.key }" :aria-pressed="row.key === chosen.key" @click="key = row.key">{{ ppm(row.shift) }}</button>
                        </div>
                        <dl class="grid grid-cols-2 gap-3">
                            <div class="box border-violet-300 bg-violet-50/50">
                                <dt class="font-semibold">Neural network</dt>
                                <dd class="tabular-nums"><b class="text-xl">{{ ppm(chosen.shift) }}</b> ppm<span class="block text-gray-600">{{ chosen.within == null ? '' : `± ${ppm(chosen.within)}` }}</span></dd>
                            </div>
                            <div class="box border-teal-300 bg-teal-50/50">
                                <dt class="font-semibold">Lookup table</dt>
                                <dd class="tabular-nums"><b class="text-xl">{{ ppm(chosen.table_shift ?? chosen.shift) }}</b> ppm<span class="block text-gray-600">{{ chosen.spheres }} of 6 spheres match</span></dd>
                            </div>
                        </dl>
                        <p v-if="chosen.table_shift != null && about?.far">
                            They are {{ ppm(Math.abs(chosen.table_shift - chosen.shift)) }} ppm apart. {{ Math.abs(chosen.table_shift - chosen.shift) > about.far[nucleus] ? 'That is a lot, so this shift is less certain.' : 'They agree, which makes the shift more certain.' }}
                        </p>
                        <p class="text-gray-700">The table rests on {{ supportOf(chosen) }}.</p>
                        <p class="text-xs text-gray-600 [overflow-wrap:anywhere]">HOSE code: <code>{{ chosen.hose }}</code></p>
                    </div>
                </div>
            </section>

            <section class="card" aria-labelledby="m-compare">
                <h3 id="m-compare" class="title">The two methods side by side</h3>
                <div class="overflow-x-auto">
                    <table class="block w-full text-sm sm:table">
                        <thead class="block text-left sm:table-header-group"><tr class="grid grid-cols-2 sm:table-row"><th class="hidden w-36 px-4 py-2 sm:table-cell"><span class="sr-only">Property</span></th><th scope="col" class="px-4 py-2 sm:px-3"><i class="dot bg-violet-500"></i>Neural network</th><th scope="col" class="px-3 py-2"><i class="dot bg-teal-600"></i>Lookup table</th></tr></thead>
                        <tbody class="block sm:table-row-group">
                            <tr v-for="[what, network, table] in COMPARED" :key="what" class="grid grid-cols-2 border-t border-gray-100 align-top sm:table-row"><th scope="row" class="col-span-2 px-4 pt-2 text-left font-semibold sm:pb-2">{{ what }}</th><td class="px-4 py-1 pb-2 text-gray-700 sm:px-3 sm:py-2">{{ network }}</td><td class="px-3 py-1 pb-2 text-gray-700 sm:py-2">{{ table }}</td></tr>
                        </tbody>
                    </table>
                </div>
            </section>

            <div class="grid items-start gap-4 lg:grid-cols-2">
                <section class="card" aria-labelledby="m-network">
                    <h3 id="m-network" class="title"><i class="dot bg-violet-500"></i>The neural networks</h3>
                    <div class="space-y-3 p-4 text-sm text-gray-700">
                        <p>Both are 3D graph neural networks of the PaiNN type with 4.6 million parameters. An atom starts as its element only. In six rounds it receives messages from its neighbours within 5 Å, at most 20 of them, with their distances and directions. At the end, each atom's numbers are turned into a shift for the chosen solvent.</p>
                        <p>Hybridisation, rings and bond types are not given to the network. It reads them from the 3D structure.</p>
                        <dl class="divide-y divide-gray-100 border-y border-gray-100">
                            <div class="py-2"><dt class="font-semibold text-gray-900">¹³C: CSP5</dt><dd>Published by the Goodman group in Cambridge. It learned from assigned spectra of nmrshiftdb2 and from peak lists of papers (NMRexp).</dd></div>
                            <div class="py-2"><dt class="font-semibold text-gray-900">¹H: {{ about?.networks?.['1H'] === 'our own' ? 'our own network' : 'CSP5' }}</dt><dd v-if="about?.networks?.['1H'] === 'our own'">CSP5, trained further on about 32,000 ¹H spectra of this dataset and on lists of NMRexp that CSP5 had left out, mostly of compounds with several stereocentres.</dd><dd v-else>The network that CSP5 has for ¹H.</dd></div>
                        </dl>
                        <p>Most peak lists do not say which peak belongs to which atom. During training, the list is paired with the present prediction in the way that fits best, and the network learns from these pairs. Assigned spectra count five times as much.</p>
                    </div>
                </section>

                <section class="card" aria-labelledby="m-table">
                    <h3 id="m-table" class="title"><i class="dot bg-teal-600"></i>The lookup table</h3>
                    <div class="space-y-3 p-4 text-sm text-gray-700">
                        <p>A HOSE code lists the neighbours of an atom sphere by sphere: first those one bond away, then two, up to six.<template v-if="contents?.codes"> The table knows {{ (contents.codes / 1e6).toFixed(0) }} million codes with their shifts.</template> It first looks for all six spheres. If that code is unknown, it tries one sphere less, until it finds one.</p>
                        <template v-if="contents?.example?.length">
                            <p class="font-semibold text-gray-900">The CH beside the acid group of ibuprofen</p>
                            <table class="w-full text-right tabular-nums">
                                <thead class="text-xs text-gray-600"><tr><th scope="col" class="py-1 text-left">Spheres</th><th scope="col">Compounds</th><th scope="col">Median</th><th scope="col">Middle half (ppm)</th></tr></thead>
                                <tbody><tr v-for="e in contents.example" :key="e.spheres" class="border-t border-gray-100"><th scope="row" class="py-1 text-left font-normal">{{ e.spheres }}</th><td>{{ e.compounds.toLocaleString('en') }}</td><td>{{ e.shift.toFixed(1) }}</td><td>{{ e.q1.toFixed(1) }} to {{ e.q3.toFixed(1) }}</td></tr></tbody>
                            </table>
                            <p>More spheres mean fewer compounds, but much more similar ones.</p>
                        </template>
                        <p>Measured shifts decide where they know four spheres or more. Below that, predicted ¹³C shifts of natural products (COCONUT) or calculated ¹H shifts (DFT8K) can step in. They are always marked.</p>
                        <p v-if="lookup"><a :href="lookup" class="font-semibold text-teal-700 hover:underline">More about the lookup table</a></p>
                    </div>
                </section>
            </div>

            <section v-if="contents?.sources" class="card" aria-labelledby="m-sources">
                <h3 id="m-sources" class="title">Where the shifts in the table come from</h3>
                <div class="overflow-x-auto">
                    <table class="w-full text-right text-xs tabular-nums sm:text-sm">
                        <thead class="text-xs text-gray-600"><tr><th scope="col" class="py-2 pl-4 text-left">Source</th><th scope="col" class="px-1.5 sm:px-3">Compounds</th><th scope="col" class="px-1.5 sm:px-3">¹³C shifts</th><th scope="col" class="pl-1.5 pr-4">¹H shifts</th></tr></thead>
                        <tbody>
                            <tr v-for="s in contents.sources.filter((each) => SOURCES[each.origin])" :key="s.origin" class="border-t border-gray-100">
                                <th scope="row" class="py-2 pl-4 text-left font-semibold">{{ SOURCES[s.origin][0] }} <span class="rounded px-1.5 text-xs font-semibold" :class="SOURCES[s.origin][1] === 'measured' ? 'bg-teal-100 text-teal-900' : 'bg-amber-100 text-amber-900'">{{ SOURCES[s.origin][1] }}</span></th>
                                <td class="px-1.5 sm:px-3">{{ count(s.constitutions) }}</td><td class="px-1.5 sm:px-3">{{ count(s['13C']) }}</td><td class="pl-1.5 pr-4">{{ count(s['1H']) }}</td>
                            </tr>
                        </tbody>
                    </table>
                </div>
            </section>

            <section v-if="about?.steps" class="card" aria-labelledby="m-errors">
                <div class="title flex items-center gap-2">
                    <h3 id="m-errors">How far off the predictions are</h3>
                    <InfoTip about="the test">
                        <p>8,397 compounds from open papers of July 2025 to December 2026, which neither the networks nor the table had seen. The table was tested on 2,500 of them, drawn by lot.</p>
                        <p>The papers do not say which peak belongs to which atom, so each shift was compared with the peak that fits it best. True errors are somewhat larger.</p>
                    </InfoTip>
                </div>
                <div class="grid gap-x-8 gap-y-5 p-4 md:grid-cols-2">
                    <figure v-for="(steps, n) in about.steps" :key="n">
                        <figcaption class="mb-2 text-sm font-semibold">{{ isotopes(n) }}, mean deviation (ppm)</figcaption>
                        <BarRows :rows="steps.map(([name, value], i) => ({ name, value, text: value.toFixed(n === '1H' ? 3 : 2), color: i ? NETWORK : TABLE }))" />
                    </figure>
                    <p class="text-sm text-gray-700 md:col-span-2">
                        On compounds it has never seen, the network is clearly better than the table. Averaging over several 3D shapes lowers its error by another 3%.
                        <template v-if="about.within">The ± of the prediction page held for {{ share(about.within.papers['13C']) }} of the ¹³C and {{ share(about.within.papers['1H']) }} of the ¹H shifts of these papers, and for {{ share(about.within.own['13C']) }} and {{ share(about.within.own['1H']) }} on compounds of our own dataset.</template>
                    </p>
                </div>
            </section>

            <section v-if="about?.far_off" class="card" aria-labelledby="m-far">
                <h3 id="m-far" class="title">Where large errors are most likely</h3>
                <div class="grid gap-x-8 gap-y-4 p-4 md:grid-cols-2">
                    <figure>
                        <figcaption class="mb-2 text-sm font-semibold">¹³C shifts of the network more than 3 ppm off</figcaption>
                        <BarRows :rows="Object.entries(about.far_off).map(([name, value]) => ({ name, value, text: `${(100 * value).toFixed(value < 0.05 ? 1 : 0)}%`, color: name === 'all carbons' ? '#6b7280' : NETWORK }))" />
                    </figure>
                    <div class="space-y-2 text-sm text-gray-700">
                        <p>Many of these are not errors of the network. Where the lookup table could judge, 70% of the large ¹³C deviations in papers were faults of the published list: a carbon was missing, or the list belonged to another compound.</p>
                        <p>Other reasons are amides and other groups that turn slowly, tautomers, and atoms with rare surroundings, of which neither method has seen enough.</p>
                    </div>
                </div>
            </section>

            <section class="card" aria-labelledby="m-trust">
                <h3 id="m-trust" class="title">Which value to trust</h3>
                <dl class="grid gap-x-8 gap-y-3 p-4 text-sm sm:grid-cols-2">
                    <div v-for="[when, what] in TRUST" :key="when"><dt class="font-semibold">{{ when }}</dt><dd class="text-gray-700">{{ what }}</dd></div>
                </dl>
            </section>

            <section class="card" aria-labelledby="m-limits">
                <h3 id="m-limits" class="title">Limits and sources</h3>
                <ul class="list-disc space-y-1.5 p-4 pl-9 text-sm text-gray-700">
                    <li>Hydrogens on O, N and S are not predicted, because their shifts depend on concentration and water.</li>
                    <li>Shifts of flexible molecules can differ slightly from one computer to another, because the 3D shapes do.</li>
                    <li>The methods are not fully independent: CSP5 and the table share nmrshiftdb2 and NMRexp as sources.</li>
                    <li>Predictions are never stored in the dataset, which holds measured spectra only. A drawn structure is not sent to any other service.</li>
                    <li>
                        Sources: <a v-for="([name, href], i) in LINKS" :key="href" :href="href" target="_blank" rel="noopener noreferrer" class="text-teal-700 hover:underline">{{ name }}{{ i < LINKS.length - 1 ? ', ' : '' }}</a>
                    </li>
                </ul>
            </section>
        </div>
    </main>
</template>

<script setup>
/** The neural networks and the lookup table explained together. The numbers and the example come from the server. */
import { computed, onMounted, ref, shallowRef } from 'vue';
import AtomDrawing from './AtomDrawing.vue';
import BarRows from './BarRows.vue';
import InfoTip from './InfoTip.vue';
import { loadAboutPrediction, predictShifts } from './api.js';
import { atomsAround, EXAMPLE, predictedRows, supportOf } from './prediction.js';
import { written } from './solvents.js';
import { isotopes } from './spectra.js';

defineProps({
    /** The address of the page about the lookup table, if there is one. */
    lookup: { type: String, default: '' },
});

const NETWORK = '#8b5cf6';
const TABLE = '#0d9488';
const COMPARED = [
    ['Looks at', '3D structure: every atom within 5 Å, its distance and direction', '2D structure: which atoms are bonded, up to six bonds away. Where known, with stereochemistry'],
    ['Knows', 'Rules learned from hundreds of thousands of spectra', 'Every known shift itself, with the compounds it comes from'],
    ['Solvent', 'Takes it into account', 'Does not take it into account'],
    ['New surroundings', 'Still gives a good estimate', 'Falls back to fewer spheres and becomes vague'],
    ['Known compound', 'Close to the measured value', 'Gives the measured value itself'],
    ['Can be checked', 'No, it does not say why', 'Yes, the number of compounds and their range are shown'],
    ['Multiplets', 'None', '¹H patterns and couplings as reported in papers'],
];
const TRUST = [
    ['Both agree', 'The best case. The shift of the network can be used with its ±.'],
    ['They differ, and the table knows 5 or 6 spheres from several compounds', 'Look closely. The table may know something that the network missed, such as an unusual group.'],
    ['They differ, and the table knows 3 spheres or fewer', 'Trust the network more. The table is only a rough guide here.'],
    ['The compound itself has been measured', 'The table is better. It then gives the measured shift.'],
];
const SOURCES = { automatic: ['This dataset, assigned by program', 'measured'], author: ['This dataset, assigned by authors', 'measured'], nmrshiftdb2: ['nmrshiftdb2', 'measured'], nmrexp: ['NMRexp, peak lists of papers', 'measured'], dft8k: ['DFT8K', 'calculated'], coconut: ['COCONUT, natural products', 'predicted'] };
const LINKS = [
    ['CSP5', 'https://github.com/Goodman-lab/CSP5'],
    ['NMRexp', 'https://doi.org/10.5281/zenodo.23668018'],
    ['nmrshiftdb2', 'https://nmrshiftdb.nmr.uni-koeln.de/'],
    ['COCONUT shifts', 'https://doi.org/10.5281/zenodo.24872451'],
    ['DFT8K', 'https://github.com/patonlab/CASCADE'],
];

const about = shallowRef(null);
const found = shallowRef(null);
const failed = ref('');
const nucleus = ref('13C');
const key = ref(null);
const spheres = ref(3);

const contents = computed(() => about.value?.table);
const rows = computed(() => (found.value ? predictedRows(found.value) : []));
const shown = computed(() => rows.value.filter((row) => row.nucleus === nucleus.value));
const chosen = computed(() => shown.value.find((row) => row.key === key.value) ?? shown.value[Math.floor(shown.value.length / 2)]);
/** The drawing has no hydrogens, so their signals stand at their carbons. */
const drawnSignals = computed(() => shown.value.map((row) => ({ ...row.signals[0], atoms: row.atoms })));
const around = computed(() => atomsAround(found.value.molfile, chosen.value.atoms[0], spheres.value));

const ppm = (value) => value.toFixed(nucleus.value === '1H' ? 2 : 1);
const count = (n) => (n ? n.toLocaleString('en') : '–');
const share = (value) => `${Math.round(100 * value)}%`;

function turnTo(each) {
    const same = chosen.value?.atoms[0];
    nucleus.value = each;
    key.value = shown.value.find((row) => row.atoms.includes(same))?.key ?? null;
}

function pick(place) {
    const atom = place?.atoms[0];
    key.value = shown.value.find((row) => row.atoms.includes(atom))?.key ?? key.value;
}

onMounted(async () => {
    try {
        about.value = await loadAboutPrediction();
        found.value = await predictShifts(EXAMPLE.smiles, EXAMPLE.solvent);
    } catch {
        failed.value = 'The numbers and the example could not be loaded. Reload the page to try again.';
    }
});
</script>

<style scoped>
.card {
    @apply rounded-lg border border-gray-200 bg-white;
}
.title {
    @apply border-b border-gray-200 px-4 py-2 font-bold;
}
.box {
    @apply rounded-lg border p-3 text-sm;
}
.dot {
    @apply mr-1.5 inline-block h-2.5 w-2.5 rounded-sm;
}
</style>
