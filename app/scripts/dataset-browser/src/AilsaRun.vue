<template>
    <div class="space-y-4 p-4">
        <div class="flex flex-wrap items-start gap-4 lg:flex-nowrap">
            <div class="w-[25rem] max-w-full shrink-0">
                <p class="mb-1 text-xs font-semibold text-gray-600">AILSA’s answer</p>
                <StructureMap v-if="run.proposed" :smiles="run.proposed" :assigned="assigned" :focus="focus" :arrows="arrows" @point="pointed = $event" @keep="keep">
                    <template v-if="tab === 'correlations'" #default>
                        <CorrelationPanel v-model:filter="filter" v-model:as="as" class="flex-1" v-bind="panel" @point="pointed = $event" @keep="keep" />
                    </template>
                </StructureMap>
                <p v-else class="rounded-lg border border-gray-200 bg-white p-10 text-center text-sm text-gray-600">None</p>
            </div>
            <div class="min-w-0 flex-1 space-y-2">
                <header>
                    <a href="#ailsa" class="text-xs font-semibold text-teal-700 hover:underline">All runs</a>
                    <div class="flex items-start gap-2">
                        <h2 class="min-w-0 flex-1 text-xl font-bold [overflow-wrap:anywhere]">
                            {{ run.case }}
                            <span class="ml-1 inline-block rounded px-1.5 py-0.5 align-middle text-xs font-semibold" :class="RESULTS[run.result].chip">{{ labelOf(run) }}</span>
                        </h2>
                        <a v-for="{ to, name, sign } in [{ to: before, name: 'Previous run', sign: '‹' }, { to: after, name: 'Next run', sign: '›' }]" :key="name" :href="to && `#ailsa/${to}`" class="chip h-7 !py-0" :class="{ 'opacity-40': !to }" :aria-label="name" :aria-disabled="!to" :title="to">{{ sign }}</a>
                    </div>
                    <p class="text-sm text-gray-600">
                        <a :href="`#${run.compound}`" class="font-semibold text-teal-700 hover:underline">{{ name || run.compound }}</a>
                        · {{ facts }}
                    </p>
                </header>
                <p v-if="error" role="alert" class="text-sm text-red-700">{{ error }}</p>
                <p v-else-if="!details" class="text-sm text-gray-500">Loading…</p>
                <div v-else class="rounded-lg border border-gray-200 bg-white">
                    <div class="flex flex-wrap gap-1 border-b border-gray-200 px-2 pt-1.5">
                        <button v-for="{ key, name: label } in tabs" :key="key" type="button" class="tab" :class="{ 'tab-on': tab === key }" :aria-pressed="tab === key" @click="open(key)">{{ label }}</button>
                    </div>

                    <ul v-if="tab === 'answers'" class="grid max-h-80 grid-cols-2 gap-2 overflow-auto p-3 sm:grid-cols-3 xl:grid-cols-4">
                        <li v-for="each in answers" :key="each.key" class="rounded-md border p-2 text-xs" :class="each.truth ? 'border-green-700 bg-green-50' : 'border-gray-200'">
                            <span class="flex h-24 items-center justify-center [&>svg]:h-full [&>svg]:w-full" v-html="thumbnail(each.smiles)"></span>
                            <span class="mt-1 block font-semibold">{{ each.title }}</span>
                            <span class="block text-gray-600">{{ each.text }}</span>
                        </li>
                    </ul>
                    <PeakTable v-else-if="tab === 'peaks'" class="h-80" :signals="assigned.signals" :focus="focus" @point="pointed = $event" @keep="keep" />
                    <CorrelationPanel v-else-if="tab === 'correlations'" v-model:filter="filter" v-model:as="as" class="h-80" v-bind="panel" @point="pointed = $event" @keep="keep" />
                    <div v-else-if="tab === 'time'" class="grid gap-x-8 gap-y-5 p-4 xl:grid-cols-2">
                        <section aria-label="Time">
                            <h3 class="mb-2 text-base font-bold">Time</h3>
                            <TimeBar :stages="details.stages" />
                        </section>
                        <section aria-label="Agents">
                            <div class="mb-1 flex items-center gap-1">
                                <h3 class="text-base font-bold">Agents</h3>
                                <InfoTip about="the agents">
                                    <p>Agents often work at the same time, so their times add up to more than the run took.</p>
                                    <p>Programs are the commands an agent ran. Those of the coordinator mostly wait for the other agents, so they are not counted.</p>
                                </InfoTip>
                            </div>
                            <table class="w-full text-sm tabular-nums">
                                <thead class="text-xs text-gray-600">
                                    <tr>
                                        <th scope="col" class="py-1 text-left font-semibold">Agent</th>
                                        <th scope="col" class="py-1 pl-2 text-right font-semibold">Claude</th>
                                        <th scope="col" class="py-1 pl-2 text-right font-semibold">Programs</th>
                                        <th scope="col" class="py-1 pl-2 text-right font-semibold">Tokens written</th>
                                    </tr>
                                </thead>
                                <tbody>
                                    <tr v-for="agent in details.team" :key="agent.name" class="border-t border-gray-100">
                                        <td class="py-1">{{ agent.name }}</td>
                                        <td class="whitespace-nowrap py-1 pl-2 text-right">{{ duration(agent.model) }}</td>
                                        <td class="whitespace-nowrap py-1 pl-2 text-right">{{ agent.commands === null ? '–' : duration(agent.commands) }}</td>
                                        <td class="py-1 pl-2 text-right">{{ agent.output.toLocaleString('en') }}</td>
                                    </tr>
                                </tbody>
                            </table>
                            <p v-if="details.searches.length" class="mt-2 text-sm text-gray-700">
                                The structure generator LSD ran {{ details.searches.length === 1 ? 'once' : `${details.searches.length} times` }}, {{ duration(generator) }} in all. Structures found: {{ details.searches.map((s) => s.count.toLocaleString('en')).join(', ') }}.
                            </p>
                        </section>
                        <section v-if="details.cost" aria-label="Tokens and cost">
                            <div class="mb-1 flex items-center gap-1">
                                <h3 class="text-base font-bold">Tokens and cost</h3>
                                <InfoTip about="the cost">
                                    <p>Counted by Claude Code, at the list prices of the Claude API. With a subscription nothing extra was paid.</p>
                                    <p>Agents send their whole conversation with every step. Most of it is stored and read again at a low price.</p>
                                </InfoTip>
                            </div>
                            <table class="w-full text-sm tabular-nums">
                                <tbody>
                                    <tr v-for="(label, key) in TOKENS" :key="key" class="border-t border-gray-100">
                                        <td class="py-1">{{ label }}</td>
                                        <td class="py-1 text-right">{{ details.cost.tokens[key].toLocaleString('en') }}</td>
                                    </tr>
                                    <tr class="border-t border-gray-200 font-semibold">
                                        <td class="py-1">Tokens in all</td>
                                        <td class="py-1 text-right">{{ allTokens(details.cost).toLocaleString('en') }}</td>
                                    </tr>
                                    <tr class="font-semibold">
                                        <td class="py-1">Cost</td>
                                        <td class="py-1 text-right">{{ dollars(details.cost.usd) }}</td>
                                    </tr>
                                </tbody>
                            </table>
                        </section>
                    </div>
                    <ol v-else-if="tab === 'steps'" class="h-80 divide-y divide-gray-100 overflow-auto text-sm">
                        <li v-for="(step, index) in details.story" :key="index" class="grid grid-cols-[3rem_minmax(0,1fr)] gap-2 px-3 py-1.5">
                            <span class="text-right tabular-nums text-gray-500">{{ clock(step.at) }}</span>
                            <span class="[overflow-wrap:anywhere]"><b>{{ step.from }}<template v-if="step.to"> to {{ step.to }}</template></b> {{ step.text }}</span>
                        </li>
                    </ol>
                    <div v-else-if="tab === 'report'" class="max-h-80 space-y-3 overflow-auto p-4 text-sm">
                        <p v-if="details.confidence">AILSA’s confidence in its answer: <b>{{ details.confidence }}</b></p>
                        <section v-for="part in remarks" :key="part.name">
                            <h3 class="font-bold">{{ part.name }}</h3>
                            <ul class="list-disc space-y-1 pl-5"><li v-for="text in part.texts" :key="text">{{ text }}</li></ul>
                        </section>
                        <details v-if="details.report">
                            <summary class="cursor-pointer font-bold">Whole report</summary>
                            <pre class="mt-2 whitespace-pre-wrap font-mono text-xs [overflow-wrap:anywhere]">{{ details.report }}</pre>
                        </details>
                        <a v-if="run.page" :href="`/api/ailsa/${run.case}/page.html`" target="_blank" rel="noopener" class="inline-block font-semibold text-teal-700 hover:underline">AILSA’s own page of this run ↗</a>
                    </div>
                </div>
            </div>
        </div>

        <p v-for="note in notes" :key="note" class="text-sm text-amber-700">{{ note }}</p>
        <SpectrumViewer v-if="prepared" :prepared="prepared" list :signals="focus?.signals" />
        <div v-else class="nmrium-host flex items-center justify-center rounded-lg border border-gray-200 bg-white p-6 text-center text-sm text-gray-600">{{ progress }}</div>
    </div>
</template>

<script setup>
/** One run of AILSA, shown like a compound: its answer with the shifts it gave to the atoms, how it got there, and the spectra. */
import { computed, onBeforeUnmount, onMounted, ref, shallowRef } from 'vue';
import { formatFormula } from '@viewer/bag/chem.js';
import CorrelationPanel from './CorrelationPanel.vue';
import InfoTip from './InfoTip.vue';
import PeakTable from './PeakTable.vue';
import SpectrumViewer from './SpectrumViewer.vue';
import StructureMap from './StructureMap.vue';
import TimeBar from './TimeBar.vue';
import { allTokens, correlationsOf, dollars, duration, labelOf, RESULTS, short, signalsOf, TOKENS } from './ailsa.js';
import { loadAilsaRun } from './api.js';
import { peakRows } from './assignments.js';
import { arrowsOf, chosen } from './correlations.js';
import { canJoin, combine, eachOf, inOrder, loadSpectrum, openSamples, withinBudget } from './spectra.js';
import { thumbnail } from './structure.js';

const props = defineProps({
    /** From runs.json. */
    run: { type: Object, required: true },
    /** What the compound is called. */
    name: { type: String, default: '' },
    /** The sample in the table of samples. */
    row: { type: Object, default: null },
    /** The runs beside it in the list. */
    before: { type: String, default: undefined },
    after: { type: String, default: undefined },
});

const details = shallowRef(null);
const error = ref(null);
const tab = ref('answers');
// What is lit up, as on the page of a compound: the pointer goes before what a click has kept.
const pointed = shallowRef(null);
const kept = shallowRef(null);
const focus = computed(() => pointed.value ?? kept.value);
const filter = ref('all');
const as = ref('list');

const facts = computed(() => {
    const { formula, minutes, cost, sample } = props.run;

    return [formatFormula(formula), sample, `${Math.round(minutes)} min`, cost && `${short(allTokens(cost))} tokens`, cost && dollars(cost.usd)].filter(Boolean).join(' · ');
});
const assigned = computed(() => {
    if (!details.value) {
        return error.value ? { signals: [], error: error.value } : null;
    }
    const signals = signalsOf(details.value, props.run.sample);
    const notes = signals.length ? [] : ['AILSA’s record of this run does not say which peak belongs to which atom.'];

    return { molfile: details.value.molfile, signals, check: { samples: [{ notes }] } };
});
const found = computed(() => correlationsOf(details.value, assigned.value.signals, props.run.sample));
const panel = computed(() => ({ found: found.value, rows: peakRows(assigned.value.signals), picked: true, focus: focus.value, byAilsa: true }));
const arrows = computed(() => (tab.value === 'correlations' ? arrowsOf(chosen(found.value, filter.value), focus.value) : []));
const tabs = computed(() => [
    { key: 'answers', name: 'Candidates' },
    ...(details.value.signals.length ? [{ key: 'peaks', name: 'Peaks' }] : []),
    ...(details.value.correlations.length ? [{ key: 'correlations', name: 'Correlations' }] : []),
    { key: 'time', name: 'Time and cost' },
    ...(details.value.story.length ? [{ key: 'steps', name: 'Steps' }] : []),
    { key: 'report', name: 'Report' },
]);
/** The true structure, then those that AILSA ranked. */
const answers = computed(() => [
    { key: 'truth', truth: true, smiles: props.run.smiles, title: 'True structure', text: 'In the dataset' },
    ...details.value.candidates.map((c, index) => ({
        key: index,
        smiles: c.smiles,
        title: `${index + 1}. ${c.proposed ? 'AILSA’s answer' : 'Candidate'}`,
        text: [c.mae !== null && `¹³C off by ${c.mae.toFixed(1)} ppm`, c.probability !== null && `probability ${percent(c.probability)}`].filter(Boolean).join(', '),
    })),
]);
const remarks = computed(() =>
    [
        { name: 'Caveats', texts: details.value.caveats },
        { name: 'Open questions', texts: details.value.open },
        { name: 'Next steps', texts: details.value.next },
    ].filter(({ texts }) => texts.length),
);
const generator = computed(() => details.value.searches.reduce((sum, { seconds }) => sum + seconds, 0));

function percent(value) {
    if (value > 0.99 && value < 1) {
        return 'over 99%';
    }

    return value < 0.01 ? 'under 1%' : `${Math.round(100 * value)}%`;
}
const clock = (seconds) => `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;

function open(key) {
    tab.value = key;
    kept.value = null;
}
const keep = (choice) => (kept.value = choice && choice.key !== kept.value?.key ? choice : null);

// NMRium's objects have private fields, so Vue must not wrap them.
const prepared = shallowRef(null);
const progress = ref('Loading spectra…');
const notes = ref([]);
let left = false;

async function loadSpectra() {
    if (!props.row) {
        progress.value = 'The spectra of this sample are not in the dataset.';

        return;
    }
    const [sample] = await openSamples([props.row]);
    if (sample.error) {
        throw new Error(sample.error);
    }
    const [now, later] = withinBudget(inOrder(sample.spectra.filter(canJoin)));
    const results = [];
    const problems = later.map(({ label }) => `${label}: too large to open here. The page of the compound can show it.`);
    let done = 0;
    await eachOf(now, async (spectrum, index) => {
        if (left) {
            return;
        }
        try {
            const result = await loadSpectrum(spectrum);
            if (result.state) {
                results[index] = result;
            } else {
                problems.push(`${spectrum.label}: ${result.warnings.join(' ') || 'could not be read'}`);
            }
        } catch (e) {
            problems.push(`${spectrum.label}: ${e.message}`);
        }
        done += 1;
        progress.value = `Loading spectra… ${done} of ${now.length}`;
    });
    if (!left) {
        notes.value = problems;
        prepared.value = combine(results.filter(Boolean));
        progress.value = 'No spectrum to show.';
    }
}

onMounted(() => {
    loadAilsaRun(props.run.case).then((value) => (details.value = value), (e) => (error.value = e.message));
    loadSpectra().catch((e) => (progress.value = e.message));
});
onBeforeUnmount(() => (left = true));
</script>
