<template>
    <div class="space-y-4 p-4">
        <header>
            <a :href="open ? '#ailsa/proposals' : '#ailsa'" class="text-xs font-semibold text-teal-700 hover:underline">{{ open ? 'All proposed structures' : 'All runs' }}</a>
            <div class="flex items-start gap-2">
                <h2 class="min-w-0 flex-1 text-xl font-bold [overflow-wrap:anywhere]">
                    {{ run.case }}
                    <span class="ml-1 inline-block rounded px-1.5 py-0.5 align-middle text-xs font-semibold" :class="open ? STATES[stateOf(run, review)].chip : RESULTS[run.result].chip">{{ open ? openLabel : labelOf(run) }}</span>
                </h2>
                <a v-for="{ to, name, sign } in [{ to: before, name: 'Previous run', sign: '‹' }, { to: after, name: 'Next run', sign: '›' }]" :key="name" :href="to && `#ailsa/${to}`" class="chip h-7 !py-0" :class="{ 'opacity-40': !to }" :aria-label="name" :aria-disabled="!to" :title="to">{{ sign }}</a>
            </div>
            <p class="text-sm text-gray-600">
                <a :href="`#${run.compound ?? run.sample}`" class="font-semibold text-teal-700 hover:underline">{{ open ? 'Unidentified sample' : name || run.compound }}</a>
                · {{ facts }}
            </p>
        </header>
        <div class="flex flex-col gap-4 lg:flex-row">
            <div class="flex w-[25rem] max-w-full shrink-0 flex-col">
                <StructureMap v-if="run.proposed" fill title="Proposed structure" class="flex-1" :smiles="run.proposed" :assigned="assigned" :focus="focus" :arrows="arrows" @point="pointed = $event" @keep="keep">
                    <template v-if="tab === 'correlations'" #default>
                        <CorrelationPanel v-model:filter="filter" v-model:as="as" class="flex-1" v-bind="panel" @point="pointed = $event" @keep="keep" />
                    </template>
                </StructureMap>
                <p v-else class="rounded-lg border border-gray-200 bg-white p-10 text-center text-sm text-gray-600">No structure proposed</p>
            </div>
            <SpectraCard class="min-w-0 flex-1" :prepared="prepared" :message="progress" :signals="focus?.signals">
                <template #tools><SolventBar :solvents="solvents" /></template>
            </SpectraCard>
        </div>
        <p v-if="open && other" class="text-sm text-amber-800">The proposed structure is {{ formatFormula(other) }}, but the formula given to AILSA, as read from the paper, is {{ formatFormula(run.formula) }}. One of the two is wrong.</p>
        <ProposalReview v-if="open && run.proposed" :run="run" :review="review" @reviewed="$emit('reviewed', $event)" />
        <section v-if="details?.none" class="max-w-5xl space-y-1 text-sm text-gray-700" aria-label="Why there is no structure">
            <h3 class="font-bold">Why AILSA proposed no structure</h3>
            <p class="[overflow-wrap:anywhere]">{{ details.none }}</p>
            <p v-if="details.candidates.length">The candidates below were ranked, but AILSA proposed none of them.</p>
        </section>
        <section v-if="open && (details?.confidence || details?.caveats.length)" class="space-y-1 text-sm text-gray-700" aria-label="What AILSA says itself">
            <p v-if="run.proposed">AILSA’s confidence in the proposed structure: <b>{{ details.confidence }}</b></p>
            <details v-if="details.caveats.length" open>
                <summary class="cursor-pointer font-semibold">Its own caveats ({{ details.caveats.length }})</summary>
                <ul class="mt-1 max-w-5xl list-disc space-y-1 pl-5"><li v-for="text in details.caveats" :key="text">{{ text }}</li></ul>
            </details>
        </section>
        <p v-for="note in notes" :key="note" class="text-sm text-amber-700">{{ note }}</p>

        <p v-if="error" role="alert" class="text-sm text-red-700">{{ error }}</p>
        <p v-else-if="!details" class="text-sm text-gray-500">Loading…</p>
        <div v-else class="rounded-lg border border-gray-200 bg-white">
            <div class="flex flex-wrap gap-1 border-b border-gray-200 px-2 pt-1.5">
                <button v-for="{ key, name: label } in tabs" :key="key" type="button" class="tab" :class="{ 'tab-on': tab === key }" :aria-pressed="tab === key" @click="show(key)">{{ label }}</button>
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
                                <th scope="col" class="py-1 pl-2 text-right font-semibold">Output tokens</th>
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
                                <td class="py-1">Total tokens</td>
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
            <RunConstraints v-else-if="tab === 'constraints'" :run="details" />
            <RunSolver v-else-if="tab === 'solver'" :run="details" />
            <RunTimeline v-else-if="tab === 'timeline'" :run="details" />
            <RunSteps v-else-if="tab === 'steps'" :story="details.story" :work="details.work" :seconds="details.seconds" />
            <div v-else-if="tab === 'report'" class="max-h-80 space-y-3 overflow-auto p-4 text-sm">
                <p v-if="run.proposed && details.confidence">AILSA’s confidence in the proposed structure: <b>{{ details.confidence }}</b></p>
                <section v-for="part in remarks" :key="part.name">
                    <h3 class="font-bold">{{ part.name }}</h3>
                    <ul class="list-disc space-y-1 pl-5"><li v-for="text in part.texts" :key="text">{{ text }}</li></ul>
                </section>
                <details v-if="details.report">
                    <summary class="cursor-pointer font-bold">Full report</summary>
                    <pre class="mt-2 whitespace-pre-wrap font-mono text-xs [overflow-wrap:anywhere]">{{ details.report }}</pre>
                </details>
                <a v-if="run.page" :href="`/api/ailsa/${run.case}/page.html`" target="_blank" rel="noopener" class="inline-block font-semibold text-teal-700 hover:underline">AILSA’s own page of this run ↗</a>
            </div>
        </div>
    </div>
</template>

<script setup>
/** One run of AILSA, shown like a compound: its answer with the shifts it gave to the atoms, how it got there, and the spectra. */
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue';
import { formatFormula } from '@viewer/bag/chem.js';
import CorrelationPanel from './CorrelationPanel.vue';
import InfoTip from './InfoTip.vue';
import PeakTable from './PeakTable.vue';
import ProposalReview from './ProposalReview.vue';
import RunConstraints from './RunConstraints.vue';
import RunSolver from './RunSolver.vue';
import RunSteps from './RunSteps.vue';
import RunTimeline from './RunTimeline.vue';
import SolventBar from './SolventBar.vue';
import SpectraCard from './SpectraCard.vue';
import StructureMap from './StructureMap.vue';
import TimeBar from './TimeBar.vue';
import { allTokens, correlationsOf, dollars, duration, labelOf, RESULTS, short, signalsOf, TOKENS } from './ailsa.js';
import { loadAilsaRun } from './api.js';
import { peakRows } from './assignments.js';
import { arrowsOf, chosen } from './correlations.js';
import { otherFormula, stateLabel, STATES, stateOf } from './reviewing.js';
import { solventsOf } from './solvents.js';
import { canJoin, combine, eachOf, inOrder, loadSpectrum, openSamples, withinBudget } from './spectra.js';
import { thumbnail } from './structure.js';

const props = defineProps({
    /** While the samples are still on their way; the spectra wait for them. */
    loading: { type: Boolean, default: false },
    /** From runs.json. */
    run: { type: Object, required: true },
    /** Whether the compound is not known, so that people are asked about the proposed structure, and what they said. */
    open: { type: Boolean, default: false },
    review: { type: Object, default: undefined },
    /** What the compound is called. */
    name: { type: String, default: '' },
    /** The sample in the table of samples. */
    row: { type: Object, default: null },
    /** The runs beside it in the list. */
    before: { type: String, default: undefined },
    after: { type: String, default: undefined },
});
defineEmits(['reviewed']);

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
const other = computed(() => otherFormula(props.run));
const openLabel = computed(() => (stateOf(props.run, props.review) === 'open' ? 'Proposed structure, awaiting confirmation' : stateLabel(props.run, props.review)));
const assigned = computed(() => {
    if (!details.value) {
        return error.value ? { signals: [], error: error.value } : null;
    }
    const signals = signalsOf(details.value, props.run.sample);
    const open = (details.value.unsettled ?? []).length;
    const notes = [];
    if (open) {
        notes.push(`${open} ${open === 1 ? 'carbon has' : 'carbons have'} no shift here: more than one assignment fits AILSA’s constraints, and AILSA did not choose.`);
    } else if (!signals.length) {
        notes.push('AILSA’s record of this run contains no assignments.');
    }

    return { molfile: details.value.molfile, signals, check: { samples: [{ notes }] } };
});
const found = computed(() => correlationsOf(details.value, assigned.value.signals, props.run.sample));
const panel = computed(() => ({ found: found.value, rows: peakRows(assigned.value.signals), picked: true, focus: focus.value, byAilsa: true }));
const arrows = computed(() => (tab.value === 'correlations' ? arrowsOf(chosen(found.value, filter.value), focus.value) : []));
const tabs = computed(() => [
    ...(answers.value.length ? [{ key: 'answers', name: 'Candidates' }] : []),
    ...(details.value.signals.length ? [{ key: 'peaks', name: 'Peaks' }] : []),
    ...(details.value.correlations.length ? [{ key: 'correlations', name: 'Correlations' }] : []),
    { key: 'constraints', name: 'Constraints' },
    { key: 'solver', name: 'Solver runs' },
    { key: 'timeline', name: 'Timeline' },
    ...(details.value.story.length ? [{ key: 'steps', name: 'Steps' }] : []),
    { key: 'time', name: 'Time and cost' },
    { key: 'report', name: 'Report' },
]);
/** The structure in the dataset, if it is known, then those that AILSA ranked. */
const answers = computed(() => [
    ...(props.open ? [] : [{ key: 'truth', truth: true, smiles: props.run.smiles, title: 'Reference structure', text: 'In the dataset' }]),
    ...details.value.candidates.map((c, index) => ({
        key: index,
        smiles: c.smiles,
        title: `${index + 1}. ${c.proposed ? 'Proposed by AILSA' : 'Candidate'}`,
        text: [c.mae !== null && `¹³C MAE ${c.mae.toFixed(1)} ppm`, c.probability !== null && `probability ${percent(c.probability)}`].filter(Boolean).join(', '),
    })),
]);
const remarks = computed(() =>
    [
        { name: 'Caveats', texts: details.value.caveats },
        { name: 'Open questions', texts: details.value.open },
        { name: 'Next steps', texts: details.value.next },
    ].filter(({ texts }) => texts.length),
);

function percent(value) {
    if (value > 0.99 && value < 1) {
        return 'over 99%';
    }

    return value < 0.01 ? 'under 1%' : `${Math.round(100 * value)}%`;
}

function show(key) {
    tab.value = key;
    kept.value = null;
}
const keep = (choice) => (kept.value = choice && choice.key !== kept.value?.key ? choice : null);

// NMRium's objects have private fields, so Vue must not wrap them.
const prepared = shallowRef(null);
const solvents = shallowRef([]);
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
    solvents.value = solventsOf([sample]);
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
    loadAilsaRun(props.run.case).then(
        (value) => {
            details.value = value;
            tab.value = tabs.value[0].key;
        },
        (e) => (error.value = e.message),
    );
});
watch(
    () => props.loading,
    (loading) => loading || loadSpectra().catch((e) => (progress.value = e.message)),
    { immediate: true },
);
onBeforeUnmount(() => (left = true));
</script>
