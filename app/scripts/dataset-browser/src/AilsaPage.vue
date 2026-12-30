<template>
    <main class="flex min-h-0 min-w-0 flex-1 flex-col lg:overflow-y-auto">
        <p v-if="!showNames" class="p-6 text-sm text-gray-700">Names and structures are hidden. <button type="button" class="font-semibold text-teal-700 underline" @click="$emit('show-names')">Show compound names</button></p>
        <p v-else-if="error" role="alert" class="p-6 text-sm text-red-700">{{ error }}</p>
        <p v-else-if="!found" class="p-6 text-sm text-gray-500">Loading…</p>

        <template v-else-if="caseId && caseId !== PROPOSALS">
            <AilsaRun v-if="run" :key="run.case" :loading="loading" :run="run" :name="answers?.compounds[run.compound]?.name ?? ''" :open="asking" :review="reviews[run.case]" @reviewed="onReviewed(run.case, $event)" :row="samples.find((s) => s.id === run.sample)" :before="before?.case" :after="after?.case" />
            <p v-else class="p-10 text-center text-sm text-gray-600">There is no finished run {{ caseId }}. <a href="#ailsa" class="font-semibold text-teal-700 underline">All runs</a></p>
        </template>

        <div v-else class="mx-auto w-full max-w-7xl space-y-4 p-4">
            <nav v-if="proposals.runs.length" class="flex flex-wrap gap-2" aria-label="Groups of runs">
                <a href="#ailsa" class="chip" :class="{ 'chip-on': !asking }" :aria-current="asking ? undefined : 'page'">Known compounds {{ runs.length }}</a>
                <a :href="`#ailsa/${PROPOSALS}`" class="chip" :class="{ 'chip-on': asking }" :aria-current="asking ? 'page' : undefined">Unidentified samples {{ proposals.runs.length }}</a>
            </nav>
            <ProposalList v-if="asking" v-model:filter="filter" :found="proposals" :reviews="reviews" />
            <template v-else>
            <div class="flex items-center gap-1">
                <h2 class="whitespace-nowrap text-lg font-bold">AILSA runs</h2>
                <InfoTip about="the runs">
                    <p>AILSA finds the structure of an unknown compound from its NMR spectra. Agents choose the constraints, and the program LSD generates the structures that meet them.</p>
                    <p v-if="found.about">{{ found.about }}</p>
                    <p>A structure counts as correct if its constitution is that of the compound in the dataset, or a tautomer of it. Stereochemistry is not compared.</p>
                    <p>Sizes are numbers of heavy (non-hydrogen) atoms.</p>
                    <p>Costs are what Claude Code counted, at the list prices of the Claude API. With a subscription nothing extra was paid.</p>
                </InfoTip>
                <span v-if="found.title" class="ml-1 text-sm text-gray-600">{{ found.title }}</span>
            </div>

            <dl class="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
                <div v-for="fact in facts" :key="fact.name" class="rounded-lg border border-gray-200 bg-white px-4 py-3">
                    <dd class="text-2xl font-bold tabular-nums">{{ fact.value }}</dd>
                    <dt class="text-xs text-gray-600">{{ fact.name }}</dt>
                </div>
            </dl>

            <div v-if="runs.length" class="grid gap-3 lg:grid-cols-2">
                <section class="rounded-lg border border-gray-200 bg-white p-4" aria-label="Results by number of heavy atoms">
                    <h3 class="mb-2 text-base font-bold">Results by number of heavy atoms</h3>
                    <div v-for="size in bySize(runs)" :key="size.label" class="grid grid-cols-[6.5rem_minmax(0,1fr)_2.5rem] items-center gap-3 py-1 text-sm">
                        <span class="text-gray-700">{{ size.label }}</span>
                        <span class="flex h-5 gap-0.5 overflow-hidden rounded" role="img" :aria-label="size.results.map((r) => `${RESULTS[r.key].label}: ${r.count}`).join(', ')">
                            <span v-for="r in size.results" :key="r.key" class="flex items-center justify-center text-xs font-semibold text-white" :style="{ flex: r.count, background: RESULTS[r.key].color }" :title="`${RESULTS[r.key].label}: ${r.count}`">{{ r.count }}</span>
                        </span>
                        <span class="text-right tabular-nums text-gray-600">{{ size.count }}</span>
                    </div>
                </section>
                <section class="rounded-lg border border-gray-200 bg-white p-4" aria-label="Mean run time">
                    <h3 class="mb-2 text-base font-bold">Mean run time</h3>
                    <TimeBar :stages="meanStages(runs)" />
                </section>
                <section class="rounded-lg border border-gray-200 bg-white p-4 lg:col-span-2" aria-label="Molecular weights">
                    <h3 class="text-base font-bold">Molecular weights</h3>
                    <WeightChart :runs="runs" />
                </section>
            </div>

            <div class="flex flex-wrap items-center gap-2" role="group" aria-label="Result">
                <button type="button" class="chip" :class="{ 'chip-on': !result }" :aria-pressed="!result" @click="result = ''">All {{ runs.length }}</button>
                <button v-for="{ key, count } in countResults(runs)" :key="key" type="button" class="chip" :class="{ 'chip-on': result === key }" :aria-pressed="result === key" @click="result = key">{{ RESULTS[key].label }} {{ count }}</button>
                <select v-model="order" class="field !mt-0 ml-auto !w-auto !py-1" aria-label="Order">
                    <option value="case">By number</option>
                    <option value="size">Largest first</option>
                    <option value="time">Longest first</option>
                    <option value="cost">Most expensive first</option>
                </select>
            </div>

            <ul class="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5">
                <li v-for="each in shown" :key="each.case">
                    <a :href="`#ailsa/${each.case}`" class="block h-full rounded-lg border border-gray-200 bg-white p-3 hover:border-teal-600">
                        <span class="flex h-24 items-center justify-center [&>svg]:h-full [&>svg]:w-full" v-html="thumbnail(each.smiles)"></span>
                        <span class="mt-2 flex items-center justify-between gap-2 text-sm font-semibold">{{ each.case }} <span class="rounded px-1.5 py-0.5 text-xs" :class="RESULTS[each.result].chip">{{ labelOf(each) }}</span></span>
                        <span class="mt-0.5 flex justify-between gap-2 text-xs text-gray-600">
                            <span>{{ formatFormula(each.formula) }}</span>
                            <span>{{ Math.round(each.minutes) }} min</span>
                        </span>
                        <span v-if="each.cost" class="mt-0.5 flex justify-between gap-2 text-xs text-gray-600">
                            <span>{{ short(allTokens(each.cost)) }} tokens</span>
                            <span>{{ dollars(each.cost.usd) }}</span>
                        </span>
                    </a>
                </li>
            </ul>
            </template>
        </div>
    </main>
</template>

<script setup>
/** What AILSA made of our spectra: all finished runs. */
import { computed, ref, shallowRef, watch } from 'vue';
import { formatFormula } from '@viewer/bag/chem.js';
import AilsaRun from './AilsaRun.vue';
import InfoTip from './InfoTip.vue';
import ProposalList from './ProposalList.vue';
import TimeBar from './TimeBar.vue';
import WeightChart from './WeightChart.vue';
import { allTokens, bySize, chosen, countResults, dollars, labelOf, mean, meanStages, median, RESULTS, share, short } from './ailsa.js';
import { loadAilsa, loadProposals, loadReviews } from './api.js';
import { chosenProposals, PROPOSALS } from './reviewing.js';
import { thumbnail } from './structure.js';

const props = defineProps({
    /** While the samples are still on their way. */
    loading: { type: Boolean, default: false },
    /** The run in the address; empty for the list. */
    caseId: { type: String, default: '' },
    /** The table of samples, and what the compounds are. */
    samples: { type: Array, required: true },
    answers: { type: Object, default: null },
    showNames: { type: Boolean, required: true },
});
defineEmits(['show-names']);

const found = shallowRef(null);
const error = ref(null);
const result = ref('');
const order = ref('case');
const proposals = shallowRef({ runs: [] }); // the runs on samples whose compound is not known
const reviews = shallowRef({}); // by run
const filter = ref('');

const runs = computed(() => found.value?.runs ?? []);
const proposal = computed(() => proposals.value.runs.find((r) => r.case === props.caseId));
/** Whether people are asked about the structures shown. */
const asking = computed(() => props.caseId === PROPOSALS || Boolean(proposal.value));
const shown = computed(() => (asking.value ? listed.value : chosen(runs.value, result.value, order.value)));
const run = computed(() => proposal.value ?? runs.value.find((r) => r.case === props.caseId));
/** The proposals as they were when chosen, so that the next one can still be reached after a verdict. */
const listed = shallowRef([]);
const choose = () => (listed.value = chosenProposals(proposals.value.runs, reviews.value, filter.value));
watch([filter, () => props.caseId === PROPOSALS], choose);
function onReviewed(id, review) {
    reviews.value = { ...reviews.value, [id]: review };
}
const place = computed(() => shown.value.indexOf(run.value));
const before = computed(() => shown.value[place.value - 1]);
const after = computed(() => (place.value < 0 ? undefined : shown.value[place.value + 1]));
const facts = computed(() => {
    const costs = runs.value.flatMap(({ cost }) => cost ?? []);
    const correct = runs.value.filter((r) => r.result === 'first').length;

    return [
        { name: 'runs finished', value: `${runs.value.length} of ${found.value.planned ?? runs.value.length}` },
        { name: 'correct', value: `${correct} (${share(correct, runs.value.length)})` },
        { name: 'minutes, median', value: runs.value.length ? Math.round(median(runs.value.map((r) => r.minutes))) : '–' },
        { name: 'tokens per run, mean', value: costs.length ? short(Math.round(mean(costs.map(allTokens)))) : '–' },
        { name: 'per run, mean', value: costs.length ? dollars(mean(costs.map((c) => c.usd))) : '–' },
        { name: 'total for these runs', value: costs.length ? dollars(costs.reduce((sum, c) => sum + c.usd, 0)) : '–' },
    ];
});

watch(
    () => props.showNames,
    async (shows) => {
        if (!shows) {
            found.value = null;

            return;
        }
        try {
            error.value = null;
            const [known, open, { reviews: given }] = await Promise.all([loadAilsa(), loadProposals(), loadReviews()]);
            [proposals.value, reviews.value] = [open, given];
            choose();
            found.value = known;
        } catch (e) {
            error.value = e.message;
        }
    },
    { immediate: true },
);
</script>
