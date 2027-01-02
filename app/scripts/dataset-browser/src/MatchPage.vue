<template>
    <main class="flex min-h-0 flex-1 flex-col">
        <p v-if="!showNames" class="p-6 text-sm text-gray-700">Names and structures are hidden. <button type="button" class="font-semibold text-teal-700 underline" @click="$emit('show-names')">Show compound names</button></p>
        <template v-else>
        <div class="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-gray-200 bg-white px-3 py-2 lg:px-4">
            <div class="flex items-center gap-1">
                <h2 class="text-base font-bold">Confirm matches</h2>
                <InfoTip about="the matches">
                    <p>The compounds of these samples are not identified yet. A program compared their peaks with peak lists that papers print and with those of our identified samples, and found one structure that fits.</p>
                    <p>In a test on samples with a known compound, about {{ RIGHT }} of 100 such matches were right. Regioisomers and misread drawings are the usual errors.</p>
                    <p>Nothing enters the dataset until two people have confirmed it.</p>
                    <p v-if="given">Printed lists: {{ given.about }}.</p>
                </InfoTip>
            </div>
            <div class="flex w-full min-w-0 items-center gap-2 sm:w-auto sm:flex-1 sm:justify-end">
                <select v-model="queue" class="field !mt-0 !w-auto min-w-0 flex-1 !py-1 sm:flex-none" aria-label="Which matches">
                    <option v-for="[key, name] in QUEUES" :key="key" :value="key">{{ name }}</option>
                </select>
                <select v-model="view" class="field !mt-0 !w-auto min-w-0 flex-1 !py-1 sm:flex-none" aria-label="State">
                    <option v-for="([name], key) in VIEWS" :key="key" :value="key">{{ name }} ({{ counts[key].toLocaleString() }})</option>
                </select>
            </div>
        </div>

        <p v-if="failed" role="alert" class="p-6 text-sm text-red-700">{{ failed }}</p>
        <p v-else-if="!ready" class="p-6 text-sm text-gray-500">Loading…</p>
        <p v-else-if="!match" class="p-10 text-center text-sm text-gray-600">{{ id ? `There is no match for ${id}. It may have a compound by now.` : 'Nothing here.' }}</p>
        <div v-else class="flex min-h-0 flex-1 flex-col">
            <div ref="scroller" class="min-h-0 flex-1 lg:overflow-y-auto">
                <CompoundPage :key="match.sample" :group="group" :may-leave="() => true" :votes="{ me: '', votes: {} }" :checking="{ single: true }">
                    <template #beside>
                        <section class="rounded-lg border border-gray-200 bg-white p-3 text-sm" aria-label="Proposed structure">
                            <div class="flex h-44 items-center justify-center [&>svg]:h-full [&>svg]:w-full" v-html="thumbnail(match.proposed)"></div>
                            <p class="mt-1 flex flex-wrap items-center justify-between gap-2">
                                <b class="tabular-nums">{{ formatFormula(match.formula) }}</b>
                                <span class="rounded px-1.5 py-0.5 text-xs font-semibold" :class="STATES[stateOf(match, review)].chip">{{ stateLabel(match, review) }}</span>
                            </p>
                            <p class="mt-1 [overflow-wrap:anywhere]">
                                {{ match.where === OWN_PAPER ? 'Peak list from the sample’s own paper' : 'Peak list from elsewhere' }}:
                                <a :href="origin.link" class="text-teal-700 underline" v-bind="origin.outside ? { target: '_blank', rel: 'noopener noreferrer' } : {}">{{ origin.text }}</a>
                            </p>
                            <p v-for="note in match.notes" :key="note" class="mt-1 text-amber-800">{{ note }}</p>
                            <table class="mt-2 w-full text-xs">
                                <tbody>
                                    <tr v-for="[what, value] in evidenceOf(match)" :key="what" class="border-t border-gray-100">
                                        <th scope="row" class="py-1 text-left font-normal text-gray-600">{{ what }}</th>
                                        <td class="py-1 pl-2 text-right tabular-nums">{{ value }}</td>
                                    </tr>
                                </tbody>
                            </table>
                            <details class="mt-2">
                                <summary class="cursor-pointer font-semibold">¹³C shifts side by side</summary>
                                <table class="mt-1 w-full text-xs tabular-nums">
                                    <thead class="text-gray-600"><tr><th scope="col" class="text-left font-semibold">List</th><th scope="col" class="text-right font-semibold">Sample</th></tr></thead>
                                    <tbody>
                                        <tr v-for="([listed, peak], i) in match.shifts" :key="i" class="border-t border-gray-100" :class="{ 'text-amber-800': peak === null }"><td class="py-0.5">{{ listed.toFixed(2) }}</td><td class="text-right">{{ peak === null ? 'not found' : peak.toFixed(2) }}</td></tr>
                                    </tbody>
                                </table>
                            </details>
                            <details v-if="match.others.length" class="mt-2">
                                <summary class="cursor-pointer font-semibold">Next best structures</summary>
                                <div v-for="other in match.others" :key="other.smiles" class="mt-1 flex items-center gap-2">
                                    <span class="flex h-16 w-24 shrink-0 items-center justify-center rounded border border-gray-200 [&>svg]:h-full [&>svg]:w-full" v-html="thumbnail(other.smiles)"></span>
                                    <span class="text-xs">{{ Math.round(100 * other.found) }}% of its shifts found, {{ Math.round(100 * other.explained) }}% of the peaks explained</span>
                                </div>
                            </details>
                        </section>
                        <ProposalReview :key="`${match.sample} ${review?.mine?.at}`" :run="{ case: match.sample, proposed: match.proposed }" :review="review" :send="saveMatchReview" @reviewed="onReviewed">
                            <template #about>
                                <p>Compare the structure with the spectra and with the peak list it was found by. Your verdict is saved under your name.</p>
                            </template>
                        </ProposalReview>
                    </template>
                </CompoundPage>
            </div>
            <div class="sticky bottom-0 z-20 border-t border-gray-200 bg-white px-3 py-2 [padding-bottom:max(0.5rem,env(safe-area-inset-bottom))]">
                <div class="mx-auto flex max-w-3xl items-center gap-2">
                    <button type="button" class="big w-11 shrink-0 text-xl" aria-label="Previous match" title="Previous (←)" :disabled="!previous" @click="$emit('select', previous)">‹</button>
                    <p class="flex-1 text-center text-xs tabular-nums text-gray-600" role="status">{{ place }}</p>
                    <button type="button" class="big w-11 shrink-0 text-xl" aria-label="Next match" title="Next (→)" :disabled="!next" @click="$emit('select', next)">›</button>
                </div>
            </div>
        </div>
        </template>
    </main>
</template>

<script setup>
/** Compounds that were found for samples by comparing peak lists, one after the other, to confirm or reject. */
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue';
import { formatFormula } from '@viewer/bag/chem.js';
import CompoundPage from './CompoundPage.vue';
import InfoTip from './InfoTip.vue';
import ProposalReview from './ProposalReview.vue';
import { loadMatches, saveMatchReview } from './api.js';
import { chosenMatches, evidenceOf, originOf, OWN_PAPER, QUEUES, VIEWS } from './matches.js';
import { stateLabel, STATES, stateOf } from './reviewing.js';
import { thumbnail } from './structure.js';

const RIGHT = 95; // in the test that docs/src/modules/matching.md describes

const props = defineProps({
    /** The sample in the address; empty for the first one of the list. */
    id: { type: String, default: '' },
    loading: { type: Boolean, default: false },
    /** Rows of standardised/index.csv. */
    samples: { type: Array, required: true },
    showNames: { type: Boolean, required: true },
});
const emit = defineEmits(['select', 'show-names']);

const given = shallowRef(null); // from the server: { me, about, matches, reviews }
const failed = ref(null);
const queue = ref('all');
const view = ref('todo');
const scroller = ref(null);

const ready = computed(() => Boolean(!props.loading && given.value));
const reviews = computed(() => given.value?.reviews ?? {});
const counts = computed(() => Object.fromEntries(Object.keys(VIEWS).map((key) => [key, given.value ? chosenMatches(given.value.matches, reviews.value, queue.value, key).length : 0])));

/** The list stays as it was when it was chosen, so that a match does not vanish once it is reviewed. */
const list = shallowRef([]);
watch(
    [ready, queue, view],
    ([now], [before] = []) => {
        if (!now) {
            return;
        }
        list.value = chosenMatches(given.value.matches, reviews.value, queue.value, view.value);
        if (before && !list.value.includes(props.id)) {
            emit('select', list.value[0] ?? '');
        }
    },
    { immediate: true },
);

const current = computed(() => props.id || list.value[0]);
const match = computed(() => given.value?.matches.find(({ sample }) => sample === current.value));
const group = computed(() => ({ id: current.value, unknown: true, samples: props.samples.filter(({ id }) => id === current.value) }));
const review = computed(() => reviews.value[current.value]);
const origin = computed(() => originOf(match.value));
const at = computed(() => list.value.indexOf(current.value));
const previous = computed(() => list.value[at.value - 1]);
const next = computed(() => list.value[at.value + 1]);
const place = computed(() => (at.value < 0 ? 'Not in this list' : `${(at.value + 1).toLocaleString()} of ${list.value.length.toLocaleString()}`));

function onReviewed(found) {
    given.value = { ...given.value, reviews: { ...reviews.value, [current.value]: found } };
}

watch(current, () => {
    scroller.value?.scrollTo(0, 0);
    window.scrollTo(0, 0); // on a phone the whole page scrolls
});

function onKey(event) {
    const typing = event.target.closest?.('input, textarea, select, canvas, dialog, [contenteditable]');
    if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey || typing || document.querySelector('.nmrium-host:hover, dialog[open]')) {
        return; // NMRium and the editor have keys of their own
    }
    const to = { ArrowRight: next.value, ArrowLeft: previous.value }[event.key];
    if (to && ready.value) {
        emit('select', to);
    }
}

watch(
    () => props.showNames,
    async (shows) => {
        if (!shows || given.value) {
            return;
        }
        try {
            given.value = await loadMatches();
        } catch (e) {
            failed.value = e.message;
        }
    },
    { immediate: true },
);
onMounted(() => window.addEventListener('keydown', onKey));
onBeforeUnmount(() => window.removeEventListener('keydown', onKey));
</script>
