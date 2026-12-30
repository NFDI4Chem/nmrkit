<template>
    <div class="space-y-4">
        <div class="flex flex-wrap items-center gap-1">
            <h2 class="text-lg font-bold">Proposed structures of unidentified samples</h2>
            <InfoTip about="these runs">
                <p>The compounds of these samples are not known. AILSA proposed the structures from the spectra and the molecular formula, so there is nothing to compare them with.</p>
                <p>The formulas given to AILSA were read from the papers, and some were read wrongly. Where a proposed structure has another formula, the card shows both.</p>
                <p v-if="found.about">{{ found.about }}</p>
                <p>Spectroscopists confirm or reject them. A structure is confirmed when {{ NEEDED }} people find it correct and nobody finds it incorrect. Neither the proposals nor the verdicts change the dataset.</p>
            </InfoTip>
            <p class="w-full text-sm text-gray-600">Open a run, compare the structure with the spectra, and say whether it is correct. {{ found.runs.length }} of {{ found.planned }} runs finished.</p>
        </div>
        <div class="flex flex-wrap items-center gap-2" role="group" aria-label="State">
            <button v-for="{ key, label, count } in filtersOf(found.runs, reviews)" :key="key" type="button" class="chip" :class="{ 'chip-on': filter === key }" :aria-pressed="filter === key" @click="filter = key">{{ label }} {{ count }}</button>
        </div>
        <p v-if="!shown.length" class="p-10 text-center text-sm text-gray-600">Nothing here.</p>
        <ul class="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5">
            <li v-for="{ run, other } in cards" :key="run.case">
                <a :href="`#ailsa/${run.case}`" class="block h-full rounded-lg border border-gray-200 bg-white p-3 hover:border-teal-600">
                    <span v-if="run.proposed" class="flex h-24 items-center justify-center [&>svg]:h-full [&>svg]:w-full" v-html="thumbnail(run.proposed)"></span>
                    <span v-else class="flex h-24 items-center justify-center text-xs text-gray-500">No structure proposed</span>
                    <span class="mt-2 flex justify-between gap-2 text-sm font-semibold">{{ run.case }} <span class="font-normal">{{ formatFormula(other || run.formula) }}</span></span>
                    <span class="mt-1 inline-block rounded px-1.5 py-0.5 text-xs font-semibold" :class="STATES[stateOf(run, reviews[run.case])].chip">{{ stateLabel(run, reviews[run.case]) }}</span>
                    <span v-if="other" class="mt-1 block text-xs text-amber-800">Formula given: {{ formatFormula(run.formula) }}</span>
                    <span v-if="run.proposed && run.confidence" class="mt-1 block text-xs text-gray-600">AILSA’s confidence: {{ run.confidence }}</span>
                </a>
            </li>
        </ul>
    </div>
</template>

<script setup>
/** AILSA's runs on samples whose compound is not known, for spectroscopists to confirm. */
import { computed } from 'vue';
import { formatFormula } from '@viewer/bag/chem.js';
import InfoTip from './InfoTip.vue';
import { chosenProposals, filtersOf, NEEDED, otherFormula, stateLabel, STATES, stateOf } from './reviewing.js';
import { thumbnail } from './structure.js';

const props = defineProps({
    /** From the server: { runs, planned, about }. */
    found: { type: Object, required: true },
    /** What people said, by run. */
    reviews: { type: Object, required: true },
});
const filter = defineModel('filter', { type: String, required: true });
const shown = computed(() => chosenProposals(props.found.runs, props.reviews, filter.value));
const cards = computed(() => shown.value.map((run) => ({ run, other: otherFormula(run) })));
</script>
