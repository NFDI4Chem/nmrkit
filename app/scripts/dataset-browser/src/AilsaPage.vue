<template>
    <main class="flex min-h-0 min-w-0 flex-1 flex-col lg:overflow-y-auto">
        <p v-if="!showNames" class="p-6 text-sm text-gray-700">Turn on <b>Names</b> at the top: this page shows the structures.</p>
        <p v-else-if="error" role="alert" class="p-6 text-sm text-red-700">{{ error }}</p>
        <p v-else-if="!found" class="p-6 text-sm text-gray-500">Loading…</p>

        <template v-else-if="caseId">
            <div class="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-gray-200 bg-white px-4 py-2 text-sm">
                <a href="#ailsa" class="font-semibold text-teal-700 hover:underline">← All runs</a>
                <template v-if="run">
                    <h2 class="font-bold">{{ run.case }}</h2>
                    <span class="rounded px-1.5 py-0.5 text-xs font-semibold" :class="RESULTS[run.result].chip">{{ labelOf(run) }}</span>
                    <span><template v-for="(part, i) in formulaParts(run.formula)" :key="i"><sub v-if="/\d/.test(part)">{{ part }}</sub><template v-else>{{ part }}</template></template></span>
                    <span class="text-gray-600">{{ run.minutes }} min</span>
                    <a :href="`#${run.compound}`" class="font-semibold text-teal-700 hover:underline">Compound</a>
                    <nav class="ml-auto flex gap-3" aria-label="Runs">
                        <a v-if="before" :href="`#ailsa/${before.case}`" class="font-semibold text-teal-700 hover:underline" :aria-label="`Previous run, ${before.case}`">‹ {{ before.case }}</a>
                        <a v-if="after" :href="`#ailsa/${after.case}`" class="font-semibold text-teal-700 hover:underline" :aria-label="`Next run, ${after.case}`">{{ after.case }} ›</a>
                    </nav>
                </template>
            </div>
            <p v-if="!run" class="p-10 text-center text-sm text-gray-600">There is no finished run {{ caseId }}.</p>
            <template v-else>
                <div class="grid gap-3 border-b border-gray-200 bg-white px-4 py-3 sm:grid-cols-2">
                    <figure v-for="each in [{ name: 'True structure', smiles: run.smiles }, { name: 'AILSA’s answer', smiles: run.proposed }]" :key="each.name" class="rounded-lg border border-gray-200 p-2">
                        <figcaption class="text-xs font-semibold text-gray-600">{{ each.name }}</figcaption>
                        <div v-if="each.smiles" class="mx-auto h-40 max-w-sm [&>svg]:h-full [&>svg]:w-full" v-html="drawn(each.smiles)"></div>
                        <p v-else class="flex h-40 items-center justify-center text-sm text-gray-500">None</p>
                    </figure>
                </div>
                <iframe v-if="run.page" :key="run.case" :src="`/api/ailsa/${run.case}.html`" sandbox="allow-scripts" class="min-h-[85vh] w-full flex-1 border-0 bg-white" :title="`AILSA's page of ${run.case}`"></iframe>
                <p v-else class="p-6 text-sm text-gray-600">AILSA made no page of this run.</p>
            </template>
        </template>

        <div v-else class="mx-auto w-full max-w-7xl space-y-4 p-4">
            <div class="flex items-center gap-1">
                <h2 class="whitespace-nowrap text-lg font-bold">AILSA runs</h2>
                <InfoTip about="the runs">
                    <p>AILSA finds the structure of an unknown compound from its NMR spectra. Agents choose the constraints, and the program LSD generates the structures that meet them.</p>
                    <p v-if="found.about">{{ found.about }}</p>
                    <p>A structure counts as right if its constitution is that of the compound in the dataset, or a tautomer of it. Stereochemistry is not compared.</p>
                    <p>Sizes count the atoms other than hydrogen.</p>
                </InfoTip>
                <span v-if="found.title" class="ml-1 text-sm text-gray-600">{{ found.title }}</span>
            </div>

            <dl class="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <div v-for="fact in facts" :key="fact.name" class="rounded-lg border border-gray-200 bg-white px-4 py-3">
                    <dd class="text-2xl font-bold tabular-nums">{{ fact.value }}</dd>
                    <dt class="text-xs text-gray-600">{{ fact.name }}</dt>
                </div>
            </dl>

            <section v-if="runs.length" class="rounded-lg border border-gray-200 bg-white p-4" aria-label="Results by size">
                <div v-for="size in bySize(runs)" :key="size.label" class="grid grid-cols-[6.5rem_minmax(0,1fr)_2.5rem] items-center gap-3 py-1 text-sm">
                    <span class="text-gray-700">{{ size.label }}</span>
                    <span class="flex h-5 gap-0.5 overflow-hidden rounded" role="img" :aria-label="size.results.map((r) => `${RESULTS[r.key].label}: ${r.count}`).join(', ')">
                        <span v-for="r in size.results" :key="r.key" class="flex items-center justify-center text-xs font-semibold text-white" :style="{ flex: r.count, background: RESULTS[r.key].color }" :title="`${RESULTS[r.key].label}: ${r.count}`">{{ r.count }}</span>
                    </span>
                    <span class="text-right tabular-nums text-gray-600">{{ size.count }}</span>
                </div>
            </section>

            <div class="flex flex-wrap items-center gap-2" role="group" aria-label="Result">
                <button type="button" class="chip" :class="{ 'chip-on': !result }" :aria-pressed="!result" @click="result = ''">All {{ runs.length }}</button>
                <button v-for="{ key, count } in countResults(runs)" :key="key" type="button" class="chip" :class="{ 'chip-on': result === key }" :aria-pressed="result === key" @click="result = key">{{ RESULTS[key].label }} {{ count }}</button>
                <select v-model="order" class="field !mt-0 ml-auto !w-auto !py-1" aria-label="Order">
                    <option value="case">By number</option>
                    <option value="size">Largest first</option>
                    <option value="time">Longest first</option>
                </select>
            </div>

            <ul class="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5">
                <li v-for="each in shown" :key="each.case">
                    <a :href="`#ailsa/${each.case}`" class="block h-full rounded-lg border border-gray-200 bg-white p-3 hover:border-teal-600">
                        <span class="flex h-24 items-center justify-center [&>svg]:h-full [&>svg]:w-full" v-html="thumbnail(each.smiles)"></span>
                        <span class="mt-2 flex items-center justify-between gap-2 text-sm font-semibold">{{ each.case }} <span class="rounded px-1.5 py-0.5 text-xs" :class="RESULTS[each.result].chip">{{ labelOf(each) }}</span></span>
                        <span class="mt-0.5 flex justify-between gap-2 text-xs text-gray-600">
                            <span><template v-for="(part, i) in formulaParts(each.formula)" :key="i"><sub v-if="/\d/.test(part)">{{ part }}</sub><template v-else>{{ part }}</template></template></span>
                            <span>{{ Math.round(each.minutes) }} min</span>
                        </span>
                    </a>
                </li>
            </ul>
        </div>
    </main>
</template>

<script setup>
/** What AILSA made of our spectra: all finished runs, and for each one AILSA's own page below the true structure. */
import { computed, ref, shallowRef, watch } from 'vue';
import InfoTip from './InfoTip.vue';
import { bySize, chosen, countResults, formulaParts, median, RESULTS, share } from './ailsa.js';
import { loadAilsa } from './api.js';
import { atomPlaces, closeUp, structureSvg, thumbnail } from './structure.js';

const props = defineProps({
    /** The run in the address; empty for the list. */
    caseId: { type: String, default: '' },
    showNames: { type: Boolean, required: true },
});

const found = shallowRef(null);
const error = ref(null);
const result = ref('');
const order = ref('case');

const runs = computed(() => found.value?.runs ?? []);
const shown = computed(() => chosen(runs.value, result.value, order.value));
const run = computed(() => runs.value.find((r) => r.case === props.caseId));
const place = computed(() => shown.value.indexOf(run.value));
const before = computed(() => shown.value[place.value - 1]);
const after = computed(() => (place.value < 0 ? undefined : shown.value[place.value + 1]));
const facts = computed(() => {
    const right = runs.value.filter((r) => r.result === 'first').length;

    return [
        { name: 'runs finished', value: `${runs.value.length} of ${found.value.planned ?? runs.value.length}` },
        { name: 'right', value: right },
        { name: 'share right', value: share(right, runs.value.length) },
        { name: 'minutes, median', value: runs.value.length ? Math.round(median(runs.value.map((r) => r.minutes))) : '–' },
    ];
});

const labelOf = ({ result: key, rank }) => (key === 'lower' ? `Right, place ${rank}` : RESULTS[key].label);

function drawn(smiles) {
    const svg = structureSvg(smiles, 360, 160);

    return svg.replace(/viewBox="[^"]*"/, `viewBox="${closeUp(atomPlaces(svg), 360, 160)}"`);
}

watch(
    () => props.showNames,
    async (shows) => {
        if (!shows) {
            found.value = null;

            return;
        }
        try {
            error.value = null;
            found.value = await loadAilsa();
        } catch (e) {
            error.value = e.message;
        }
    },
    { immediate: true },
);
</script>
