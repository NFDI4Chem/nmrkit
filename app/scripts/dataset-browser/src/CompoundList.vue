<template>
    <aside class="flex min-h-0 flex-col bg-white" aria-label="Compounds">
        <div class="space-y-2 border-b border-gray-200 p-3">
            <div class="flex items-center gap-2">
                <input
                    v-model="typed"
                    type="search"
                    class="field !mt-0"
                    placeholder="Search compounds"
                    aria-label="Search compounds"
                    :title="answers ? 'Name, formula, CAS number, id, solvent or pulse program' : 'Id, solvent or pulse program'"
                />
                <button v-if="foldable" ref="button" type="button" class="fold" aria-label="Hide the list of compounds" title="Hide the list of compounds" aria-expanded="true" data-collapse @click="$emit('fold')">«</button>
            </div>
            <div v-if="structure" class="flex items-center gap-2 rounded-md border border-teal-600 bg-teal-50 p-1.5 text-xs">
                <span class="shrink-0" v-html="structureSvg(structure.structure, 70, 45)"></span>
                <span class="min-w-0 flex-1">{{ MODES[structure.mode] }}</span>
                <button type="button" class="font-semibold text-teal-700 hover:underline" @click="searching = true">Edit</button>
                <button type="button" class="font-semibold text-teal-700 hover:underline" @click="structure = null">Clear</button>
            </div>
            <div class="flex gap-2">
                <button v-if="!structure && groups.length" type="button" class="flex-1 rounded-md border border-gray-300 px-2.5 py-1.5 text-sm hover:border-teal-600" title="Search by structure" @click="searching = true">
                    Structure
                </button>
                <button type="button" class="flex-1 rounded-md border border-gray-300 px-2.5 py-1.5 text-sm hover:border-teal-600" :aria-expanded="filtering" @click="filtering = !filtering">
                    Filters{{ filters ? ` (${filters})` : '' }} <span aria-hidden="true">{{ filtering ? '▴' : '▾' }}</span>
                </button>
            </div>
            <StructureSearch v-if="searching" :last="structure" @close="searching = false" @found="structure = $event" />
            <div v-if="filtering" class="grid grid-cols-2 gap-2 [&>select]:!px-1.5 [&>select]:!text-[13px]">
                <select v-for="{ key, any, choices: values } in reviews" :key="key" v-model="filter[key]" class="field !mt-0" :aria-label="any.replace('Any ', '')">
                    <option value="">{{ any }}</option>
                    <option v-for="c in values" :key="c.value" :value="c.value">{{ c.label }} ({{ c.count }})</option>
                </select>
                <select v-model="filter.nuclei" class="field !mt-0" aria-label="Spectrum">
                    <option value="">Any spectrum</option>
                    <option v-for="c in nuclei" :key="c.value" :value="c.value">{{ c.value }} ({{ c.count }})</option>
                </select>
                <select v-model="filter.solvent" class="field !mt-0" aria-label="Solvent">
                    <option value="">Any solvent</option>
                    <option v-for="c in solvents" :key="c.value" :value="c.value">{{ c.value }} ({{ c.count }})</option>
                </select>
                <select v-if="collections.length" v-model="filter.collection" class="field !mt-0" aria-label="Collection">
                    <option value="">Any collection</option>
                    <option v-for="c in collections" :key="c.value" :value="c.value">{{ collectionName(c.value) }} ({{ c.count }})</option>
                </select>
                <select v-model="filter.several" class="field !mt-0" aria-label="Number of samples">
                    <option value="">Any samples</option>
                    <option value="samples">Several samples</option>
                    <option value="collections">Several collections</option>
                </select>
                <select v-model="filter.described" class="field !mt-0" aria-label="Added metadata">
                    <option value="">Any metadata</option>
                    <option value="no">Without metadata</option>
                    <option value="yes">With metadata</option>
                </select>
            </div>
            <div class="flex items-center justify-between gap-2 text-xs text-gray-500">
                <p aria-live="polite">{{ loading ? 'Loading…' : summary }}</p>
                <button
                    v-if="downs || filter.vote === 'down'"
                    type="button"
                    class="chip flex shrink-0 items-center gap-1 !px-1.5 !py-0.5 !text-xs"
                    :class="{ 'chip-on': filter.vote === 'down' }"
                    :aria-pressed="filter.vote === 'down'"
                    :aria-label="`Only thumbs down (${downs})`"
                    title="Only compounds with thumbs down"
                    @click="filter.vote = filter.vote === 'down' ? '' : 'down'"
                >
                    <ThumbIcon down /> {{ downs }}
                </button>
            </div>
        </div>
        <ul ref="rows" class="min-h-0 flex-1 overflow-y-auto">
            <li v-if="from" class="p-3">
                <button type="button" class="text-sm font-medium text-teal-600 hover:underline" @click="showBefore">Show {{ Math.min(PAGE, from) }} before</button>
            </li>
            <li v-for="group in shown.slice(from, from + limit)" :key="group.id" class="border-b border-gray-100">
                <button
                    type="button"
                    class="flex w-full items-center gap-2.5 px-3 py-2 text-left"
                    :class="group.id === selected ? 'bg-teal-50' : 'hover:bg-gray-50'"
                    :aria-current="group.id === selected ? 'true' : undefined"
                    @click="$emit('select', group.id)"
                >
                    <span v-if="answers" class="flex h-16 w-24 shrink-0 items-center justify-center rounded border border-gray-200 bg-white" v-html="thumbnail(compoundOf(group)?.smiles)"></span>
                    <span class="min-w-0 flex-1">
                        <span class="line-clamp-2 text-sm font-semibold [overflow-wrap:anywhere]" :class="{ 'font-mono': !group.unknown && !compoundOf(group)?.name }">
                            {{ nameOf(group) }}
                        </span>
                        <span class="block text-xs text-gray-500">{{ details(group) }}</span>
                        <span v-if="similarity(group) !== undefined" class="block text-xs font-medium text-teal-700">{{ Math.round(similarity(group) * 100) }}% similar</span>
                        <span v-if="compoundOf(group)?.review" class="block text-xs text-amber-800" :title="compoundOf(group).review">To check</span>
                    </span>
                    <ThumbIcon v-if="voters(review.votes, group.id, 'down').length" down class="shrink-0 text-red-700" />
                    <ThumbIcon v-else-if="voters(review.votes, group.id, 'up').length" class="shrink-0 text-green-700" />
                </button>
            </li>
            <li v-if="shown.length > from + limit" class="p-3">
                <button type="button" class="text-sm font-medium text-teal-600 hover:underline" @click="limit += PAGE">
                    Show {{ Math.min(PAGE, shown.length - from - limit) }} more
                </button>
            </li>
        </ul>
    </aside>
</template>

<script setup>
import { computed, nextTick, reactive, ref, shallowRef, watch } from 'vue';
import { formatFormula } from '@viewer/bag/chem.js';
import { collectionName } from './collections.js';
import StructureSearch from './StructureSearch.vue';
import ThumbIcon from './ThumbIcon.vue';
import { MODES, REVIEW, choices, filterGroups, isReviewed, unknownName, voters } from './filters.js';
import { structureSvg, thumbnail } from './structure.js';

const props = defineProps({
    samples: { type: Array, required: true },
    groups: { type: Array, required: true },
    answers: { type: Object, default: null },
    selected: { type: String, default: null },
    loading: { type: Boolean, default: false },
    /** From the server, for each compound: { votes: who gave which, status: { check, assigned } }. */
    review: { type: Object, required: true },
    /** Whether the list can be folded away. */
    foldable: { type: Boolean, default: false },
});

const emit = defineEmits(['select', 'fold', 'around']);

const button = ref(null);
defineExpose({ focus: () => button.value?.focus() });

const PAGE = 100; // thousands of rows at once make every search slow
const from = ref(0); // the first row that is drawn
const limit = ref(PAGE);
const searching = ref(false);
const filtering = ref(false);
const structure = shallowRef(null); // the last structure search: { structure, mode, found }
const filter = reactive({ text: '', collection: '', nuclei: '', solvent: '', described: '', several: '', check: '', assigned: '', vote: '' });
const typed = ref('');
let waiting = null;
watch(typed, (text) => {
    clearTimeout(waiting); // the list is drawn after the last key, not after each
    waiting = setTimeout(() => (filter.text = text), 150);
});
const filters = computed(() => Object.entries(filter).filter(([name, value]) => name !== 'text' && value).length);
const nuclei = computed(() => choices(props.samples, 'nuclei'));
const solvents = computed(() => choices(props.samples, 'solvent'));
const collections = computed(() => choices(props.samples, 'collection'));
const foundCompounds = computed(() => structure.value && new Map(structure.value.found.map((f, index) => [f.compound, index])));
const shown = computed(() => filterGroups(props.groups, filter, props.answers, foundCompounds.value, props.review));
const reviews = computed(() => {
    const known = props.groups.filter((g) => !g.unknown);

    return Object.entries(REVIEW).map(([key, { any, choices: values }]) => ({
        key,
        any,
        choices: values.map(([value, label]) => ({ value, label, count: known.filter((g) => isReviewed(props.review, g.id, key, value)).length })),
    }));
});
const downs = computed(() => reviews.value.find(({ key }) => key === 'vote').choices.find(({ value }) => value === 'down').count);
const summary = computed(() => {
    const known = (groups) => groups.filter((g) => !g.unknown).length;
    const unknown = shown.value.length - known(shown.value);

    const [some, total] = [known(shown.value), known(props.groups)];

    return `${some === total ? '' : `${some} of `}${total} compounds${unknown ? ` · ${unknown} unknown samples` : ''}`;
});
const compoundOf = (group) => props.answers?.compounds[group.id];
const similarity = (group) => structure.value?.found[foundCompounds.value.get(group.id)]?.similarity;
function showBefore() {
    const more = Math.min(PAGE, from.value);
    from.value -= more;
    limit.value += more;
}
function nameOf(group) {
    if (group.unknown) {
        return unknownName(group, props.answers);
    }

    return compoundOf(group)?.name || group.id;
}
function details(group) {
    const { formula } = compoundOf(group) ?? {};
    const missing = group.samples.every((s) => s.missing) && 'no spectra';

    const samples = `${group.samples.length} ${group.samples.length === 1 ? 'sample' : 'samples'}`;

    return [formula && formatFormula(formula), group.unknown && group.id, samples, missing].filter(Boolean).join(' · ');
}
// Which compounds come before and after the open one. When a new vote takes it out of the list,
// its place still counts.
const rows = ref(null);
let last = 0;
watch(
    [shown, () => props.selected, () => props.answers],
    async ([list, selected, answers], [, before, answersBefore] = []) => {
        const at = list.findIndex((g) => g.id === selected);
        last = at < 0 ? Math.min(last, list.length) : at;
        emit('around', { previous: list[last - 1]?.id, next: list[at < 0 ? last : at + 1]?.id });
        if (at >= 0 && (selected !== before || answers !== answersBefore)) {
            // Names also change the order of the list.
            if (at < from.value || at >= from.value + limit.value) {
                from.value = Math.max(0, at - 5); // not all the rows up to it: thousands of drawings stop the page
                limit.value = PAGE;
            }
            await nextTick();
            rows.value?.querySelector('[aria-current]')?.scrollIntoView({ block: 'nearest' });
        }
    },
    { immediate: true },
);
watch([filter, structure], () => {
    from.value = 0;
    limit.value = PAGE;
});
</script>
