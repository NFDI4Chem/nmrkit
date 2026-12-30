<template>
    <aside ref="root" class="flex min-h-0 flex-col bg-white lg:max-h-none" :class="[filtering ? 'max-h-[85vh]' : 'max-h-80', { 'max-lg:h-80': loading }]" aria-label="Compounds">
        <div class="flex min-h-0 shrink-0 flex-col gap-2 border-b border-gray-200 p-3">
            <div class="flex items-center gap-2">
                <div class="relative min-w-0 flex-1">
                    <AppIcon name="search" class="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 text-gray-400" />
                    <input
                        ref="field"
                        v-model="typed"
                        type="search"
                        class="field !mt-0 !pl-8"
                        placeholder="Search compounds"
                        aria-label="Search compounds"
                        :title="answers ? 'Name, formula, CAS number, id, solvent or pulse program' : 'Id, solvent or pulse program'"
                    />
                </div>
                <button v-if="foldable" ref="button" type="button" class="fold" aria-label="Hide the list of compounds" title="Hide the list of compounds" aria-expanded="true" data-collapse @click="$emit('fold')">«</button>
            </div>
            <div v-if="structure" class="flex items-center gap-2 rounded-md border border-teal-600 bg-teal-50 p-1.5 text-xs">
                <span class="shrink-0" v-html="structureSvg(structure.structure, 70, 45)"></span>
                <span class="min-w-0 flex-1">{{ MODES[structure.mode] }}</span>
                <button type="button" class="font-semibold text-teal-700 hover:underline" @click="searching = true">Edit</button>
                <button type="button" class="font-semibold text-teal-700 hover:underline" @click="structure = null">Clear</button>
            </div>
            <div class="flex gap-2">
                <button v-if="!structure && (loading || groups.length)" type="button" :disabled="loading" class="chip flex flex-1 items-center justify-center gap-1.5 !py-1.5" title="Search by structure" @click="searching = true">
                    <AppIcon name="structure" class="text-gray-500" />Structure
                </button>
                <button type="button" class="chip flex flex-1 items-center justify-center gap-1.5 !py-1.5" :class="{ '!border-teal-600 bg-teal-50': filtering || active.length }" :aria-expanded="filtering" @click="filtering = !filtering">
                    <AppIcon name="filters" :class="filtering || active.length ? 'text-teal-700' : 'text-gray-500'" />Filters
                    <span v-if="active.length" class="rounded-full bg-teal-600 px-1.5 text-xs font-semibold leading-5 text-white">{{ active.length }}</span>
                    <AppIcon name="down" class="!h-3.5 !w-3.5 text-gray-400 transition-transform" :class="{ 'rotate-180': filtering }" />
                </button>
            </div>
            <StructureSearch v-if="searching" :last="structure" @close="searching = false" @found="structure = $event" />
            <FilterPanel v-if="filtering" v-model="filter" v-model:show-names="showNames" class="max-h-[45vh] overflow-y-auto" :groups="panel" />
            <div v-if="active.length" class="flex flex-wrap items-center gap-1.5 text-xs">
                <template v-if="!filtering">
                    <button v-for="{ key, icon, text } in active" :key="key" type="button" class="flex max-w-full items-center gap-1 rounded-full bg-teal-50 py-0.5 pl-2 pr-1.5 font-medium text-teal-800 hover:bg-teal-100" :aria-label="`Remove the filter ${text}`" @click="filter[key] = ''">
                        <AppIcon :name="icon" class="!h-3.5 !w-3.5" /><span class="truncate">{{ text }}</span><AppIcon name="close" class="!h-3 !w-3" />
                    </button>
                </template>
                <button type="button" class="ml-auto font-semibold text-teal-700 hover:underline" @click="clear">Clear {{ active.length > 1 ? 'all' : 'filter' }}</button>
            </div>
            <div class="flex items-center justify-between gap-2 text-xs text-gray-500">
                <p aria-live="polite">{{ loading ? 'Loading…' : summary }}</p>
                <button v-if="!showNames" type="button" class="ml-auto shrink-0 font-semibold text-teal-700 hover:underline" @click="showNames = true">Show names</button>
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
                        <NewBadge :sample="newestOf(group)" />
                        <span class="block text-xs text-gray-500">{{ details(group) }}</span>
                        <span v-if="similarity(group) !== undefined" class="block text-xs font-medium text-teal-700">{{ Math.round(similarity(group) * 100) }}% similar</span>
                        <span v-if="compoundOf(group)?.review" class="block text-xs text-amber-800" :title="compoundOf(group).review">Needs review</span>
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
import AppIcon from './AppIcon.vue';
import FilterPanel from './FilterPanel.vue';
import StructureSearch from './StructureSearch.vue';
import ThumbIcon from './ThumbIcon.vue';
import NewBadge from './NewBadge.vue';
import { MODES, NEWS, REVIEW, choices, filterGroups, isReviewed, newSamples, newestOf, unknownName, voters } from './filters.js';
import { written } from './solvents.js';
import { isotopes } from './spectra.js';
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

/** Whether names and structures are shown, here and on the other pages. */
const showNames = defineModel('showNames', { type: Boolean, required: true });
const button = ref(null);
const root = ref(null);
const field = ref(null);
defineExpose({
    focus: () => button.value?.focus(),
    search: () => field.value.focus(),
    draw: () => (searching.value = true),
    /** The start page shows one part of the dataset. */
    narrow(key, value) {
        clear();
        filter[key] = value;
        root.value.scrollIntoView({ block: 'nearest' }); // on a phone the list stands above
    },
});

const PAGE = 100; // thousands of rows at once make every search slow
const from = ref(0); // the first row that is drawn
const limit = ref(PAGE);
const searching = ref(false);
const filtering = ref(false);
const structure = shallowRef(null); // the last structure search: { structure, mode, found }
const filter = reactive({ text: '', collection: '', nuclei: '', solvent: '', described: '', news: '', several: '', check: '', assigned: '', calculated: '', vote: '' });
const typed = ref('');
let waiting = null;
watch(typed, (text) => {
    clearTimeout(waiting); // the list is drawn after the last key, not after each
    waiting = setTimeout(() => (filter.text = text), 150);
});
const foundCompounds = computed(() => structure.value && new Map(structure.value.found.map((f, index) => [f.compound, index])));
const shown = computed(() => filterGroups(props.groups, filter, props.answers, foundCompounds.value, props.review));
const known = computed(() => props.groups.filter((g) => !g.unknown));
const reviewed = (key) => REVIEW[key].choices.map(([value, label]) => ({ value, label, count: known.value.filter((g) => isReviewed(props.review, g.id, key, value)).length }));
const inSamples = (key, name = String) => choices(props.samples, key).map(({ value, count }) => ({ value, label: name(value), count }));
/** The samples that are new, by what is new about them. */
const news = computed(() => newSamples(props.groups));
/** The filters, those that belong together in one group. */
const panel = computed(() => [
    {
        title: 'Spectra',
        fields: [
            { key: 'nuclei', icon: 'spectrum', label: 'Spectrum', choices: inSamples('nuclei', (value) => isotopes(value).replace('-', '–')) },
            { key: 'solvent', icon: 'solvent', label: 'Solvent', choices: inSamples('solvent', written) },
        ],
    },
    {
        title: 'Review',
        fields: [
            { key: 'check', icon: 'check', label: 'Quick check', choices: reviewed('check') },
            { key: 'assigned', icon: 'assigned', label: 'Assignment', choices: reviewed('assigned') },
            { key: 'calculated', icon: 'spectrum', label: 'Calculated', choices: reviewed('calculated') },
            { key: 'vote', icon: 'vote', label: 'Votes', choices: reviewed('vote') },
        ],
    },
    {
        title: 'Samples',
        fields: [
            { key: 'news', icon: 'news', label: 'New data', choices: Object.entries(NEWS).map(([value, label]) => ({ value, label, count: news.value[value].size })) },
            { key: 'collection', icon: 'collection', label: 'Source', choices: inSamples('collection', collectionName) },
            { key: 'several', icon: 'several', label: 'Number', choices: [{ value: 'samples', label: 'Several samples' }, { value: 'collections', label: 'Several sources' }] },
            { key: 'described', icon: 'described', label: 'Metadata', choices: [{ value: 'yes', label: 'Added' }, { value: 'no', label: 'None added' }] },
        ],
    },
]);
const active = computed(() =>
    panel.value
        .flatMap(({ fields }) => fields)
        .filter(({ key }) => filter[key])
        .map(({ key, icon, label, choices: values }) => ({ key, icon, text: ['described', 'assigned', 'check'].includes(key) ? `${label}: ${values.find((c) => c.value === filter[key])?.label}` : (values.find((c) => c.value === filter[key])?.label ?? filter[key]) })),
);
function clear() {
    for (const { key } of active.value) {
        filter[key] = '';
    }
}
const downs = computed(() => known.value.filter((g) => isReviewed(props.review, g.id, 'vote', 'down')).length);
const summary = computed(() => {
    const known = (groups) => groups.filter((g) => !g.unknown).length;
    const unknown = shown.value.length - known(shown.value);
    const [some, total] = [known(shown.value), known(props.groups)];
    const number = (value) => value.toLocaleString('en');

    return `${some === total ? '' : `${number(some)} of `}${number(total)} compounds${unknown ? ` · ${number(unknown)} unidentified samples` : ''}`;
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
