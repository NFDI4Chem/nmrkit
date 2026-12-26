<template>
    <aside class="flex min-h-0 flex-col bg-white" aria-label="Samples">
        <div class="space-y-2 border-b border-gray-200 p-3">
            <div class="grid grid-cols-2 rounded-md bg-gray-100 p-0.5 text-sm" role="group" aria-label="List by">
                <button
                    v-for="option in ['samples', 'compounds']"
                    :key="option"
                    type="button"
                    class="rounded px-2 py-1 capitalize"
                    :class="view === option ? 'bg-white font-semibold shadow-sm' : 'text-gray-600 hover:text-gray-900'"
                    :aria-pressed="view === option"
                    @click="view = option"
                >
                    {{ option }}
                </button>
            </div>
            <input
                v-model="filter.text"
                type="search"
                class="field"
                :placeholder="answers ? 'Search id, compound, CAS, pulse program' : 'Search id, solvent, pulse program'"
                aria-label="Search samples"
            />
            <div v-if="structure" class="flex items-center gap-2 rounded-md border border-teal-600 bg-teal-50 p-1.5 text-xs">
                <span class="shrink-0" v-html="queryPicture"></span>
                <span class="min-w-0 flex-1">Compounds that {{ MODES[structure.mode] }}</span>
                <button type="button" class="font-semibold text-teal-700 hover:underline" @click="searching = true">Edit</button>
                <button type="button" class="font-semibold text-teal-700 hover:underline" @click="structure = null">Clear</button>
            </div>
            <button v-else-if="groups.length" type="button" class="w-full rounded-md border border-gray-300 px-2.5 py-1.5 text-left text-sm hover:border-teal-600" @click="searching = true">
                Search by structure…
            </button>
            <StructureSearch v-if="searching" :last="structure" @close="searching = false" @found="show" />
            <div class="grid grid-cols-2 gap-2">
                <select v-model="filter.nuclei" class="field" aria-label="Spectrum">
                    <option value="">Any spectrum</option>
                    <option v-for="c in nuclei" :key="c.value" :value="c.value">{{ c.value }} ({{ c.count }})</option>
                </select>
                <select v-model="filter.solvent" class="field" aria-label="Solvent">
                    <option value="">Any solvent</option>
                    <option v-for="c in solvents" :key="c.value" :value="c.value">{{ c.value }} ({{ c.count }})</option>
                </select>
            </div>
            <select v-if="collections.length" v-model="filter.collection" class="field" aria-label="Collection">
                <option value="">All collections</option>
                <option v-for="c in collections" :key="c.value" :value="c.value">{{ collectionName(c.value) }} ({{ c.count }})</option>
            </select>
            <select v-if="view === 'compounds'" v-model="filter.several" class="field" aria-label="Number of samples">
                <option value="">Any number of samples</option>
                <option value="samples">Several samples</option>
                <option value="collections">In several collections</option>
            </select>
            <select v-model="filter.described" class="field" aria-label="Added metadata">
                <option value="">With or without metadata</option>
                <option value="no">No metadata added yet</option>
                <option value="yes">Metadata added</option>
            </select>
            <p class="text-xs text-gray-500" aria-live="polite">
                {{ loading ? 'Loading samples…' : summary }}
            </p>
        </div>
        <ul class="min-h-0 flex-1 overflow-y-auto">
            <template v-if="view === 'samples'">
                <li v-for="sample in shown.slice(0, limit)" :key="sample.id" class="border-b border-gray-100">
                    <SampleRow :sample="sample" :name="answers ? answers.samples[sample.id]?.compound_name || 'No name' : ''" :selected="sample.id === selected" @select="$emit('select', $event)" />
                </li>
            </template>
            <template v-else>
                <li v-for="group in shown.slice(0, limit)" :key="group.id" class="border-b border-gray-100">
                    <button type="button" class="flex w-full items-baseline gap-2 px-3 py-2 text-left hover:bg-gray-50" :aria-expanded="opened.has(group.id)" @click="toggle(group.id)">
                        <span class="w-3 shrink-0 text-xs text-gray-500" aria-hidden="true">{{ opened.has(group.id) ? '▾' : '▸' }}</span>
                        <span class="min-w-0 flex-1">
                            <span class="block text-sm font-semibold [overflow-wrap:anywhere]" :class="{ 'font-mono': group.id && !compoundOf(group)?.name }">
                                {{ group.id ? compoundOf(group)?.name || group.id : 'No known compound' }}
                            </span>
                            <span v-if="compoundOf(group)" class="block text-xs text-gray-500">
                                {{ [compoundOf(group).formula, compoundOf(group).cas].filter(Boolean).join(' · ') }}
                            </span>
                            <span v-if="compoundOf(group)?.review" class="block text-xs text-amber-800 [overflow-wrap:anywhere]">To check: {{ compoundOf(group).review }}</span>
                        </span>
                        <span class="shrink-0 text-right text-xs text-gray-500">
                            <span v-if="similarity(group) !== undefined" class="block">{{ Math.round(similarity(group) * 100) }}% similar</span>
                            {{ group.samples.length }} {{ group.samples.length === 1 ? 'sample' : 'samples' }}</span>
                    </button>
                    <div v-if="opened.has(group.id)" class="border-l-4 border-gray-200 bg-white">
                        <div v-if="compoundOf(group)" class="flex justify-center" v-html="moleculeSvg(compoundOf(group).smiles, 240, 140)"></div>
                        <SampleRow
                            v-for="sample in group.samples"
                            :key="sample.id"
                            :sample="sample"
                            :name="answers && !group.id ? answers.samples[sample.id]?.compound_name : ''"
                            :selected="sample.id === selected"
                            @select="$emit('select', $event)"
                        />
                    </div>
                </li>
                <li v-if="!loading && !groups.length" class="p-3 text-sm text-gray-500">
                    There is no compound table in original/compound-samples.csv yet.
                </li>
            </template>
            <li v-if="shown.length > limit" class="p-3">
                <button type="button" class="text-sm font-medium text-teal-600 hover:underline" @click="limit += PAGE">
                    Show {{ Math.min(PAGE, shown.length - limit) }} more
                </button>
            </li>
        </ul>
    </aside>
</template>

<script setup>
import { computed, reactive, ref, shallowRef, watch } from 'vue';
import { Molecule } from 'openchemlib';
import { moleculeSvg } from '@viewer/bag/chem.js';
import SampleRow from './SampleRow.vue';
import { collectionName } from './collections.js';
import StructureSearch from './StructureSearch.vue';
import { MODES, choices, filterGroups, filterSamples } from './filters.js';

const props = defineProps({
    samples: { type: Array, required: true },
    groups: { type: Array, required: true },
    answers: { type: Object, default: null },
    selected: { type: String, default: null },
    loading: { type: Boolean, default: false },
});

defineEmits(['select']);

const PAGE = 200; // thousands of rows at once make every search slow
const view = ref('samples');
const limit = ref(PAGE);
const opened = reactive(new Set());
const searching = ref(false);
const structure = shallowRef(null); // the last structure search: { structure, mode, found }
const filter = reactive({ text: '', collection: '', nuclei: '', solvent: '', described: '', several: '' });
const nuclei = computed(() => choices(props.samples, 'nuclei'));
const solvents = computed(() => choices(props.samples, 'solvent'));
const collections = computed(() => choices(props.samples, 'collection'));
const queryPicture = computed(() => {
    try {
        return Molecule.fromSmiles(structure.value.structure).toSVG(70, 45, undefined, { suppressChiralText: true, suppressCIPParity: true, suppressESR: true });
    } catch {
        return ''; // a SMARTS
    }
});
const foundCompounds = computed(() => structure.value && new Map(structure.value.found.map((f, index) => [f.compound, index])));
const foundSamples = computed(
    () => structure.value && new Set(props.groups.filter((g) => foundCompounds.value.has(g.id)).flatMap((g) => g.samples.map((s) => s.id))),
);
const shown = computed(() =>
    view.value === 'samples'
        ? filterSamples(props.samples, filter, props.answers, foundSamples.value)
        : filterGroups(props.groups, filter, props.answers, foundCompounds.value),
);
const summary = computed(() => {
    if (view.value === 'samples') {
        return `${shown.value.length} of ${props.samples.length} samples`;
    }
    const known = (groups) => groups.filter((g) => g.id).length;

    return `${known(shown.value)} of ${known(props.groups)} compounds`;
});
const compoundOf = (group) => props.answers?.compounds[group.id];
const similarity = (group) => structure.value?.found[foundCompounds.value.get(group.id)]?.similarity;
const toggle = (id) => (opened.has(id) ? opened.delete(id) : opened.add(id));
function show(result) {
    structure.value = result;
    view.value = 'compounds';
}
watch([filter, view, structure], () => (limit.value = PAGE));
</script>
