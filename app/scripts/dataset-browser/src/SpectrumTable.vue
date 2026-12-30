<template>
    <section aria-label="Spectra">
        <label v-if="samples.length > 1" class="flex items-center justify-end gap-2 border-b border-gray-100 px-3 py-1.5 text-xs text-gray-600">
            Group by
            <select v-model="by" class="field !mt-0 !w-auto !py-0.5 !text-xs">
                <option v-for="(name, key) in GROUPINGS" :key="key" :value="key">{{ name }}</option>
            </select>
        </label>
        <div class="max-h-64 overflow-auto">
            <table class="w-full text-sm">
                <thead class="sticky top-0 z-10 bg-gray-50 text-xs text-gray-700">
                    <tr>
                        <th scope="col" class="px-3 py-1.5 text-left font-semibold">
                            <button type="button" class="chip !py-0.5 !text-xs" :class="{ 'chip-on': shown.size === all.filter(canJoin).length }" @click="$emit('show', all)">Show all {{ all.length }}</button>
                        </th>
                        <th v-for="type in types" :key="type.title" scope="col" class="px-1 py-1 font-semibold">
                            <button type="button" class="rounded px-1.5 py-0.5 leading-tight hover:bg-teal-50 hover:text-teal-700" :title="`Show the ${type.title} spectra of all samples`" @click="$emit('show', type.spectra)">
                                {{ type.name }}<span v-if="type.nuclei && repeats(type)" class="block font-normal text-gray-500">{{ type.nuclei }}</span>
                            </button>
                        </th>
                    </tr>
                </thead>
                <tbody>
                    <template v-for="group in grouped" :key="group.key">
                        <tr v-if="group.name" class="border-t border-gray-200 bg-gray-50">
                            <th scope="colgroup" :colspan="types.length + 1" class="px-3 py-1 text-left text-xs">
                                <button type="button" class="font-bold hover:text-teal-700 hover:underline" :title="`Show the spectra of these samples: ${group.name}`" @click="$emit('show', group.samples.flatMap((s) => s.spectra))">{{ group.name }}</button>
                                <span class="ml-1.5 font-normal text-gray-500">{{ group.samples.length }} {{ group.samples.length === 1 ? 'sample' : 'samples' }}</span>
                            </th>
                        </tr>
                        <tr v-for="sample in group.samples" :key="sample.id" class="border-t border-gray-100">
                            <th scope="row" class="min-w-[8.5rem] max-w-[10rem] px-3 py-1 text-left font-normal">
                                <button type="button" class="group text-left leading-tight disabled:opacity-60" :disabled="!sample.spectra.length" :title="`Show the spectra of ${sample.id}`" @click="$emit('show', sample.spectra)">
                                    <span class="font-mono text-xs font-semibold group-hover:text-teal-700 group-hover:underline">{{ sample.id }}</span>
                                    <NewBadge class="ml-1.5" :sample="sample.row" />
                                    <span v-if="names[sample.id]" class="block text-xs text-gray-800 [overflow-wrap:anywhere]">{{ names[sample.id] }}</span>
                                    <span class="block text-xs text-gray-500">{{ sampleFacts(sample.row) }}</span>
                                </button>
                                <span v-if="sample.error" class="block text-xs text-red-700">{{ sample.error }}</span>
                            </th>
                            <td v-for="type in types" :key="type.title" class="px-1 py-1 text-center">
                                <span class="inline-flex gap-1">
                                    <button
                                        v-for="(spectrum, index) in type.bySample.get(sample.id)"
                                        :key="spectrum.key"
                                        type="button"
                                        class="mark"
                                        :class="{ 'mark-on': shown.has(spectrum), 'opacity-40': !canJoin(spectrum) }"
                                        :aria-pressed="shown.has(spectrum)"
                                        :aria-label="`${spectrum.title} ${spectrum.label} of ${sample.id}`"
                                        :title="`${spectrum.title}, folder ${showNames ? spectrum.place : spectrum.label}`"
                                        @click="$emit('show', [spectrum])"
                                    >
                                        <svg viewBox="0 0 20 14" class="h-3.5 w-5" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
                                            <path v-if="!spectrum.nuclei.includes('-')" d="M1 12h4l1.5-9L8 12h4l1.5-5 1.5 5h4" />
                                            <path v-else d="M4 3.5h.01M10 7h.01M16 10.5h.01M4 10.5h.01M16 3.5h.01" stroke-width="3.2" stroke-linecap="round" />
                                        </svg>
                                        <span v-if="type.bySample.get(sample.id).length > 1" class="text-xs leading-none">{{ index + 1 }}</span>
                                    </button>
                                </span>
                            </td>
                        </tr>
                    </template>
                </tbody>
            </table>
        </div>
    </section>
</template>

<script setup>
import { computed, ref } from 'vue';
import NewBadge from './NewBadge.vue';
import { collectionName } from './collections.js';
import { canJoin, groupSamples, sampleFacts, typesOf } from './spectra.js';

const props = defineProps({
    /** From openSamples. */
    samples: { type: Array, required: true },
    /** What the sources call the samples, where that is not the name of the compound. */
    names: { type: Object, default: () => ({}) },
    /** Whether folder names that may tell the compound can be shown. */
    showNames: { type: Boolean, default: true },
    /** The spectra on the screen, or on their way there. */
    shown: { type: Set, required: true },
});
defineEmits(['show']);

const GROUPINGS = { collection: 'Source', solvent: 'Solvent', none: 'None' };
const by = ref('collection');
const grouped = computed(() => (by.value === 'none' ? [{ key: '', samples: props.samples }] : groupSamples(props.samples, by.value).map((g) => ({ ...g, name: g.key ? (by.value === 'collection' ? collectionName(g.key) : g.key) : 'Not recorded' }))));
const all = computed(() => props.samples.flatMap((s) => s.spectra));
const types = computed(() => typesOf(all.value));
/** Whether only the nuclei tell a type from another one, such as HMBC to 13C and to 15N. */
const repeats = ({ name }) => types.value.filter((t) => t.name === name).length > 1;
</script>
