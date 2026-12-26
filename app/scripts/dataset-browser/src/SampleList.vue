<template>
    <aside class="flex min-h-0 flex-col bg-white" aria-label="Samples">
        <div class="space-y-2 border-b border-gray-200 p-3">
            <input
                v-model="filter.text"
                type="search"
                class="field"
                :placeholder="compounds ? 'Search id, compound, CAS, pulse program' : 'Search id, solvent, pulse program'"
                aria-label="Search samples"
            />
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
            <select v-model="filter.described" class="field" aria-label="Added metadata">
                <option value="">With or without metadata</option>
                <option value="no">No metadata added yet</option>
                <option value="yes">Metadata added</option>
            </select>
            <p class="text-xs text-gray-500" aria-live="polite">
                {{ loading ? 'Loading samples…' : `${shown.length} of ${samples.length} samples` }}
            </p>
        </div>
        <ul class="min-h-0 flex-1 overflow-y-auto">
            <li v-for="sample in shown.slice(0, limit)" :key="sample.id" class="border-b border-gray-100">
                <button
                    type="button"
                    class="block w-full px-3 py-2 text-left hover:bg-gray-50"
                    :class="{ 'bg-teal-50 hover:bg-teal-50': sample.id === selected }"
                    :aria-current="sample.id === selected ? 'true' : undefined"
                    @click="$emit('select', sample.id)"
                >
                    <span class="flex items-center justify-between gap-2">
                        <span class="font-mono text-sm font-semibold">{{ sample.id }}</span>
                        <span v-if="sample.described" class="text-xs font-medium text-green-700">Metadata added</span>
                    </span>
                    <span v-if="compounds" class="block truncate text-sm text-gray-800">
                        {{ compounds[sample.id]?.compound_name || 'No name' }}
                    </span>
                    <span class="block truncate text-xs text-gray-500">
                        {{ [sample.solvent?.replaceAll(';', ', '), count(sample.experiments), sample.nuclei?.replaceAll(';', ', ')].filter(Boolean).join(' · ') }}
                    </span>
                    <span v-if="sample.sharing" class="block truncate text-xs text-amber-800 first-letter:uppercase">{{ sample.sharing }}</span>
                </button>
            </li>
            <li v-if="shown.length > limit" class="p-3">
                <button type="button" class="text-sm font-medium text-teal-600 hover:underline" @click="limit += PAGE">
                    Show {{ Math.min(PAGE, shown.length - limit) }} more
                </button>
            </li>
        </ul>
    </aside>
</template>

<script setup>
import { computed, reactive, ref, watch } from 'vue';
import { choices, filterSamples } from './filters.js';

const props = defineProps({
    samples: { type: Array, required: true },
    compounds: { type: Object, default: null },
    selected: { type: String, default: null },
    loading: { type: Boolean, default: false },
});

defineEmits(['select']);

const filter = reactive({ text: '', nuclei: '', solvent: '', described: '' });
const PAGE = 200; // thousands of rows at once make every search slow
const limit = ref(PAGE);
const nuclei = computed(() => choices(props.samples, 'nuclei'));
const solvents = computed(() => choices(props.samples, 'solvent'));
const shown = computed(() => filterSamples(props.samples, filter, props.compounds));
watch(filter, () => (limit.value = PAGE));
const count = (n) => (n ? `${n} ${n === '1' ? 'spectrum' : 'spectra'}` : '');
</script>
