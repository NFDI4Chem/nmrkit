<template>
    <button
        type="button"
        class="block w-full px-3 py-2 text-left enabled:hover:bg-gray-50"
        :class="{ 'bg-teal-50 enabled:hover:bg-teal-50': selected }"
        :aria-current="selected ? 'true' : undefined"
        :disabled="sample.missing"
        @click="$emit('select', sample.id)"
    >
        <span class="flex items-center justify-between gap-2">
            <span class="font-mono text-sm font-semibold">{{ sample.id }}</span>
            <span v-if="sample.described" class="text-xs font-medium text-green-700">Metadata added</span>
        </span>
        <span v-if="name" class="block truncate text-sm text-gray-800">{{ name }}</span>
        <span class="block truncate text-xs text-gray-500">{{ details }}</span>
        <span v-if="sample.sharing" class="block truncate text-xs text-amber-800 first-letter:uppercase">{{ sample.sharing }}</span>
    </button>
</template>

<script setup>
import { computed } from 'vue';
import { collectionName } from './collections.js';

const props = defineProps({
    sample: { type: Object, required: true },
    name: { type: String, default: '' },
    selected: { type: Boolean, default: false },
});

defineEmits(['select']);

const details = computed(() => {
    const { collection, missing, solvent, experiments, nuclei } = props.sample;
    const list = (value) => value?.replaceAll(';', ', ');
    const spectra = experiments && `${experiments} ${experiments === '1' ? 'spectrum' : 'spectra'}`;

    return [collectionName(collection), ...(missing ? ['no standardised copy'] : [list(solvent), spectra, list(nuclei)])].filter(Boolean).join(' · ');
});
</script>
