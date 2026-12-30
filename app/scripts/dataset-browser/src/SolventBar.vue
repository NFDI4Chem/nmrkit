<template>
    <div v-if="solvents.length" class="flex shrink-0 items-center gap-1.5 text-sm" role="group" aria-label="Solvent">
        <select v-if="choosable && solvents.length > 1" class="field !mt-0 !w-auto !py-1" aria-label="Solvent" title="Show the spectra in one solvent, with the number of spectra" :value="chosen ?? ''" @change="$emit('choose', $event.target.value || null)">
            <option value="">All solvents ({{ total }})</option>
            <option v-for="{ name, spectra } in solvents" :key="name" :value="name">{{ written(name) }} ({{ spectra }})</option>
        </select>
        <span v-else class="px-1 text-gray-700" title="Solvent">{{ solvents.map(({ name }) => written(name)).join(', ') }}</span>
        <button type="button" class="chip flex items-center gap-1" :class="{ 'chip-on': highlighting }" :aria-pressed="highlighting" title="Mark the signals of the solvent and its residual water" @click="highlighting = !highlighting">
            <AppIcon name="solvent" />Highlight<span class="sr-only"> solvent</span>
        </button>
    </div>
</template>

<script setup>
import { computed } from 'vue';
import AppIcon from './AppIcon.vue';
import { highlighting, written } from './solvents.js';

const props = defineProps({
    /** From solventsOf. */
    solvents: { type: Array, required: true },
    /** Whether the person can choose between them. */
    choosable: { type: Boolean, default: false },
    /** The chosen solvent, null for all. */
    chosen: { type: String, default: null },
});
defineEmits(['choose']);

const total = computed(() => props.solvents.reduce((sum, { spectra }) => sum + spectra, 0));
</script>
