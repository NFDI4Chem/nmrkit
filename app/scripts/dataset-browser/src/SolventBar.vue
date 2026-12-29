<template>
    <div class="flex flex-wrap items-center gap-x-4 gap-y-2 text-sm" role="group" aria-label="Solvent">
        <div v-if="solvents.length > 1" class="flex flex-wrap items-center gap-1.5">
            <span class="font-semibold">Solvent</span>
            <button
                v-for="{ name, label, samples } in choices"
                :key="label"
                type="button"
                class="chip !py-0.5"
                :class="{ 'chip-on': chosen === name }"
                :aria-pressed="chosen === name"
                :title="name ? `Show only the ${samples} ${samples === 1 ? 'sample' : 'samples'} with spectra in this solvent` : 'Show the spectra in every solvent'"
                @click="$emit('choose', name)"
            >
                {{ label }} ({{ samples }})
            </button>
        </div>
        <span v-else class="text-gray-700"><b>Solvent</b> {{ written(solvents[0]?.name ?? '') }}</span>
        <label class="flex items-center gap-2 text-gray-700" title="Mark the peaks of the solvent and its water">
            <input v-model="highlighting" type="checkbox" class="h-4 w-4 accent-teal-600" />
            Highlight solvent
        </label>
    </div>
</template>

<script setup>
import { computed } from 'vue';
import { highlighting, written } from './solvents.js';

const props = defineProps({
    /** From solventsOf. */
    solvents: { type: Array, required: true },
    /** The number of samples in all solvents together. */
    total: { type: Number, required: true },
    /** The chosen solvent, null for all. */
    chosen: { type: String, default: null },
});
defineEmits(['choose']);

const choices = computed(() => [{ name: null, label: 'All', samples: props.total }, ...props.solvents.map((s) => ({ ...s, label: written(s.name) }))]);
</script>
