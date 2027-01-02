<template>
    <span role="group" aria-label="Nucleus" class="flex overflow-hidden rounded-md border border-gray-300 text-sm">
        <button v-for="each in ['13C', '1H']" :key="each" type="button" class="px-3 py-0.5" :class="value === each ? 'bg-teal-600 font-semibold text-white' : 'bg-white hover:bg-gray-50'" :aria-pressed="value === each" @click="$emit('turn', each)">{{ isotopes(each) }}</button>
    </span>
</template>

<script setup>
import { isotopes } from './spectra.js';

defineProps({ value: { type: String, required: true } });
defineEmits(['turn']);
</script>
