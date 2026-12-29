<template>
    <span class="whitespace-nowrap rounded-full px-2 py-0.5 text-xs font-semibold" :class="LOOK[verdict] ?? LOOK['cannot tell']">{{ VERDICT_NAMES[verdict] ?? `${verdict[0].toUpperCase()}${verdict.slice(1)}` }}</span>
</template>

<script setup>
import { VERDICT_NAMES } from './filters.js';

defineProps({ verdict: { type: String, required: true } });

const LOOK = {
    fits: 'bg-green-100 text-green-900',
    'look at it': 'bg-amber-100 text-amber-900',
    'does not fit': 'bg-red-100 text-red-900',
    'cannot tell': 'bg-gray-100 text-gray-700',
};
</script>
