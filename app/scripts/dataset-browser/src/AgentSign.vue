<template>
    <svg class="h-5 w-5 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path :d="SIGNS[agent]" /></svg>
</template>

<script setup>
/** The sign of an agent, as on AILSA's own pages (MIT licence, © 2026 Christoph Steinbeck). */
defineProps({ agent: { type: String, required: true } });

const dot = (x, y, r) => `M${x - r},${y}a${r},${r} 0 1,0 ${2 * r},0a${r},${r} 0 1,0 ${-2 * r},0`;
const SIGNS = {
    Coordinator: `${dot(12, 12, 3)}${dot(12, 3.5, 1.7)}${dot(12, 20.5, 1.7)}${dot(3.5, 12, 1.7)}${dot(20.5, 12, 1.7)}M12 5.2V9M12 15v3.8M5.2 12H9M15 12h3.8`,
    'NMR chemist': 'M2 20h4l1.6-10 1.6 10h2.4l1.2-5 1.2 5h2.2l1.6-15 1.6 15H22',
    'LSD engineer': 'M12 3l7.8 4.5v9L12 21l-7.8-4.5v-9zM12 12V3M12 12l7.8 4.5M12 12l-7.8 4.5',
    'Devil\'s advocate': `${dot(10, 10, 6)}M14.4 14.4L21 21M7.4 10.2l1.9 1.9 3.5-3.6`,
    'Solution analyst': 'M12 3.5v16.5M7.5 20h9M4.5 7h15M4.5 7L2 13h5zM19.5 7L17 13h5z',
};
</script>
