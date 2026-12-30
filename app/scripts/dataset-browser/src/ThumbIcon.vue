<template>
    <svg viewBox="0 0 24 24" class="h-4 w-4" :class="{ 'rotate-180': down }" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" aria-hidden="true">
        <path d="M7.5 10.5V20H4a1 1 0 0 1-1-1v-7.5a1 1 0 0 1 1-1zl4-7.5c1.5 0 2.5 1 2.5 2.4 0 1.2-.5 2.6-.8 3.6h5.8a2 2 0 0 1 2 2.4l-1.3 7a2 2 0 0 1-2 1.6H7.5" />
    </svg>
</template>

<script setup>
defineProps({ down: { type: Boolean, default: false } });
</script>
