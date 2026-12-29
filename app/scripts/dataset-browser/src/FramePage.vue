<template>
    <div class="relative flex w-full flex-1 bg-white max-lg:h-[calc(100vh-6rem)] max-lg:flex-none">
        <p v-if="loaded !== version" class="absolute inset-x-0 top-0 p-10 text-center text-sm text-gray-500" role="status">Loading…</p>
        <iframe :key="version" :src="src" :title="title" sandbox="allow-scripts allow-popups allow-popups-to-escape-sandbox" class="relative block w-full flex-1 border-0" :class="{ invisible: loaded !== version }" @load="loaded = version"></iframe>
    </div>
</template>

<script setup>
/** A page that the dataset holds itself. A new version of it is loaded at once. */
import { ref } from 'vue';

defineProps({
    src: { type: String, required: true },
    title: { type: String, required: true },
    version: { type: String, required: true },
});

const loaded = ref(null); // the version on the screen
</script>
