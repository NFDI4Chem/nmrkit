<template>
    <iframe :key="version" :src="src" :title="title" sandbox="allow-scripts allow-popups allow-popups-to-escape-sandbox" class="block w-full flex-1 border-0 bg-white max-lg:h-[calc(100vh-6rem)]"></iframe>
</template>

<script setup>
/** A page that the dataset holds itself. A new version of it is loaded at once. */
defineProps({
    src: { type: String, required: true },
    title: { type: String, required: true },
    version: { type: String, required: true },
});
</script>
