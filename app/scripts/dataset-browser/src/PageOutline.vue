<template>
    <div role="status" class="animate-pulse space-y-4 p-4" :class="{ 'mx-auto max-w-6xl lg:p-6': !compound }">
        <span class="sr-only">Loading…</span>
        <template v-if="compound">
            <div class="space-y-2">
                <div class="h-6 w-72 max-w-full rounded bg-gray-200"></div>
                <div class="h-4 w-96 max-w-full rounded bg-gray-200"></div>
            </div>
            <div class="grid gap-4 lg:grid-cols-[25rem_minmax(0,1fr)]">
                <div class="nmrium-host rounded-lg border border-gray-200 bg-white max-lg:!h-72"></div>
                <div class="nmrium-host rounded-lg border border-gray-200 bg-white"></div>
            </div>
        </template>
        <template v-else>
            <div class="grid grid-cols-2 gap-3 xl:grid-cols-4">
                <div v-for="n in 4" :key="n" class="h-32 rounded-lg border border-gray-200 bg-white"></div>
            </div>
            <div class="grid gap-3 md:grid-cols-3">
                <div v-for="n in 3" :key="n" class="h-56 rounded-lg border border-gray-200 bg-white"></div>
            </div>
        </template>
    </div>
</template>

<script setup>
/** The outline of a page while its data are on their way. */
defineProps({
    /** Of a compound; otherwise of the start page. */
    compound: { type: Boolean, default: false },
});
</script>
