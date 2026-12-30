<template>
    <details class="text-sm" @toggle="opened = $event.target.open">
        <summary class="cursor-pointer font-bold" title="Who changed what in this sample, when and why">History</summary>
        <p v-if="error" role="alert" class="mt-2 text-red-700">{{ error }}</p>
        <p v-else-if="!lines" role="status" class="mt-2 text-gray-600">Loading…</p>
        <p v-else-if="!lines.length" class="mt-2 text-gray-600">No changes recorded.</p>
        <ol v-else class="mt-2 max-h-96 space-y-3 overflow-y-auto">
            <li v-for="(line, index) in lines" :key="index" class="border-l-2 border-gray-200 pl-3">
                <p class="[overflow-wrap:anywhere]"><b class="inline-block first-letter:uppercase">{{ line.what }}</b> <span class="font-mono text-xs text-gray-600">{{ line.where }}</span></p>
                <p class="text-xs text-gray-600">{{ [day(line.at), line.by, line.code && `nmrkit ${line.code}`].filter(Boolean).join(' · ') }}</p>
                <p v-if="line.recovered" class="text-xs text-amber-800">Added later from what was known</p>
                <p v-if="line.unrecorded" class="text-xs text-amber-800">Found later, not recorded at the time</p>
                <template v-if="showNames">
                    <p v-if="line.why">{{ line.why }}</p>
                    <p v-for="detail in line.details" :key="detail" class="text-xs text-gray-700 [overflow-wrap:anywhere]">{{ detail }}</p>
                </template>
            </li>
        </ol>
    </details>
</template>

<script setup>
import { ref, watch } from 'vue';
import { loadHistory } from './api.js';

const props = defineProps({
    id: { type: String, required: true },
    /** The id of its compound; empty if nobody knows it. */
    compound: { type: String, default: '' },
    /** Whether the person wants to see what the compound is. The details can name it. */
    showNames: { type: Boolean, default: true },
});

const opened = ref(false);
const lines = ref(null);
const error = ref(null);
/** Dates without a time are those of changes that were added later. */
const day = (at) => (at.length > 10 ? new Date(at).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' }) : at);

watch(opened, async (open) => {
    if (!open) {
        return;
    }
    error.value = null;
    try {
        lines.value = await loadHistory(props.id, props.compound);
    } catch (e) {
        error.value = e.message;
    }
});
</script>
