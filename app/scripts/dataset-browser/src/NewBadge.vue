<template>
    <span v-if="kind" class="inline-block shrink-0 whitespace-nowrap rounded-full bg-sky-100 px-1.5 text-xs font-semibold leading-5 text-sky-900" :title="title">{{ kind === 'added' ? 'New' : 'Newly identified' }}</span>
</template>

<script setup>
/** Marks what came into the dataset in the last days. */
import { computed } from 'vue';
import { newsOf } from './filters.js';

const props = defineProps({
    /** With the days on which it was { added, identified }, as far as they are known. */
    sample: { type: Object, default: null },
});
const kind = computed(() => props.sample && newsOf(props.sample));
const day = (date) => new Date(date).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' });
const title = computed(() => (kind.value === 'added' ? `Added on ${day(props.sample.added)}` : `In the dataset before, compound known since ${day(props.sample.identified)}`));
</script>
