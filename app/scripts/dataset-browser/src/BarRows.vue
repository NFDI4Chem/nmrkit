<template>
    <dl class="space-y-2 text-sm">
        <div v-for="row in rows" :key="row.name" :title="`${row.name}: ${row.text}`">
            <dt class="text-gray-700">{{ row.name }}</dt>
            <dd class="flex items-center gap-2">
                <span class="h-3 rounded-r" :style="{ width: `${(85 * row.value) / most}%`, background: row.color }" aria-hidden="true"></span>
                <b class="tabular-nums">{{ row.text }}</b>
            </dd>
        </div>
    </dl>
</template>

<script setup>
/** Bars for a few values, each with its name and number. */
import { computed } from 'vue';

const props = defineProps({
    /** Each { name, value, text, color }. */
    rows: { type: Array, required: true },
});
const most = computed(() => Math.max(...props.rows.map((row) => row.value)));
</script>
