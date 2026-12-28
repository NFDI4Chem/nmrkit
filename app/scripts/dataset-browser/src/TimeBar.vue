<template>
    <div>
        <div class="flex h-6 gap-0.5" role="img" :aria-label="parts.map((p) => `${p.name}: ${p.time}`).join(', ')">
            <span v-for="part in parts" :key="part.key" class="min-w-[2px] rounded-sm" :class="{ 'opacity-40': lit !== null && lit !== part.key }" :style="{ flex: `${part.seconds} 1 0`, background: part.color }" :title="`${part.name}: ${part.time}`" @pointerenter="lit = part.key" @pointerleave="lit = null"></span>
        </div>
        <table class="mt-2 w-full text-sm tabular-nums">
            <tbody>
                <tr v-for="part in parts" :key="part.key" :class="{ 'bg-gray-100': lit === part.key }" @pointerenter="lit = part.key" @pointerleave="lit = null">
                    <td class="py-0.5"><span class="mr-2 inline-block h-2.5 w-2.5 rounded-sm" :style="{ background: part.color }" aria-hidden="true"></span>{{ part.name }}</td>
                    <td class="py-0.5 text-right">{{ part.time }}</td>
                    <td class="w-14 py-0.5 text-right text-gray-600">{{ share(part.seconds, total) }}</td>
                </tr>
                <tr class="border-t border-gray-200 font-semibold">
                    <td class="py-0.5">In all</td>
                    <td class="py-0.5 text-right">{{ duration(total) }}</td>
                    <td></td>
                </tr>
            </tbody>
        </table>
    </div>
</template>

<script setup>
/** The stages of a run, as long as they took. */
import { computed, ref } from 'vue';
import { duration, share, stageName, STAGES } from './ailsa.js';

const props = defineProps({
    /** [{ stage, round, seconds }] */
    stages: { type: Array, required: true },
});

const lit = ref(null);
const total = computed(() => props.stages.reduce((sum, { seconds }) => sum + seconds, 0));
const parts = computed(() => props.stages.map((s, key) => ({ key, name: stageName(s), color: STAGES[s.stage].color, seconds: s.seconds, time: duration(s.seconds) })));
</script>
