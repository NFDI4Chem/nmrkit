<template>
    <dialog ref="dialog" class="w-[95vw] max-w-[90rem] rounded-lg p-4 backdrop:bg-gray-900/40" aria-label="Structure and peaks" @close="$emit('close')" @click.self="dialog.close()">
        <div class="mb-2 flex items-center justify-between">
            <h2 class="text-lg font-bold">{{ signals.length ? 'Structure and peaks' : 'Structure' }}</h2>
            <button type="button" class="rounded-md border border-gray-300 px-3 py-1.5 text-sm hover:border-teal-600" @click="dialog.close()">Close</button>
        </div>
        <div class="grid items-start gap-4" :class="{ 'lg:grid-cols-[minmax(0,5fr)_minmax(0,4fr)]': signals.length }">
            <AtomDrawing :structure="structure" :signals="signals" :focus="focus" :arrows="arrows" :width="signals.length ? 480 : 1200" :height="signals.length ? 400 : 650" :assignable="assignable" @point="$emit('point', $event)" @keep="(...choice) => $emit('keep', ...choice)" />
            <div v-if="signals.length && $slots.default" class="flex h-[70vh] flex-col rounded-md border border-gray-200"><slot></slot></div>
            <PeakTable v-else-if="signals.length" class="h-[70vh] rounded-md border border-gray-200" :signals="signals" :focus="focus" @point="$emit('point', $event)" @keep="$emit('keep', $event)" />
        </div>
    </dialog>
</template>

<script setup>
import { onMounted, ref } from 'vue';
import AtomDrawing from './AtomDrawing.vue';
import PeakTable from './PeakTable.vue';

defineProps({
    structure: { type: String, required: true },
    signals: { type: Array, required: true },
    focus: { type: Object, default: null },
    arrows: { type: Array, default: () => [] },
    assignable: { type: Set, default: null },
});
defineEmits(['close', 'point', 'keep']);

const dialog = ref(null);
onMounted(() => dialog.value.showModal());
</script>
