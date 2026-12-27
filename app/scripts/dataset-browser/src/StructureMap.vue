<template>
    <figure class="w-[25rem] max-w-full rounded-lg border border-gray-200 bg-white p-1">
        <div class="relative">
            <AtomDrawing :structure="structure" :signals="signals" :focus="focus" :arrows="arrows" :width="390" :height="240" @point="$emit('point', $event)" @keep="$emit('keep', $event)" />
            <button type="button" class="absolute right-1 top-1 rounded border border-gray-300 bg-white px-1.5 py-0.5 text-xs text-gray-700 hover:border-teal-600" @click="large = true">Enlarge</button>
        </div>
        <StructureDialog v-if="large" :structure="structure" :signals="signals" :focus="focus" :arrows="arrows" @point="$emit('point', $event)" @keep="$emit('keep', $event)" @close="large = false">
            <template v-if="$slots.default" #default><slot></slot></template>
        </StructureDialog>
        <figcaption class="space-y-0.5 px-1 pb-0.5 text-xs text-gray-600">
            <p v-if="!assigned">Loading peak assignments…</p>
            <p v-else-if="assigned.error" class="text-red-700">{{ assigned.error }}</p>
            <p v-else-if="!origins.length">No peaks are assigned to the atoms of this compound. {{ note }}</p>
            <template v-else>
                <p>
                    Point at an atom to see its peaks, click to keep them. Assigned
                    <template v-for="(origin, index) in origins" :key="origin">{{ index ? ' or ' : '' }}<b :style="{ color: COLORS[origin] }">{{ LABELS[origin] }}</b></template>.
                </p>
                <p v-if="misses.length" class="flex flex-wrap items-center gap-x-2.5">
                    ¹³C off the prediction by
                    <span v-for="miss in misses" :key="miss.from" class="whitespace-nowrap"><span class="inline-block h-2.5 w-2.5 rounded-full" :style="{ background: miss.color }"></span> {{ miss.label }}</span>
                </p>
            </template>
        </figcaption>
    </figure>
</template>

<script setup>
import { computed, ref } from 'vue';
import AtomDrawing from './AtomDrawing.vue';
import StructureDialog from './StructureDialog.vue';
import { peakRows } from './assignments.js';
import { COLORS, LABELS, MISSES, missOf } from './origins.js';

const props = defineProps({
    smiles: { type: String, required: true },
    /** From the server: the molfile whose atoms the signals count, and the signals. */
    assigned: { type: Object, default: null },
    /** What is lit up: { key, atoms, signals }. */
    focus: { type: Object, default: null },
    /** From arrowsOf. */
    arrows: { type: Array, default: () => [] },
});
/** The slot takes what stands beside the enlarged drawing, instead of the peaks of the atoms. */
defineEmits(['point', 'keep']);

const large = ref(false);
const structure = computed(() => props.assigned?.molfile || props.smiles);
const note = computed(() => props.assigned?.check?.samples.flatMap((s) => s.notes)[0]);
const signals = computed(() => props.assigned?.signals ?? []);
const origins = computed(() => ['author', 'quick check'].filter((origin) => signals.value.some((s) => s.origin === origin && s.shift !== null)));
const misses = computed(() => {
    const found = new Set(peakRows(signals.value.filter((s) => s.nucleus === '13C')).map((row) => missOf(row.off)));

    return MISSES.filter((miss) => found.has(miss)).reverse();
});
</script>
