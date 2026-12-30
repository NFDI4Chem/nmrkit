<template>
    <figure class="w-[25rem] max-w-full rounded-lg border border-gray-200 bg-white" :class="fill ? 'flex flex-col' : 'p-1'">
        <div v-if="fill" class="bar">
            <span class="flex-1 text-sm font-semibold text-gray-700">{{ title }}</span>
            <button type="button" class="chip" @click="large = true">Enlarge</button>
        </div>
        <div ref="room" class="relative" :class="{ 'h-60 lg:h-auto lg:flex-1': fill }">
            <AtomDrawing :class="{ '!absolute inset-0': fill }" :structure="structure" :signals="signals" :focus="focus" :arrows="arrows" :width="size.width" :height="size.height" :assignable="assignable" @point="$emit('point', $event)" @keep="(...choice) => $emit('keep', ...choice)" />
            <button v-if="!fill" type="button" class="absolute right-1 top-1 rounded border border-gray-300 bg-white px-1.5 py-0.5 text-xs text-gray-700 hover:border-teal-600" @click="large = true">Enlarge</button>
        </div>
        <StructureDialog v-if="large" :structure="structure" :signals="signals" :focus="focus" :arrows="arrows" :assignable="assignable" @point="$emit('point', $event)" @keep="(...choice) => $emit('keep', ...choice)" @close="large = false">
            <template v-if="$slots.default" #default><slot></slot></template>
        </StructureDialog>
        <figcaption class="space-y-0.5 text-xs text-gray-600" :class="fill ? 'px-3 pb-2' : 'px-1 pb-0.5'">
            <p v-if="!assigned">Loading…</p>
            <p v-else-if="assigned.error" class="text-red-700">{{ assigned.error }}</p>
            <p v-else-if="!origins.length" class="flex items-center gap-1">No assigned peaks <InfoTip v-if="note" about="the missing peaks">{{ note }}</InfoTip></p>
            <div v-else class="flex flex-wrap items-center gap-x-2.5">
                <b v-for="origin in origins" :key="origin" class="inline-flex items-center gap-1 capitalize" :style="{ color: COLORS[origin] }">
                    <!-- as PeakMarks draws them -->
                    <span class="w-4 border-t-2 border-current" :class="{ 'border-dashed': origin === 'quick check' || origin === 'ailsa' }" aria-hidden="true"></span>{{ LABELS[origin] }}
                </b>
                <template v-if="misses.length">
                    <span class="ml-1">¹³C deviation</span>
                    <span v-for="miss in misses" :key="miss.from" class="whitespace-nowrap"><span class="inline-block h-2.5 w-2.5 rounded-full" :style="{ background: miss.color }"></span> {{ miss.label }}</span>
                </template>
                <InfoTip class="ml-auto" about="the structure">
                    <p>Point at an atom to mark its peaks in the spectrum. Click to keep them marked.</p>
                    <p v-if="origins.includes('ailsa')"><b :style="{ color: COLORS.ailsa }">AILSA</b>: assigned by its agents, not reviewed.</p>
                    <template v-else>
                        <p><b :style="{ color: COLORS.author }">Authors</b>: assigned by the people who published the data.</p>
                        <p><b :style="{ color: COLORS['quick check'] }">Automatic</b>: matched with predicted shifts by a program, not reviewed.</p>
                        <p><b :style="{ color: COLORS.user }">Users</b>: assigned manually in this browser. They replace automatic ones.</p>
                    </template>
                    <p v-if="misses.length">The discs show the deviation of the observed ¹³C shift from the predicted one.</p>
                </InfoTip>
            </div>
        </figcaption>
    </figure>
</template>

<script setup>
import { computed, onBeforeUnmount, onMounted, ref } from 'vue';
import AtomDrawing from './AtomDrawing.vue';
import InfoTip from './InfoTip.vue';
import StructureDialog from './StructureDialog.vue';
import { peakRows } from './assignments.js';
import { COLORS, LABELS, MISSES, missOf } from './origins.js';

const props = defineProps({
    smiles: { type: String, required: true },
    /** From the server: the molfile whose atoms the signals count, and the signals. */
    assigned: { type: Object, default: null },
    /** What is lit up: { key, atoms, signals }. */
    focus: { type: Object, default: null },
    /** While a person assigns a peak: the atoms it can belong to. */
    assignable: { type: Set, default: null },
    /** From arrowsOf. */
    arrows: { type: Array, default: () => [] },
    /** On a wide screen the drawing takes the height that the page gives it. */
    fill: { type: Boolean, default: false },
    /** What stands over a drawing that fills its place. */
    title: { type: String, default: 'Structure' },
});
/** The slot takes what stands beside the enlarged drawing, instead of the peaks of the atoms. */
defineEmits(['point', 'keep']);

const large = ref(false);
const room = ref(null);
const size = ref({ width: 390, height: 240 });
const watcher = new ResizeObserver(([{ contentRect: { width, height } }]) => {
    if (width && height) {
        size.value = { width: Math.round(width), height: Math.round(height) };
    }
});
onMounted(() => props.fill && watcher.observe(room.value));
onBeforeUnmount(() => watcher.disconnect());
const structure = computed(() => props.assigned?.molfile || props.smiles);
const note = computed(() => props.assigned?.check?.samples.flatMap((s) => s.notes)[0]);
const signals = computed(() => props.assigned?.signals ?? []);
const origins = computed(() => ['author', 'user', 'quick check', 'ailsa'].filter((origin) => signals.value.some((s) => s.origin === origin && s.shift !== null)));
const misses = computed(() => {
    const found = new Set(peakRows(signals.value.filter((s) => s.nucleus === '13C')).map((row) => missOf(row.off)));

    return MISSES.filter((miss) => found.has(miss)).reverse();
});
</script>
