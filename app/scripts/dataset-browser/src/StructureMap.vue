<template>
    <figure class="w-80 rounded-md border border-gray-200 bg-white p-1">
        <div class="relative">
            <!-- eslint-disable-next-line vue/no-v-html -->
            <div @pointerover="over" @pointerleave="hovered = null" @click="keep" v-html="svg"></div>
            <svg class="pointer-events-none absolute inset-0" :width="WIDTH" :height="HEIGHT" :viewBox="viewBox" aria-hidden="true">
                <circle v-for="c in rings" :key="c.n" :cx="c.x" :cy="c.y" r="9" :fill="c.on ? COLORS[c.origin] : 'none'" fill-opacity="0.35" :stroke="COLORS[c.origin]" :stroke-opacity="c.on ? 1 : 0.35" />
            </svg>
            <button type="button" class="absolute right-0 top-0 rounded border border-gray-300 bg-white px-1.5 py-0.5 text-xs text-gray-700 hover:border-teal-600" @click="large = true">Enlarge</button>
        </div>
        <StructureDialog v-if="large" :svg="largeSvg" @close="large = false" />
        <figcaption class="px-1 pb-0.5 text-xs text-gray-600">
            <template v-if="!assigned">Loading peak assignments…</template>
            <span v-else-if="assigned.error" class="text-red-700">{{ assigned.error }}</span>
            <template v-else-if="!origins.size">No peaks are assigned to the atoms of this compound. {{ assigned.note }}</template>
            <template v-else>
                Hover over an atom to see its peaks, click to keep them.
                <span v-for="origin in origins" :key="origin" class="mr-2 whitespace-nowrap">
                    <span class="inline-block h-2.5 w-2.5 rounded-full" :style="{ background: COLORS[origin] }"></span> {{ LABELS[origin] }}
                </span>
            </template>
        </figcaption>
    </figure>
</template>

<script setup>
import { computed, ref, watch } from 'vue';
import StructureDialog from './StructureDialog.vue';
import { COLORS, LABELS } from './origins.js';
import { atomPlaces, closeUp, structureSvg, wholeSvg } from './structure.js';

const props = defineProps({
    smiles: { type: String, required: true },
    /** From the server: the molfile whose atoms the signals count, and the signals. */
    assigned: { type: Object, default: null },
});
const emit = defineEmits(['pick']);

const WIDTH = 310;
const HEIGHT = 200;
const large = ref(false);
const hovered = ref(null);
const kept = ref(null);
const atom = computed(() => hovered.value ?? kept.value);

const drawing = computed(() => structureSvg(props.assigned?.molfile || props.smiles, WIDTH, HEIGHT));
const viewBox = computed(() => closeUp(atomPlaces(drawing.value), WIDTH, HEIGHT));
const svg = computed(() => drawing.value.replace(/viewBox="[^"]*"/, `viewBox="${viewBox.value}"`));
const largeSvg = computed(() => wholeSvg(props.assigned?.molfile || props.smiles));
const signals = computed(() => props.assigned?.signals.filter((s) => s.shift !== null) ?? []);
const origins = computed(() => new Set(signals.value.map((s) => s.origin).sort()));
/** Atoms with a peak. The atoms that share a signal with the chosen one light up with it. */
const rings = computed(() => {
    const together = new Set(signals.value.filter((s) => s.atoms.includes(atom.value)).flatMap((s) => s.atoms));

    return atomPlaces(svg.value).flatMap(({ n, x, y }) => {
        const own = signals.value.filter((s) => s.atoms.includes(n));

        return own.length ? [{ n, x, y, on: together.has(n), origin: own.some((s) => s.origin === 'author') ? 'author' : 'quick check' }] : [];
    });
});

// The ids of the atoms count as in the molfile; without one there are no assignments to show.
const atomAt = (event) => (props.assigned?.molfile ? Number(/:Atom:(\d+)$/.exec(event.target.id)?.[1] ?? NaN) : NaN);

function over(event) {
    const n = atomAt(event);
    hovered.value = Number.isNaN(n) ? null : n;
}

function keep(event) {
    const n = atomAt(event);
    kept.value = Number.isNaN(n) || n === kept.value ? null : n;
}

watch(atom, (value) => emit('pick', value));
</script>
