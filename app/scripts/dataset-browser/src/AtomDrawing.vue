<template>
    <div class="relative" @pointerleave="$emit('point', null)">
        <!-- eslint-disable-next-line vue/no-v-html -->
        <div class="[&>svg]:h-auto [&>svg]:w-full" @pointerover="over" @click="click" v-html="drawing.svg"></div>
        <svg class="pointer-events-none absolute inset-0 h-full w-full" :viewBox="drawing.viewBox" aria-hidden="true">
            <g v-for="arrow in lines" :key="arrow.key" :opacity="arrow.opacity" :stroke="arrow.color" fill="none" data-arrow>
                <path :d="arrow.path" :stroke-width="arrow.width" :stroke-dasharray="arrow.dashed ? '3 2' : undefined" stroke-linecap="round" />
                <polygon v-if="arrow.head" :points="arrow.head" :fill="arrow.color" stroke="none" />
            </g>
            <g v-for="atom in atoms" :key="atom.n" :opacity="(lit && !lit.has(atom.n)) || (assignable && !assignable.has(atom.n)) ? 0.45 : 1">
                <circle v-if="atom.miss" :cx="atom.x" :cy="atom.y" r="7" :fill="atom.miss.color" />
                <circle v-if="lit?.has(atom.n)" :cx="atom.x" :cy="atom.y" r="8.5" :fill="atom.color ?? '#6b7280'" fill-opacity="0.3" :stroke="atom.color ?? '#6b7280'" stroke-width="1.5" />
                <text v-if="(signals.length || assignable) && !(atom.n >= numberedUpTo)" :x="place(atom).x" :y="place(atom).y" :font-size="drawing.fontSize" :fill="atom.color ?? '#9ca3af'" :font-weight="lit?.has(atom.n) ? 700 : 400" text-anchor="middle" dominant-baseline="central">{{ atom.n + 1 }}</text>
            </g>
        </svg>
    </div>
</template>

<script setup>
/** The structure with numbered atoms. An atom lights up with the others of its signal. */
import { computed } from 'vue';
import { peakRows, signalsAt } from './assignments.js';
import { arrowPath } from './arrows.js';
import { TYPES } from './correlations.js';
import { COLORS, missOf } from './origins.js';
import { numbered } from './structure.js';

const props = defineProps({
    /** SMILES or molfile. The signals count the atoms as the molfile does. */
    structure: { type: String, required: true },
    signals: { type: Array, required: true },
    /** What is lit up: { atoms, signals }. */
    focus: { type: Object, default: null },
    /** From arrowsOf. */
    arrows: { type: Array, default: () => [] },
    /** While a person assigns a peak: the atoms it can belong to. */
    assignable: { type: Set, default: null },
    /** Atoms from this one on get no number: the hydrogens, where they are drawn. */
    numberedUpTo: { type: Number, default: Infinity },
    /** Colours of atoms, by their number, instead of the deviation of their 13C shift. */
    discs: { type: Map, default: null },
    width: { type: Number, required: true },
    height: { type: Number, required: true },
});
const emit = defineEmits(['point', 'keep']);

const drawing = computed(() => numbered(props.structure, props.width, props.height));
const lit = computed(() => (props.focus?.atoms.length ? new Set(props.focus.atoms) : null));
const atoms = computed(() => {
    const carbon = peakRows(props.signals.filter((s) => s.nucleus === '13C'));

    return drawing.value.atoms.map((atom) => {
        const origins = new Set(signalsAt(props.signals, atom.n).filter((s) => s.shift !== null).map((s) => s.origin));

        return {
            ...atom,
            color: COLORS[['user', 'author', 'quick check', 'ailsa', 'predicted'].find((origin) => origins.has(origin))],
            miss: props.discs ? props.discs.has(atom.n) && { color: props.discs.get(atom.n) } : missOf(carbon.find((row) => row.atoms.includes(atom.n))?.off ?? null),
        };
    });
});

const lines = computed(() =>
    props.arrows.flatMap((arrow) => {
        const [from, to] = [arrow.from, arrow.to].map((n) => drawing.value.atoms.find((atom) => atom.n === n));

        return from && to ? [{ ...arrow, ...arrowPath(from, to, arrow.type), color: TYPES[arrow.type].color }] : [];
    }),
);

/** The number, farther away from an atom with a ring around it. */
const place = ({ n, x, y, labelX, labelY }) => {
    const away = lit.value?.has(n) ? 1.45 : 1;

    return { x: x + (labelX - x) * away, y: y + (labelY - y) * away };
};

function at(event) {
    const id = /:Atom:(\d+)$/.exec(event.target.id)?.[1];
    if (id === undefined || (!props.signals.length && !props.assignable)) {
        return null;
    }
    const n = Number(id);
    const signals = signalsAt(props.signals, n);

    return { key: `atom ${n}`, atoms: [...new Set([n, ...signals.flatMap((s) => s.atoms)])], signals };
}
const over = (event) => emit('point', at(event));
const click = (event) => emit('keep', at(event), event.shiftKey);
</script>
