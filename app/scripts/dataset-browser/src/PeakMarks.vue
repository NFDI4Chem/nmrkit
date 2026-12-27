<template>
    <div class="pointer-events-none absolute inset-0 overflow-hidden" aria-live="polite">
        <template v-if="signals.length">
            <svg class="absolute inset-0 h-full w-full" aria-hidden="true">
                <g v-for="mark in marks" :key="mark.key" :stroke="COLORS[mark.origin]" data-mark>
                    <line v-bind="mark.line" stroke-width="9" stroke-opacity="0.18" />
                    <line v-bind="mark.line" stroke-width="1.5" stroke-opacity="0.7" :stroke-dasharray="mark.origin === 'author' ? undefined : '5 3'" />
                </g>
            </svg>
            <div class="absolute left-10 top-10 max-w-md rounded-md border border-gray-300 bg-white/95 px-3 py-2 text-xs shadow">
                <p v-if="!lines.length">This atom has no assigned peak in the spectra on the screen.</p>
                <p v-for="line in lines" :key="line.key">
                    <span class="font-semibold" :style="{ color: COLORS[line.origin] }">{{ line.nucleus }} {{ LABELS[line.origin] }}:</span> {{ line.text }}
                </p>
            </div>
        </template>
    </div>
</template>

<script setup>
/** Marks peaks on top of NMRium, which has no way to do this from outside. */
import { computed, onBeforeUnmount, ref, watch } from 'vue';
import { describe, scaleOf } from './assignments.js';
import { COLORS, LABELS } from './origins.js';

const props = defineProps({
    /** The element that NMRium fills. */
    host: { type: Object, required: true },
    /** The signals of one atom. */
    signals: { type: Array, required: true },
    /** From viewOf. */
    view: { type: Object, required: true },
});

const marks = ref([]);
const shown = computed(() => props.signals.filter((s) => props.view.nuclei.includes(s.nucleus) && props.view.samples.has(s.sample)));
const lines = computed(() => describe(shown.value));
let frame = 0;

/** The axes of the spectrum: where its ticks lie, relative to the host. */
function axes() {
    const origin = props.host.getBoundingClientRect();
    const found = new Map();
    for (const label of props.host.querySelectorAll('[data-testid=axis-primary-tick-label]')) {
        const axis = label.closest('.axis');
        const { e, f } = label.getScreenCTM();
        found.set(axis, [...(found.get(axis) ?? []), { ppm: Number(label.textContent.replace('\u2212', '-')), x: e - origin.x, y: f - origin.y }]);
    }

    return [...found].map(([axis, ticks]) => {
        const chart = axis.ownerSVGElement.getBoundingClientRect();
        const across = Math.abs(ticks[0].x - ticks.at(-1).x) > Math.abs(ticks[0].y - ticks.at(-1).y);

        return {
            across,
            scale: scaleOf(ticks.map((t) => [t.ppm, across ? t.x : t.y])),
            box: { left: chart.left - origin.x, top: chart.top - origin.y, right: chart.right - origin.x, bottom: chart.bottom - origin.y },
        };
    });
}

function place() {
    const next = new Map();
    for (const { across, scale, box } of axes()) {
        const nucleus = props.view.nuclei[across ? 0 : 1];
        for (const s of scale && nucleus ? shown.value : []) {
            const at = s.nucleus === nucleus && s.shift !== null ? Math.round(scale(s.shift) * 2) / 2 : NaN;
            if (across ? at >= box.left && at <= box.right : at >= box.top && at <= box.bottom) {
                const key = `${across} ${at} ${s.origin}`;
                next.set(key, {
                    key,
                    origin: s.origin,
                    line: across ? { x1: at, x2: at, y1: box.top, y2: box.bottom } : { x1: box.left, x2: box.right, y1: at, y2: at },
                });
            }
        }
    }
    marks.value = [...next.values()].sort((a, b) => a.origin.localeCompare(b.origin)); // the dashed lines on top
}

// While an atom is chosen, follow NMRium's zoom and layout.
watch(
    () => props.signals.length > 0,
    (on) => {
        cancelAnimationFrame(frame);
        const follow = () => {
            place();
            frame = requestAnimationFrame(follow);
        };
        if (on) {
            follow();
        }
    },
    { immediate: true },
);
onBeforeUnmount(() => cancelAnimationFrame(frame));
</script>
