<template>
    <div class="pointer-events-none absolute inset-0 overflow-hidden" aria-live="polite">
        <template v-if="signals.length || bands.length">
            <svg class="absolute inset-0 h-full w-full" aria-hidden="true">
                <g v-for="area in areas" :key="area.key" data-solvent>
                    <rect v-bind="area.box" :fill="SOLVENT" fill-opacity="0.16" />
                    <text v-bind="area.text" :fill="SOLVENT" :text-anchor="area.anchor" font-size="11" font-weight="600">{{ area.name }}</text>
                </g>
                <g v-for="mark in marks" :key="mark.key" :stroke="COLORS[mark.origin]" data-mark>
                    <line v-bind="mark.line" stroke-width="9" stroke-opacity="0.18" />
                    <line v-bind="mark.line" stroke-width="1.5" stroke-opacity="0.7" :stroke-dasharray="mark.origin === 'author' ? undefined : '5 3'" />
                </g>
            </svg>
            <p v-if="hint && !signals.length" class="absolute left-10 top-10 max-w-sm rounded bg-white/95 px-2 py-1 text-xs text-green-900 shadow">{{ hint }}</p>
            <div v-if="signals.length" class="absolute left-10 top-10 max-w-md rounded-md border border-gray-300 bg-white/95 px-3 py-2 text-xs shadow">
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
import { COLORS, LABELS, SOLVENT } from './origins.js';

const props = defineProps({
    /** The element that NMRium fills. */
    host: { type: Object, required: true },
    /** The signals of one atom. */
    signals: { type: Array, required: true },
    /** From viewOf. */
    view: { type: Object, required: true },
    /** Where the solvent is expected, from solventBands. */
    bands: { type: Array, default: () => [] },
});

const marks = ref([]);
const areas = ref([]);
const hint = computed(() => {
    const off = [...new Set(props.bands.filter((b) => b.off).map((b) => Math.abs(b.off).toFixed(1)))];

    return off.length ? `The solvent shows that the ppm scale is off by ${off.join(' and ')} ppm. Its band is moved along.` : '';
});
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

const LEAST = 6; // pixels, so that a narrow band can be seen

function place() {
    const next = new Map();
    const nextAreas = [];
    for (const { across, scale, box } of axes()) {
        const nucleus = props.view.nuclei[across ? 0 : 1];
        const [start, end] = across ? [box.left, box.right] : [box.top, box.bottom];
        for (const band of scale ? props.bands.filter((b) => b.nucleus === nucleus) : []) {
            const [a, b] = [scale(band.from), scale(band.to)].sort((x, y) => x - y);
            const room = Math.max(0, (LEAST - (b - a)) / 2);
            const from = Math.max(start, a - room);
            const size = Math.min(end, b + room) - from;
            if (size > 0) {
                nextAreas.push({
                    key: `${across} ${band.key}`,
                    name: band.name,
                    anchor: across ? 'end' : 'start',
                    box: across ? { x: from, y: box.top, width: size, height: box.bottom - box.top } : { x: box.left, y: from, width: box.right - box.left, height: size },
                    // Along the band, on its left side, so that neighbours do not overlap.
                    text: across ? { transform: `translate(${from - 4} ${box.top + 12}) rotate(-90)` } : { x: box.left + 45, y: from - 4 },
                });
            }
        }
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
    areas.value = nextAreas;
    marks.value = [...next.values()].sort((a, b) => a.origin.localeCompare(b.origin)); // the dashed lines on top
}

// While something is marked, follow NMRium's zoom and layout.
watch(
    () => props.signals.length > 0 || props.bands.length > 0,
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
