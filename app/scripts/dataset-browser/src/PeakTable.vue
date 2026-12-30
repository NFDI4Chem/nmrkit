<template>
    <section class="flex min-h-0 flex-col" aria-label="Peaks of the atoms">
        <div class="flex flex-wrap items-center gap-1.5 px-3 py-1.5" role="group" aria-label="Show peaks">
            <button v-for="choice in choices" :key="choice.key" type="button" class="chip !py-0.5" :class="{ 'chip-on': show === choice.key }" :aria-pressed="show === choice.key" @click="show = choice.key">
                {{ choice.name }} ({{ choice.rows.length }})
            </button>
        </div>
        <div ref="box" class="min-h-0 flex-1 overflow-auto" @pointerleave="$emit('point', null)">
            <table class="w-full text-sm tabular-nums">
                <thead class="sticky top-0 z-10 bg-gray-50 text-xs text-gray-600">
                    <tr>
                        <th scope="col" class="px-3 py-1 text-left font-semibold">Atoms</th>
                        <th scope="col" class="px-2 py-1 text-right font-semibold" :title="byAilsa ? 'From the shift table that AILSA ranks with' : 'By our HOSE code table and CSP5, not measured'">Predicted</th>
                        <th v-for="{ name, color } in columns" :key="name" scope="col" class="px-2 py-1 text-right font-semibold" :style="{ color }">{{ name }}</th>
                        <th scope="col" class="px-3 py-1 text-right font-semibold" title="Between the measured and the predicted shift, in ppm">Deviation</th>
                    </tr>
                </thead>
                <tbody>
                    <tr
                        v-for="row in rows"
                        :key="row.key"
                        class="cursor-pointer border-t border-gray-100"
                        :class="{ 'bg-teal-50': isLit(row) }"
                        :data-lit="isLit(row) || undefined"
                        @pointerenter="$emit('point', row)"
                        @click="$emit('keep', row)"
                    >
                        <td class="px-3 py-1">{{ nameOf(row) }}</td>
                        <td class="px-2 py-1 text-right text-gray-500">{{ ppm(row.predicted, row) }}</td>
                        <td v-for="{ name, found } in columns.map((c) => ({ name: c.name, found: row[c.key] }))" :key="name" class="px-2 py-1 text-right">
                            {{ byAilsa ? each(row) : ppm(found.shift, row) }}<span v-if="found.count > 1 && !byAilsa" class="text-xs text-gray-500"> ×{{ found.count }}</span>
                        </td>
                        <td class="px-3 py-1 text-right">
                            <span class="rounded px-1" :style="{ background: row.nucleus === '13C' ? missOf(row.off)?.color : undefined }">{{ ppm(row.off, row) }}</span>
                        </td>
                    </tr>
                </tbody>
            </table>
        </div>
    </section>
</template>

<script setup>
/** The peaks of the atoms. Rows and atoms light each other up, as in the AILSA benchmark explorer. */
import { computed, nextTick, ref, watch } from 'vue';
import { peakRows } from './assignments.js';
import { COLORS, missOf } from './origins.js';

const props = defineProps({
    signals: { type: Array, required: true },
    /** What is lit up: { key, atoms, signals }. */
    focus: { type: Object, default: null },
});
defineEmits(['point', 'keep']);

const box = ref(null);
const show = ref('all');
const all = computed(() => peakRows(props.signals));
const has = (key) => all.value.some((r) => r[key].shift !== null);
const byAilsa = computed(() => has('ailsa'));
const columns = computed(() =>
    byAilsa.value
        ? [{ key: 'ailsa', name: 'AILSA', color: COLORS.ailsa }]
        : [
              { key: 'author', name: 'Authors', color: COLORS.author },
              { key: 'check', name: 'Automatic', color: COLORS['quick check'] },
              ...(has('user') ? [{ key: 'user', name: 'Users', color: COLORS.user }] : []),
          ],
);
const choices = computed(() =>
    [
        { key: 'all', name: 'All', rows: all.value },
        { key: '13C', name: '¹³C', rows: all.value.filter((r) => r.nucleus === '13C') },
        { key: '1H', name: '¹H', rows: all.value.filter((r) => r.nucleus === '1H') },
        { key: 'off', name: '¹³C deviation ≥ 3 ppm', rows: all.value.filter((r) => r.nucleus === '13C' && missOf(r.off)) },
        { key: 'missing', name: 'No peak', rows: all.value.filter((r) => [r.author, r.check, r.user, r.ailsa].every(({ shift }) => shift === null)) },
    ].filter((choice) => choice.key === 'all' || choice.rows.length),
);
const rows = computed(() => (choices.value.find((c) => c.key === show.value) ?? choices.value[0]).rows);
const isAtom = computed(() => props.focus?.key.startsWith('atom'));
const isLit = (row) => (isAtom.value ? props.focus.signals.some((s) => row.signals.includes(s)) : props.focus?.key === row.key);

const ppm = (value, { nucleus }) => (value === null ? '–' : value.toFixed(nucleus === '1H' ? 2 : 1));
/** AILSA saw one sample, so several shifts are those of different hydrogens. */
const each = (row) => row.signals.map((s) => ppm(s.shift, row)).join(' / ');
const nameOf = ({ nucleus, atoms }) => `${nucleus === '1H' ? 'H on' : 'C'} ${atoms.map((n) => n + 1).join(', ')}`;

// An atom under the pointer brings its rows into view.
watch(
    () => props.focus,
    async () => {
        if (isAtom.value) {
            await nextTick();
            box.value?.querySelector('[data-lit]')?.scrollIntoView({ block: 'nearest' });
        }
    },
);
</script>
