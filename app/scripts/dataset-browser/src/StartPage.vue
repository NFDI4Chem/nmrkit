<template>
    <div class="mx-auto max-w-6xl space-y-4 p-4 lg:p-6">
        <dl class="grid grid-cols-2 gap-3 xl:grid-cols-4" aria-label="The dataset in numbers">
            <div v-for="{ icon, label, value, note } in tiles" :key="label" class="flex items-start gap-3 rounded-lg border border-gray-200 bg-white p-3 sm:p-4">
                <span class="hidden h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-teal-50 text-teal-700 sm:flex"><AppIcon :name="icon" class="!h-5 !w-5" /></span>
                <div class="flex min-w-0 flex-col-reverse">
                    <dt class="text-sm text-gray-600">{{ label }}<span class="block text-xs text-gray-500">{{ note }}</span></dt>
                    <dd class="text-2xl font-bold leading-tight">{{ number(value) }}</dd>
                </div>
            </div>
        </dl>

        <div class="grid gap-3 md:grid-cols-3">
            <section v-for="{ key, icon, title, rows, of, most, name } in charts" :key="key" class="rounded-lg border border-gray-200 bg-white p-3 sm:p-4" :aria-label="title">
                <h2 class="mb-1.5 flex items-center gap-2 text-sm font-bold">
                    <AppIcon :name="icon" class="text-gray-500" />{{ title }}
                    <span class="ml-auto text-xs font-normal text-gray-500">{{ of > rows.length ? `top ${rows.length} of ${of}, ` : '' }}samples</span>
                </h2>
                <button v-for="{ value, count } in rows" :key="value" type="button" class="-mx-1.5 grid w-[calc(100%+0.75rem)] grid-cols-[6.5rem_minmax(0,1fr)_3.25rem] items-center gap-2 rounded px-1.5 py-1 text-left text-sm hover:bg-teal-50" :title="`Show the compounds: ${name(value)}`" @click="$emit('narrow', key, value)">
                    <span class="truncate text-gray-700">{{ name(value) }}</span>
                    <span class="h-3"><span class="block h-full min-w-[2px] rounded-r bg-teal-600" :style="{ width: `${(100 * count) / most}%` }"></span></span>
                    <span class="text-right tabular-nums text-gray-600">{{ number(count) }}</span>
                </button>
            </section>
        </div>

        <section class="pt-2" aria-labelledby="choose">
            <div class="flex flex-wrap items-end gap-x-3 gap-y-2">
                <div class="w-full min-w-0 sm:w-auto sm:flex-1">
                    <h2 id="choose" class="text-xl font-bold">Choose a compound</h2>
                    <p class="text-sm text-gray-600">Search the list, or start with one of these examples.</p>
                </div>
                <button type="button" class="chip flex items-center gap-1.5 !py-1.5" @click="$emit('draw')"><AppIcon name="structure" />Search by structure</button>
                <button type="button" class="chip flex items-center gap-1.5 !py-1.5" @click="turn++"><AppIcon name="shuffle" />Other examples</button>
            </div>
            <ul class="mt-3 grid grid-cols-2 gap-3 md:grid-cols-4">
                <li v-for="group in picked" :key="group.id">
                    <a :href="`#${group.id}`" class="block h-full overflow-hidden rounded-lg border border-gray-200 bg-white transition hover:-translate-y-0.5 hover:border-teal-600 hover:shadow-md motion-reduce:transform-none">
                        <span v-if="answers" class="flex h-32 items-center justify-center p-2 [&>svg]:h-full [&>svg]:w-full" v-html="thumbnail(compoundOf(group)?.smiles)"></span>
                        <span class="block p-3" :class="{ 'border-t border-gray-100': answers }">
                            <span class="block truncate text-sm font-semibold" :class="{ 'font-mono': !compoundOf(group)?.name }" :title="compoundOf(group)?.name">{{ compoundOf(group)?.name || group.id }}</span>
                            <span class="block truncate text-xs text-gray-500">{{ about(group) }}</span>
                        </span>
                    </a>
                </li>
            </ul>
        </section>
    </div>
</template>

<script setup>
/** What the browser shows before a compound is chosen. */
import { computed, ref } from 'vue';
import { formatFormula } from '@viewer/bag/chem.js';
import AppIcon from './AppIcon.vue';
import { collectionName } from './collections.js';
import { commonest, draw, examples, figures } from './overview.js';
import { isotopes } from './spectra.js';
import { thumbnail } from './structure.js';

const props = defineProps({
    samples: { type: Array, required: true },
    groups: { type: Array, required: true },
    status: { type: Object, required: true },
    /** null while names are hidden. */
    answers: { type: Object, default: null },
});
defineEmits(['narrow', 'draw']);

const number = (value) => value.toLocaleString('en');
const percent = (part, all) => `${all ? Math.round((100 * part) / all) : 0}%`;

const tiles = computed(() => {
    const f = figures(props.groups, props.samples, props.status);

    return [
        { icon: 'structure', label: 'Compounds', value: f.compounds, note: `${percent(f.fitting, f.compounds)} fit the quick check` },
        { icon: 'several', label: 'Samples', value: f.samples, note: `${number(f.unknown)} unidentified` },
        { icon: 'spectrum', label: 'Spectra', value: f.spectra, note: `from ${f.collections} sources` },
        { icon: 'twoD', label: 'Samples with 2D spectra', value: f.twoD, note: `${percent(f.twoD, f.samples)} of all samples` },
    ];
});
const charts = computed(() =>
    [
        { key: 'nuclei', icon: 'spectrum', title: 'Spectra', name: (value) => isotopes(value).replace('-', '–') },
        { key: 'solvent', icon: 'solvent', title: 'Solvents', name: String },
        { key: 'collection', icon: 'collection', title: 'Sources', name: collectionName },
    ].map((chart) => {
        const found = commonest(props.samples, chart.key);

        return { ...chart, ...found, most: found.rows[0]?.count };
    }),
);

const turn = ref(0);
const pool = computed(() => examples(props.groups, props.status));
const picked = computed(() => (turn.value, draw(pool.value, 8)));
const compoundOf = (group) => props.answers?.compounds[group.id];
function about(group) {
    const formula = compoundOf(group)?.formula;
    const count = group.samples.reduce((sum, s) => sum + (Number(s.experiments) || 0), 0);

    return [formula && formatFormula(formula), `${count} ${count === 1 ? 'spectrum' : 'spectra'}`].filter(Boolean).join(' · ');
}
</script>
