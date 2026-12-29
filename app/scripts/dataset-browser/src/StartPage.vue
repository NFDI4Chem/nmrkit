<template>
    <div class="mx-auto max-w-6xl space-y-4 p-4 lg:p-6">
        <div class="flex flex-col gap-3 xl:flex-row">
            <dl class="grid min-w-0 flex-1 grid-cols-2 gap-3 xl:grid-cols-4" aria-label="The dataset in numbers">
                <div v-for="{ icon, label, value, note } in tiles" :key="label" class="flex items-start gap-3 rounded-lg border border-gray-200 bg-white p-3 sm:p-4">
                    <span class="hidden h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-teal-50 text-teal-700 sm:flex"><AppIcon :name="icon" class="!h-5 !w-5" /></span>
                    <div class="flex min-w-0 flex-col-reverse">
                        <dt class="text-sm text-gray-600">{{ label }}<span class="block text-xs text-gray-500">{{ note }}</span></dt>
                        <dd class="text-2xl font-bold leading-tight">{{ number(value) }}</dd>
                    </div>
                </div>
            </dl>
            <a v-if="statistics" :href="statistics" class="group flex items-center gap-3 rounded-lg border border-teal-600 bg-teal-50 p-3 text-teal-800 hover:bg-teal-100 sm:p-4 xl:w-44" v-bind="statistics.startsWith('#') ? {} : { target: '_blank', rel: 'noopener noreferrer' }">
                <AppIcon name="chart" class="!h-5 !w-5" />
                <span class="font-semibold">All statistics</span>
                <AppIcon name="down" class="ml-auto -rotate-90 transition-transform group-hover:translate-x-0.5" />
            </a>
        </div>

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

        <section class="flex flex-col items-center rounded-lg border border-dashed border-gray-300 bg-white px-6 py-10 text-center lg:py-14" aria-labelledby="choose">
            <span class="flex h-16 w-16 items-center justify-center rounded-full bg-teal-50 text-teal-700"><AppIcon name="structure" class="!h-8 !w-8" /></span>
            <h2 id="choose" class="mt-4 text-lg font-bold">Choose a compound</h2>
            <p class="mt-1 max-w-sm text-sm text-gray-600">Select one from the list to see its structure, spectra and assignments.</p>
            <div class="mt-5 flex flex-wrap justify-center gap-2">
                <button type="button" class="chip flex items-center gap-1.5 !px-3 !py-1.5" @click="$emit('search')"><AppIcon name="search" class="text-gray-500" />Search by name</button>
                <button type="button" class="chip flex items-center gap-1.5 !px-3 !py-1.5" @click="$emit('draw')"><AppIcon name="structure" class="text-gray-500" />Search by structure</button>
            </div>
        </section>
    </div>
</template>

<script setup>
/** What the browser shows before a compound is chosen. */
import { computed } from 'vue';
import AppIcon from './AppIcon.vue';
import { collectionName } from './collections.js';
import { commonest, figures } from './overview.js';
import { written } from './solvents.js';
import { isotopes } from './spectra.js';

const props = defineProps({
    samples: { type: Array, required: true },
    groups: { type: Array, required: true },
    status: { type: Object, required: true },
    /** The address of the statistics page, if there is one. */
    statistics: { type: String, default: '' },
});
defineEmits(['narrow', 'search', 'draw']);

const number = (value) => value.toLocaleString('en');
const percent = (part, all) => `${all ? Math.round((100 * part) / all) : 0}%`;

const tiles = computed(() => {
    const f = figures(props.groups, props.samples, props.status);

    return [
        { icon: 'structure', label: 'Compounds', value: f.compounds, note: `${percent(f.fitting, f.compounds)} consistent with their spectra` },
        { icon: 'several', label: 'Samples', value: f.samples, note: `${number(f.unknown)} unidentified` },
        { icon: 'spectrum', label: 'Spectra', value: f.spectra, note: `from ${f.collections} sources` },
        { icon: 'twoD', label: 'Samples with 2D spectra', value: f.twoD, note: `${percent(f.twoD, f.samples)} of all samples` },
    ];
});
const charts = computed(() =>
    [
        { key: 'nuclei', icon: 'spectrum', title: 'Spectra', name: (value) => isotopes(value).replace('-', '–') },
        { key: 'solvent', icon: 'solvent', title: 'Solvents', name: written },
        { key: 'collection', icon: 'collection', title: 'Sources', name: collectionName },
    ].map((chart) => {
        const found = commonest(props.samples, chart.key);

        return { ...chart, ...found, most: found.rows[0]?.count };
    }),
);
</script>
