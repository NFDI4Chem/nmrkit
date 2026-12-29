<template>
    <div class="mx-auto max-w-6xl space-y-4 p-4 lg:p-6">
        <div class="flex flex-col gap-3 xl:flex-row">
            <dl class="grid min-w-0 flex-1 grid-cols-2 gap-3 xl:grid-cols-4" aria-label="The dataset in numbers">
                <div v-for="{ icon, label, value, note, checks, about } in tiles" :key="label" class="flex items-start gap-3 rounded-lg border border-gray-200 bg-white p-3 sm:p-4">
                    <span class="hidden h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-teal-50 text-teal-700 sm:flex"><AppIcon :name="icon" class="!h-5 !w-5" /></span>
                    <div class="flex min-w-0 flex-col-reverse">
                        <dt class="text-sm text-gray-600">
                            {{ label }}
                            <InfoTip v-if="checks" class="!flex" about="the agreement with the spectra" :width="352">
                                <template #label><span class="text-xs text-gray-500 underline decoration-dotted underline-offset-2">{{ note }}</span></template>
                                <p>The quick check compares the measured signals of each compound with the shifts predicted from its structure.</p>
                                <table class="w-full">
                                    <tbody>
                                        <tr v-for="row in checks" :key="row.verdict" class="border-t border-gray-100 align-top">
                                            <td class="py-1.5 pr-2"><Verdict :verdict="row.verdict" /></td>
                                            <td class="py-1.5 pr-3 text-right tabular-nums whitespace-nowrap"><b class="block text-gray-900">{{ number(row.count) }}</b>{{ row.share }}</td>
                                            <td class="py-1.5">{{ row.means }}</td>
                                        </tr>
                                    </tbody>
                                </table>
                                <p>Consistent is no proof: a similar isomer can fit the same spectra.</p>
                            </InfoTip>
                            <InfoTip v-else-if="about" class="!flex" :about="label">
                                <template #label><span class="text-xs text-gray-500 underline decoration-dotted underline-offset-2">{{ note }}</span></template>
                                <p v-for="text in about" :key="text">{{ text }}</p>
                            </InfoTip>
                            <span v-else class="block text-xs text-gray-500">{{ note }}</span>
                        </dt>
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

        <div v-if="news.length" class="flex flex-wrap gap-2">
            <button v-for="{ kind, text } in news" :key="kind" type="button" class="flex items-center gap-2 rounded-lg border border-sky-300 bg-sky-50 px-3 py-2 text-sm font-semibold text-sky-900 hover:bg-sky-100" @click="$emit('narrow', 'news', kind)"><AppIcon name="news" />{{ text }}</button>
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
import InfoTip from './InfoTip.vue';
import Verdict from './Verdict.vue';
import { collectionName } from './collections.js';
import { commonest, figures, NOT_CHECKED } from './overview.js';
import { NEW_DAYS, NEWS, newSamples } from './filters.js';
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
const percent = (part, all) => {
    const share = all ? (100 * part) / all : 0;

    return share > 0 && share < 1 ? `${share < 0.1 ? 'under 0.1' : share.toFixed(1)}%` : `${Math.round(share)}%`;
};

const MEANINGS = {
    fits: 'The signals match the structure.',
    'look at it': 'A signal is missing or shifted. A person should review it.',
    'cannot tell': 'Too few usable signals to judge.',
    'does not fit': 'The spectra contradict the structure.',
    [NOT_CHECKED]: 'New, the quick check has not run yet.',
};

const tiles = computed(() => {
    const f = figures(props.groups, props.samples, props.status);
    const checks = ['fits', 'look at it', 'cannot tell', 'does not fit', NOT_CHECKED]
        .filter((verdict) => f.checks[verdict] || verdict !== NOT_CHECKED)
        .map((verdict) => ({ verdict, count: f.checks[verdict], share: percent(f.checks[verdict], f.compounds), means: MEANINGS[verdict] }));

    return [
        { icon: 'structure', label: 'Compounds', value: f.compounds, note: `${percent(f.checks.fits, f.compounds)} of structures agree with their measured spectra`, checks },
        { icon: 'several', label: 'Samples', value: f.samples, note: `${number(f.unknown)} unidentified`, about: ['Unidentified: the structure of the sample is not known.', 'Only samples with spectra that can be opened here are counted. The statistics page counts the others too.'] },
        { icon: 'spectrum', label: 'Spectra', value: f.spectra, note: `from ${f.collections} sources` },
        { icon: 'twoD', label: 'Samples with 2D spectra', value: f.twoD, note: `${percent(f.twoD, f.samples)} of all samples` },
    ];
});
/** What came in the last days; nothing stands here otherwise. */
const news = computed(() => {
    const found = newSamples(props.groups);

    return Object.keys(NEWS)
        .filter((kind) => found[kind].size)
        .map((kind) => ({ kind, text: `${number(found[kind].size)} ${kind === 'added' ? 'new' : 'newly identified'} ${found[kind].size === 1 ? 'sample' : 'samples'} in the last ${NEW_DAYS} days` }));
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
