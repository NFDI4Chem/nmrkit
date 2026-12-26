<template>
    <div class="grid gap-6 p-4 xl:grid-cols-[minmax(0,1fr)_21rem]">
        <div class="min-w-0 space-y-4">
            <div class="flex flex-wrap items-baseline gap-x-3">
                <h2 class="font-mono text-xl font-bold">{{ sample.id }}</h2>
                <p v-if="compound" class="text-sm text-gray-700">
                    {{ [compound.compound_name || 'No name', compound.cas, compound.formula].filter(Boolean).join(' · ') }}
                </p>
            </div>

            <p v-for="relative in relatives.filter((r) => r.samples.length)" :key="relative.id" class="text-sm text-gray-700">
                Other samples of {{ relative.name }}:
                <template v-for="(other, index) in relative.samples.slice(0, 8)" :key="other.id">
                    {{ index ? ', ' : '' }}<span v-if="other.missing" class="font-mono text-gray-500" title="No standardised copy">{{ other.id }}</span
                    ><a v-else :href="`#${other.id}`" class="font-mono text-teal-600 hover:underline">{{ other.id }}</a>
                </template>
                {{ relative.samples.length > 8 ? `and ${relative.samples.length - 8} more, listed under Compounds` : '' }}
            </p>

            <p v-if="sample.sharing" class="rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-900 first-letter:uppercase">
                {{ sample.sharing }}
            </p>

            <p v-if="error" role="alert" class="text-sm text-red-700">{{ error }}</p>
            <p v-else-if="!experiments" class="text-sm text-gray-500">Opening the bag…</p>
            <template v-else>
                <div v-if="experiments.length" class="flex flex-wrap gap-2" role="group" aria-label="Spectra">
                    <button
                        v-for="experiment in experiments"
                        :key="experiment.key"
                        type="button"
                        class="rounded-md border px-3 py-1.5 text-sm"
                        :class="
                            experiment === active
                                ? 'border-teal-600 bg-teal-600 font-semibold text-white'
                                : 'border-gray-300 bg-white text-gray-800 hover:border-teal-600'
                        "
                        :aria-pressed="experiment === active"
                        @click="open(experiment)"
                    >
                        {{ experiment.title }}
                        <span class="text-xs opacity-80">{{ experiment.place }}</span>
                    </button>
                </div>
                <p v-else class="text-sm text-gray-500">The bag lists no spectra in its bio-schema.json.</p>

                <p v-if="spectrumError" role="alert" class="text-sm text-red-700">{{ spectrumError }}</p>
                <p v-for="warning in prepared?.warnings" :key="warning" class="text-sm text-amber-700">{{ warning }}</p>
                <p v-if="active?.doubtful" class="text-sm text-amber-700">
                    The automatic phasing of this spectrum looks wrong, so its peaks are unreliable.
                </p>
                <p v-if="active?.closed" class="nmrium-host flex items-center justify-center p-6 text-center text-sm text-gray-600">
                    NMRium cannot open this spectrum. Its files are in the bag, in the folder {{ active.place }}.
                </p>
                <label v-if="canShowRaw" class="flex items-center gap-2 text-sm text-gray-700">
                    <input v-model="withRaw" type="checkbox" class="h-4 w-4 accent-teal-600" @change="open(active)" />
                    Also show the raw signal, processed by NMRium
                </label>
                <SpectrumViewer v-if="prepared?.state" :key="opened" :prepared="prepared" />
                <div v-else-if="loading" class="nmrium-host flex items-center justify-center text-sm text-gray-500">
                    Loading {{ active.title }}…
                </div>

                <section v-if="rows.length">
                    <h3 class="text-base font-bold">Spectrum info</h3>
                    <dl class="mt-2 grid gap-x-8 sm:grid-cols-2">
                        <div v-for="row in rows" :key="row.key" class="flex justify-between gap-4 border-b border-gray-100 py-1.5 text-sm">
                            <dt class="text-gray-500">{{ row.label }}</dt>
                            <dd class="break-all text-right">{{ row.value }}</dd>
                        </div>
                    </dl>
                </section>

                <section class="space-y-2">
                    <div class="flex items-center justify-between">
                        <h3 class="text-base font-bold">Bag check</h3>
                        <button
                            type="button"
                            class="rounded-md border border-gray-300 bg-white px-3 py-1.5 text-sm hover:border-teal-600 disabled:opacity-50"
                            :disabled="validating"
                            @click="validate"
                        >
                            Check all files ({{ size }})
                        </button>
                    </div>
                    <ValidationPanel :running="validating" :progress="progress" :result="validation" :algorithm="validation?.algorithm" />
                </section>
            </template>
        </div>

        <div class="min-w-0 space-y-4">
            <RecordInfo v-if="metadata" :id="sample.id" :metadata="metadata" :size="size" :show-names="showNames" />
            <MetadataForm :id="sample.id" :compound="compound" @dirty="$emit('dirty', $event)" @saved="$emit('saved')" />
        </div>
    </div>
</template>

<script setup>
import { computed, markRaw, onMounted, ref, shallowRef } from 'vue';
import ValidationPanel from '@viewer/components/ValidationPanel.vue';
import { loadBagMetadata } from '@viewer/bag/metadata.js';
import { buildSpectrumInfoRows } from '@viewer/bag/spectrumInfo.js';
import { validateBag } from '@viewer/bag/validate.js';
import { prepareLocalNmriumFiles } from '@viewer/nmrium/loadLocal.js';
import MetadataForm from './MetadataForm.vue';
import RecordInfo from './RecordInfo.vue';
import SpectrumViewer from './SpectrumViewer.vue';
import { loadFile, loadFiles } from './api.js';
import { processAsStored } from './processing.js';
import { experimentsOf, hasBoth, onlyExperiment, onlyStored, remoteBag, withoutPictures, withoutRaw } from './bag.js';

const props = defineProps({
    sample: { type: Object, required: true },
    compound: { type: Object, default: null },
    showNames: { type: Boolean, default: true },
    /** Each compound of this sample, with its other samples. */
    relatives: { type: Array, default: () => [] },
});

defineEmits(['dirty', 'saved']);

// NMRium's objects have private fields, so Vue must not wrap them.
const bag = shallowRef(null);
const metadata = shallowRef(null);
const prepared = shallowRef(null);
const experiments = shallowRef(null);
const active = shallowRef(null);
const withRaw = ref(false);
const opened = ref(0);
const loading = ref(false);
const error = ref(null);
const spectrumError = ref(null);
const validating = ref(false);
const validation = ref(null);
const progress = ref({ current: 0, total: 0, path: '' });

const size = computed(() => {
    const bytes = bag.value.entries.reduce((sum, entry) => sum + entry.size, 0);

    return bytes < 1e6 ? `${Math.ceil(bytes / 1e3)} kB` : `${Math.round(bytes / 1e6)} MB`;
});
const canShowRaw = computed(() => Boolean(active.value?.path) && !active.value.closed && hasBoth(onlyExperiment(bag.value, active.value.path)));
const rows = computed(() => {
    const spectrum = prepared.value?.state?.data?.spectra?.[0];

    return active.value ? buildSpectrumInfoRows(spectrum ?? null, active.value.variables) : [];
});

async function open(experiment) {
    const turn = (opened.value += 1); // a slow earlier spectrum must not replace a later one
    active.value = experiment;
    prepared.value = null;
    spectrumError.value = null;
    if (!experiment.path) {
        spectrumError.value = 'The files of this spectrum are not in the bag.';

        return;
    }
    loading.value = !experiment.closed;
    if (experiment.closed) {
        return;
    }
    try {
        const files = onlyExperiment(bag.value, experiment.path);
        const result = await prepareLocalNmriumFiles(
            withRaw.value ? files : withoutRaw(files),
            onlyStored(metadata.value.nmriumParsed, experiment.path),
        );
        if (turn === opened.value) {
            processAsStored(result.state, metadata.value.nmriumParsed, experiment.path);
            prepared.value = markRaw(result);
        }
    } catch (e) {
        if (turn === opened.value) {
            spectrumError.value = e.message;
        }
    } finally {
        if (turn === opened.value) {
            loading.value = false;
        }
    }
}

async function validate() {
    validating.value = true;
    validation.value = null;
    try {
        validation.value = await validateBag(bag.value, { onProgress: (p) => (progress.value = p) });
    } catch (e) {
        error.value = e.message;
    } finally {
        validating.value = false;
    }
}

onMounted(async () => {
    const { id } = props.sample;
    try {
        bag.value = markRaw(remoteBag(id, await loadFiles(id), (path) => loadFile(id, path)));
        metadata.value = await loadBagMetadata(withoutPictures(bag.value));
        experiments.value = experimentsOf(bag.value, metadata.value.datasets, props.sample.not_in_viewer, props.sample.doubtful_phase);
        if (experiments.value.length) {
            await open(experiments.value.find((e) => !e.closed) ?? experiments.value[0]);
        }
    } catch (e) {
        error.value = e.message;
    }
});
</script>
