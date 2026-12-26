<template>
    <div class="flex min-h-screen flex-col lg:h-screen">
        <header class="flex flex-wrap items-center justify-between gap-3 border-b border-gray-200 bg-white px-4 py-2.5">
            <div class="flex items-center gap-3">
                <AppLogo />
                <span class="h-6 w-px bg-gray-200" aria-hidden="true"></span>
                <h1 class="text-lg font-bold">Dataset browser</h1>
            </div>
            <label class="flex items-center gap-2 text-sm text-gray-700">
                <input type="checkbox" class="h-4 w-4 accent-teal-600" :checked="showNames" @change="toggleNames" />
                Show compound names
            </label>
        </header>

        <p v-if="error" role="alert" class="border-b border-red-200 bg-red-50 px-4 py-2 text-sm text-red-800">
            {{ error }}
            <button type="button" class="ml-2 font-semibold underline" @click="load">Try again</button>
        </p>

        <div class="grid min-h-0 flex-1 lg:grid-cols-[19rem_minmax(0,1fr)]">
            <SampleList
                class="max-h-80 border-b border-gray-200 lg:max-h-none lg:border-b-0 lg:border-r"
                :samples="samples"
                :groups="groups"
                :answers="shownAnswers"
                :selected="selected"
                :loading="loading"
                @select="select"
            />
            <main class="min-w-0 lg:overflow-y-auto">
                <SamplePage
                    v-if="sample"
                    :key="sample.id"
                    :sample="sample"
                    :compound="shownAnswers?.samples[sample.id] ?? null"
                    :show-names="showNames"
                    :relatives="relatives"
                    @dirty="dirty = $event"
                    @saved="sample.described = true"
                />
                <p v-else-if="!loading && !error" class="p-10 text-center text-sm text-gray-500">
                    {{ emptyText }}
                </p>
            </main>
        </div>
    </div>
</template>

<script setup>
import { computed, onBeforeUnmount, onMounted, ref, shallowRef } from 'vue';
import AppLogo from '@viewer/components/AppLogo.vue';
import SampleList from './SampleList.vue';
import SamplePage from './SamplePage.vue';
import { loadAnswers, loadGroups, loadSamples } from './api.js';
import { groupByCompound } from './filters.js';

const samples = ref([]);
const links = shallowRef([]);
const answers = shallowRef(null);
const showNames = ref(localStorage.getItem('hide-names') !== 'yes');
const selected = ref(null);
const dirty = ref(false);
const loading = ref(true);
const error = ref(null);

const sample = computed(() => samples.value.find((s) => s.id === selected.value));
const shownAnswers = computed(() => (showNames.value ? answers.value : null));
const groups = computed(() => groupByCompound(links.value, samples.value));
/** The other samples of each compound in the open sample. */
const relatives = computed(() =>
    groups.value
        .filter((group) => group.id && group.samples.some((s) => s.id === selected.value))
        .map((group) => ({
            id: group.id,
            name: shownAnswers.value?.compounds[group.id]?.name || group.id,
            samples: group.samples.filter((s) => s.id !== selected.value),
        })),
);
const emptyText = computed(() => {
    if (!samples.value.length) {
        return 'There are no standardised samples yet. Build them first, then reload this page.';
    }

    return selected.value ? `There is no sample ${selected.value}.` : 'Choose a sample to see its spectra.';
});

const idInAddress = () => decodeURIComponent(window.location.hash.slice(1)) || null;
const mayLeave = () => !dirty.value || window.confirm('Discard the metadata you have not saved?');

async function load() {
    loading.value = true;
    error.value = null;
    try {
        [samples.value, links.value] = await Promise.all([loadSamples(), loadGroups()]);
        selected.value = idInAddress();
        void loadNames();
    } catch (e) {
        error.value = e.message;
    } finally {
        loading.value = false;
    }
}

function select(id) {
    if (id !== selected.value) {
        window.location.hash = id; // onAddress does the rest, also for the back button
    }
}

function onAddress() {
    const id = idInAddress();
    if (id === selected.value) {
        return;
    }
    if (!mayLeave()) {
        window.history.replaceState(null, '', `#${selected.value ?? ''}`);

        return;
    }
    dirty.value = false;
    selected.value = id;
}

function toggleNames(event) {
    showNames.value = event.target.checked;
    localStorage.setItem('hide-names', showNames.value ? 'no' : 'yes');
    void loadNames();
}

async function loadNames() {
    if (!showNames.value || answers.value) {
        return;
    }
    try {
        answers.value = await loadAnswers();
    } catch (e) {
        error.value = e.message;
    }
}

function onUnload(event) {
    if (dirty.value) {
        event.preventDefault();
    }
}

onMounted(() => {
    window.addEventListener('hashchange', onAddress);
    window.addEventListener('beforeunload', onUnload);
    void load();
});
onBeforeUnmount(() => {
    window.removeEventListener('hashchange', onAddress);
    window.removeEventListener('beforeunload', onUnload);
});
</script>
