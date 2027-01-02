<template>
    <div class="flex flex-wrap items-center gap-2">
        <button type="button" class="chip" @click="$emit('back')">‹ Uploads</button>
        <h2 class="mr-auto text-xl font-bold">{{ batch.samples.length ? count(batch.samples.length, 'sample') : 'New upload' }}</h2>
        <div v-if="batch.samples.length || batch.removed.length" data-tour="views" class="flex gap-1 rounded-lg bg-gray-100 p-1" role="group" aria-label="View">
            <button type="button" class="segment segment-on" aria-pressed="true">Samples</button>
            <button type="button" class="segment" aria-pressed="false" @click="$emit('open', 'files')">Files</button>
        </div>
        <button v-if="batch.samples.length" type="button" class="chip" data-tour="structures" :aria-expanded="pasting" @click="pasting = !pasting">Add structures</button>
        <button type="button" class="act" aria-label="Delete this upload" title="Delete this upload" :disabled="mine" @click="ask"><AppIcon name="close" /></button>
    </div>

    <div v-if="mine" class="rounded-lg border border-gray-200 bg-white p-3 text-sm" role="status">
        <div class="flex items-center gap-3">
            <span class="flex-1">{{ sending.waiting ? 'No connection. It goes on by itself…' : `Uploading… ${Math.floor(share * 100)}%` }}</span>
            <button type="button" class="font-semibold text-gray-600 underline" @click="stop">Stop</button>
        </div>
        <div class="mt-2 h-1.5 overflow-hidden rounded-full bg-gray-200"><div class="h-full bg-teal-600 transition-[width]" :style="{ width: `${share * 100}%` }"></div></div>
        <p class="mt-1.5 text-xs text-gray-600">Keep this page open until the upload is complete.</p>
    </div>
    <p v-else-if="batch.parts.some((p) => p.state === 'waiting')" class="animate-pulse text-sm text-gray-600" role="status">Unpacking…</p>
    <p v-for="{ key, name, error } in failed" :key="key" class="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-950"><b>{{ name }}</b> {{ error }}</p>

    <p v-if="sending.batch === batch.id && sending.leftOut.length" class="text-xs text-gray-600 [overflow-wrap:anywhere]">{{ count(sending.leftOut.length, 'export') }} left out: {{ sending.leftOut.join(', ') }}</p>

    <form v-if="pasting" class="space-y-2 rounded-lg border border-gray-200 bg-white p-3" @submit.prevent="saveTable">
        <label class="label">
            One line per sample: folder and SMILES or InChI
            <textarea v-model="table" class="field font-mono" rows="6" spellcheck="false" :placeholder="example"></textarea>
        </label>
        <div class="flex items-center gap-3">
            <button type="submit" class="rounded-md bg-teal-700 px-3 py-1.5 text-sm font-semibold text-white disabled:opacity-50" :disabled="saving || !table.trim()">Assign</button>
            <InfoTip about="the table">
                <p>Paste two columns from a spreadsheet, or lines with a comma between folder and structure.</p>
                <p>A file structures.csv or a .mol file in the uploaded folder is used automatically.</p>
            </InfoTip>
        </div>
    </form>
    <div v-if="notices.length" class="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-950">
        <p v-for="notice in notices" :key="notice" class="[overflow-wrap:anywhere]">{{ notice }}</p>
    </div>
    <p v-if="error" role="alert" class="text-sm text-red-700">{{ error }}</p>

    <template v-if="batch.samples.length">
        <UploadArticle :batch="batch" @changed="$emit('changed', $event)" />
        <div class="flex gap-1 overflow-x-auto rounded-lg bg-gray-100 p-1 sm:w-fit" role="group" aria-label="Show">
            <button v-for="[key, name, which] in LISTS" :key="key" type="button" class="segment" :class="{ 'segment-on': list === key }" :aria-pressed="list === key" @click="list = key">{{ name }} <span class="text-xs font-normal tabular-nums">{{ batch.samples.filter(which).length }}</span></button>
        </div>
        <ul data-tour="list" class="divide-y divide-gray-200 overflow-hidden rounded-lg border border-gray-200 bg-white">
            <li v-for="sample in rows" :key="sample.id" class="flex items-center gap-2 px-3 hover:bg-teal-50/50" :class="{ 'opacity-60': sample.left_out }">
                <span v-if="limits.nmrxiv && batch.samples.some(isReady)" class="w-5 shrink-0">
                    <input v-if="isReady(sample)" type="checkbox" class="h-4 w-4 align-middle accent-teal-600" :checked="!chosen.out.has(sample.id)" :aria-label="`Submit ${sample.name}`" @change="toggle(sample.id)" />
                </span>
                <button type="button" class="flex min-w-0 flex-1 items-center gap-3 py-2 text-left" @click="$emit('open', sample.id)">
                    <!-- eslint-disable-next-line vue/no-v-html -->
                    <span v-if="sample.structure" class="h-16 w-24 shrink-0 max-sm:hidden" aria-hidden="true" v-html="thumbnail(sample.structure.smiles)"></span>
                    <span v-else class="flex h-16 w-24 shrink-0 items-center justify-center rounded border border-dashed border-gray-300 text-lg text-gray-400 max-sm:hidden" aria-hidden="true">?</span>
                    <span class="min-w-0 flex-1">
                        <span class="block text-sm font-semibold [overflow-wrap:anywhere]">{{ sample.name }}</span>
                        <span class="block text-xs text-gray-600">{{ [sample.structure && formatFormula(sample.structure.formula), ...kindsOf(sample)].filter(Boolean).join(' · ') }}</span>
                        <span v-if="hint(sample)" class="block text-xs text-amber-800">{{ hint(sample) }}</span>
                        <span v-if="!isSubmitted(sample) && asksForPeaks(sample)" class="block text-xs text-sky-800">No peaks assigned yet</span>
                        <span v-else-if="assignedOf(sample)" class="block text-xs text-gray-600">{{ assignedOf(sample) }}</span>
                        <span v-for="other in sample.exchanges ?? []" :key="other.with" class="block text-xs text-sky-800 [overflow-wrap:anywhere]">{{ other.label }}</span>
                    </span>
                </button>
                <span class="shrink-0 max-sm:max-w-[7rem] max-sm:text-right"><UploadState :sample="sample" /></span>
            </li>
            <li v-if="!rows.length" class="p-8 text-center text-sm text-gray-600">No samples here</li>
        </ul>
        <DropZone v-if="batch.samples.length < limits.mostSamples" class="flex flex-wrap items-center justify-center gap-3 p-3 text-sm text-gray-600" :disabled="isSending" @files="$emit('files', $event)">Add more samples</DropZone>
        <div v-if="limits.nmrxiv && (ready.length || list === 'ready')" data-tour="submit" class="sticky bottom-0 -mx-3 flex max-lg:pr-16 lg:max-2xl:pr-36 items-center gap-3 border-t border-gray-200 bg-white px-3 py-2.5 sm:mx-0 sm:rounded-lg sm:border sm:shadow-lg">
            <span class="flex-1 text-sm">{{ ready.length }} of {{ count(batch.samples.filter(isReady).length, 'sample') }} selected</span>
            <button type="button" class="rounded-md bg-teal-700 px-4 py-2 text-sm font-semibold text-white disabled:opacity-50" :disabled="!ready.length" @click="$emit('submit')">Submit to nmrXiv…</button>
        </div>
    </template>
    <DropZone v-else-if="!mine && !batch.parts.some((p) => p.state === 'waiting')" class="space-y-3 px-4 py-10" @files="$emit('files', $event)"><p class="text-sm text-gray-600">Nothing is uploaded yet.</p></DropZone>
</template>

<script setup>
/** The samples of an upload. */
import { computed, inject, ref } from 'vue';
import { formatFormula } from '@viewer/bag/chem.js';
import AppIcon from './AppIcon.vue';
import DropZone from './DropZone.vue';
import InfoTip from './InfoTip.vue';
import UploadArticle from './UploadArticle.vue';
import UploadState from './UploadState.vue';
import { saveStructureTable } from './api.js';
import { isSending, sending, share, stop } from './sending.js';
import { thumbnail } from './structure.js';
import { LISTS, asksForPeaks, assignedOf, count, isReady, isSubmitted, kindsOf, needsReason, working } from './uploads.js';

const props = defineProps({
    batch: { type: Object, required: true },
    limits: { type: Object, required: true },
    /** { out }: the ready samples that the person does not want to submit. */
    chosen: { type: Object, required: true },
});
const emit = defineEmits(['choose', 'changed', 'files', 'open', 'submit', 'back', 'remove']);

const example = 'sample-01, CCO\nsample-02, c1ccccc1';
const list = ref('all');
const pasting = ref(false);
const table = ref('');
const unread = ref([]);
const saving = ref(false);
const error = ref(null);
const ready = inject('chosen');
const mine = computed(() => isSending.value && sending.batch === props.batch.id);
const rows = computed(() => props.batch.samples.filter(LISTS.find(([key]) => key === list.value)[2]));
const notices = computed(() => [...unread.value, ...props.batch.problems]);
const failed = computed(() => [
    ...props.batch.parts.filter((p) => p.error).map((p, key) => ({ key, ...p })),
    ...(mine.value ? [] : props.batch.parts.filter((p) => p.state === 'sending').map((p, key) => ({ key: `s${key}`, name: p.name, error: 'did not arrive completely. Please upload it again.' }))),
    ...(sending.batch === props.batch.id ? sending.parts.filter((p) => p.error).map((p, key) => ({ key: `u${key}`, name: p.name, error: p.error })) : []),
]);

/** What a person should see in the list already. */
function hint(sample) {
    if (sample.left_out || isSubmitted(sample) || working(sample)) {
        return '';
    }
    if (sample.submission?.state === 'failed') {
        return sample.submission.error;
    }
    if (sample.in_dataset.some((known) => known.same)) {
        return sample.obstacle || 'This measurement is in the dataset already';
    }
    if (sample.verdict && needsReason(sample) && !sample.reason) {
        return 'Needs your comment before it can be submitted';
    }

    return sample.unreadable || sample.error || (sample.not_compared ? sample.obstacle : '');
}

function toggle(id) {
    const out = new Set(props.chosen.out);
    out.delete(id) || out.add(id);
    emit('choose', { out });
}

async function saveTable() {
    saving.value = true;
    error.value = null;
    try {
        const news = await saveStructureTable(props.batch.id, table.value);
        unread.value = news.unread;
        emit('changed', news);
        if (!news.unread.length) {
            table.value = '';
            pasting.value = false;
        }
    } catch (e) {
        error.value = e.message;
    } finally {
        saving.value = false;
    }
}

function ask() {
    if (window.confirm(`Delete this upload with ${count(props.batch.samples.length, 'sample')}? What is published in nmrXiv stays there.`)) {
        emit('remove');
    }
}
</script>
