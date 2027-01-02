<template>
    <div class="flex flex-wrap items-center gap-2">
        <button type="button" class="chip" @click="$emit('back')">‹ All samples</button>
        <h2 class="mr-auto text-xl font-bold">Files</h2>
        <div class="flex gap-1 rounded-lg bg-gray-100 p-1" role="group" aria-label="View">
            <button type="button" class="segment" aria-pressed="false" @click="$emit('back')">Samples</button>
            <button type="button" class="segment segment-on" aria-pressed="true">Files</button>
        </div>
    </div>

    <DropZone v-if="batch.samples.length < limits.mostSamples" class="flex flex-wrap items-center justify-center gap-3 p-3 text-sm text-gray-600" data-tour="drop" :disabled="isSending" @files="$emit('files', $event)"><span>Drop folders or files here to add samples. <span class="text-xs">Zip archives are unpacked.</span></span></DropZone>
    <p v-if="sending.batch === batch.id && isSending" class="text-sm text-gray-600" role="status">Uploading… {{ Math.floor(share * 100) }}%. Keep this page open.</p>
    <p class="flex items-center gap-1 text-xs text-gray-600">
        Each folder here is one sample. Drag an experiment to another sample if it belongs there.
        <InfoTip about="the files">
            <p>The measured files are never changed. A moved experiment is checked again with the structure of its new sample.</p>
            <p><a :href="`${GUIDES}folder-structure`" target="_blank" rel="noopener noreferrer" class="text-teal-700 underline">Folder structure in nmrXiv</a></p>
        </InfoTip>
    </p>

    <FileBrowser :batch="batch" :limits="limits" :receives="!isSending && batch.samples.length < limits.mostSamples" @changed="$emit('changed', $event)" @open="$emit('open', $event)" @receive="$emit('files', droppedFiles($event))" />

    <p v-if="error" role="alert" class="text-sm text-red-700">{{ error }}</p>
    <details v-if="batch.removed.length" class="rounded-lg border border-gray-200 bg-white px-3 py-2 text-sm">
        <summary class="cursor-pointer font-semibold">Removed ({{ batch.removed.length }})</summary>
        <ul class="mt-2 divide-y divide-gray-100">
            <li v-for="gone in batch.removed" :key="gone.id" class="flex items-center gap-3 py-1">
                <span class="min-w-0 flex-1 [overflow-wrap:anywhere]">{{ gone.in }}<template v-if="gone.experiment"> / <span class="font-mono text-xs">{{ gone.experiment }}</span></template></span>
                <button type="button" class="chip" :disabled="busy" @click="restore([gone.id])">Restore</button>
            </li>
        </ul>
        <div class="mt-2 flex flex-wrap gap-2 border-t border-gray-200 pt-2">
            <button type="button" class="chip" :disabled="busy" @click="restore(batch.removed.map((r) => r.id))">Restore all</button>
            <button type="button" class="chip !text-red-700" :disabled="busy" @click="empty">Delete for good</button>
        </div>
    </details>
    <p v-if="batch.not_kept.length" class="text-xs text-gray-600 [overflow-wrap:anywhere]">Not kept, because they belong to no sample or are too large: {{ batch.not_kept.join(', ') }}</p>
</template>

<script setup>
/** All files of an upload. */
import { ref } from 'vue';
import DropZone from './DropZone.vue';
import FileBrowser from './FileBrowser.vue';
import InfoTip from './InfoTip.vue';
import { emptyRemoved, restoreUploaded } from './api.js';
import { isSending, sending, share } from './sending.js';
import { GUIDES, count, droppedFiles } from './uploads.js';

const props = defineProps({
    batch: { type: Object, required: true },
    limits: { type: Object, required: true },
});
const emit = defineEmits(['changed', 'files', 'back', 'open']);

const busy = ref(false);
const error = ref(null);
async function run(work) {
    busy.value = true;
    error.value = null;
    try {
        emit('changed', await work());
    } catch (e) {
        error.value = e.message;
    } finally {
        busy.value = false;
    }
}
const restore = (ids) => run(() => restoreUploaded(props.batch.id, ids));
function empty() {
    if (window.confirm(`Delete ${count(props.batch.removed.length, 'removed item')} for good? This cannot be undone.`)) {
        void run(() => emptyRemoved(props.batch.id));
    }
}
</script>
