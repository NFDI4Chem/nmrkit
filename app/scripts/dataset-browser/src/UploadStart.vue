<template>
    <div class="flex items-center gap-2">
        <h2 class="text-xl font-bold">Upload</h2>
        <InfoTip about="uploads" :width="340">
            <p>A sample is one folder with its experiments: Bruker or Varian folders, or JEOL and JCAMP-DX files.</p>
            <p>To upload many samples, drop their folders here together, or choose the folder that contains them.</p>
            <p>At most {{ limits.mostSamples }} samples and {{ megabytes(limits.mostBatch) }} at once, {{ megabytes(limits.mostSample) }} per sample.</p>
            <p>Uploads are visible only to you. They are deleted after {{ limits.days }} days.</p>
        </InfoTip>
    </div>
    <DropZone class="space-y-3 px-4 py-10" data-tour="drop" :disabled="isSending" @files="$emit('files', $event)">
        <p class="font-semibold">Drop your sample folders here</p>
        <p class="text-sm text-gray-600">Each sample is checked against its structure. Consistent ones can be published in nmrXiv.</p>
    </DropZone>
    <p v-if="!limits.nmrxiv" class="text-sm text-gray-600">Publishing in nmrXiv is not switched on yet. You can check your samples.</p>
    <UploadAccount v-if="limits.nmrxiv" :account="limits.account" :limits="limits" @account="$emit('account', $event)" />
    <section v-if="uploads.length" aria-label="Your uploads">
        <h3 class="mb-1.5 text-sm font-bold">Your uploads</h3>
        <ul class="divide-y divide-gray-200 rounded-lg border border-gray-200 bg-white text-sm">
            <li v-for="upload in uploads" :key="upload.id" class="flex items-center gap-3 px-3 py-2">
                <button type="button" class="min-w-0 flex-1 text-left font-semibold text-teal-700 hover:underline" @click="$emit('open', upload.id)">{{ when(upload.created) }}</button>
                <span class="text-gray-600">{{ count(upload.samples, 'sample') }}<template v-if="upload.published">, {{ upload.published }} published</template></span>
                <button type="button" class="act" :aria-label="`Delete the upload of ${when(upload.created)}`" title="Delete" @click="ask(upload)"><AppIcon name="close" /></button>
            </li>
        </ul>
    </section>
</template>

<script setup>
import AppIcon from './AppIcon.vue';
import DropZone from './DropZone.vue';
import InfoTip from './InfoTip.vue';
import UploadAccount from './UploadAccount.vue';
import { isSending } from './sending.js';
import { count, megabytes } from './uploads.js';

defineProps({
    /** From loadUploads. */
    limits: { type: Object, required: true },
    uploads: { type: Array, required: true },
});
const emit = defineEmits(['files', 'open', 'remove', 'account']);
const when = (at) => new Date(at).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });

function ask(upload) {
    if (window.confirm(`Delete this upload with ${count(upload.samples, 'sample')}? What is published in nmrXiv stays there.`)) {
        emit('remove', upload.id);
    }
}
</script>
