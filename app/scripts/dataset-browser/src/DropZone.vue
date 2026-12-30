<template>
    <div class="rounded-lg border-2 border-dashed text-center transition-colors" :class="over ? 'border-teal-600 bg-teal-50' : 'border-gray-300 bg-white'" @dragenter.prevent="over = true" @dragover.prevent="over = true" @dragleave="leave" @drop.prevent="drop">
        <slot></slot>
        <div class="flex flex-wrap items-center justify-center gap-2">
            <button type="button" class="chip flex items-center gap-1.5 !px-3 !py-1.5 font-semibold" :disabled="disabled" @click="folder.click()"><AppIcon name="upload" class="text-teal-700" />Choose folder</button>
            <button type="button" class="chip !px-3 !py-1.5 font-semibold" :disabled="disabled" @click="files.click()">Choose files or zip</button>
        </div>
        <input ref="folder" type="file" webkitdirectory multiple class="hidden" aria-label="Folder with spectra" @change="choose" />
        <input ref="files" type="file" multiple class="hidden" aria-label="Files with spectra" @change="choose" />
    </div>
</template>

<script setup>
/** Takes folders and files, dropped or chosen. */
import { ref } from 'vue';
import AppIcon from './AppIcon.vue';
import { chosenFiles, droppedFiles } from './uploads.js';

const props = defineProps({ disabled: { type: Boolean, default: false } });
/** With a promise of [{ path, file }]: a large folder takes a moment to read. */
const emit = defineEmits(['files']);

const folder = ref(null);
const files = ref(null);
const over = ref(false);
const leave = (event) => (over.value = event.currentTarget.contains(event.relatedTarget));

function drop(event) {
    over.value = false;
    if (!props.disabled) {
        emit('files', droppedFiles(event.dataTransfer));
    }
}
function choose({ target }) {
    const chosen = chosenFiles(target.files);
    target.value = ''; // so that the same folder can be chosen again
    if (chosen.length) {
        emit('files', Promise.resolve(chosen));
    }
}
</script>
