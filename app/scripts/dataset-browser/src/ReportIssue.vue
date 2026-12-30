<template>
    <div class="fixed right-3 z-40 print:hidden" :class="raised ? 'bottom-24' : 'bottom-3'" @keydown.esc="close">
        <form v-if="open" class="mb-2 w-[min(22rem,calc(100vw-1.5rem))] space-y-2 rounded-lg border border-gray-300 bg-white p-3 text-sm shadow-xl" aria-label="Report an issue" @submit.prevent="send">
            <div class="flex items-center gap-2">
                <h2 class="flex-1 font-bold">Report an issue</h2>
                <button type="button" class="act" aria-label="Close" @click="close"><AppIcon name="close" /></button>
            </div>
            <template v-if="sent">
                <p role="status">Thank you, your report is saved.</p>
                <a :href="`#${ISSUES}`" class="font-semibold text-teal-700 hover:underline" @click="close">All reports</a>
            </template>
            <template v-else>
                <label class="label">What is wrong? <textarea ref="box" v-model="text" class="field" rows="4" maxlength="4000" required></textarea></label>
                <p class="text-xs text-gray-600">Sent with it: this page (<span class="font-mono">{{ page || 'start page' }}</span>) and your name</p>
                <p v-if="error" role="alert" class="text-red-700">{{ error }}</p>
                <button type="submit" class="w-full rounded-md bg-teal-700 px-3 py-2 font-semibold text-white disabled:opacity-50" :disabled="saving || !text.trim()">{{ saving ? 'Sending…' : 'Send report' }}</button>
            </template>
        </form>
        <button ref="button" type="button" class="ml-auto flex items-center gap-1.5 rounded-full border border-gray-300 bg-white px-3 py-2 text-sm font-semibold text-gray-700 shadow-lg hover:border-teal-600 hover:text-teal-700" :aria-expanded="open" @click="open ? close() : show()">
            <AppIcon name="flag" /><span class="max-sm:sr-only">Report issue</span>
        </button>
    </div>
</template>

<script setup>
/** On every page, for anything that looks wrong on it. */
import { nextTick, ref } from 'vue';
import AppIcon from './AppIcon.vue';
import { reportIssue } from './api.js';
import { ISSUES } from './issues.js';

const props = defineProps({
    /** The address of the open page, empty for the start page. */
    page: { type: String, default: '' },
    /** On a phone the page has its own buttons at the bottom. */
    raised: { type: Boolean, default: false },
});
const emit = defineEmits(['sent']);

const open = ref(false);
const text = ref(''); // stays when the form is closed by mistake
const sent = ref(false);
const saving = ref(false);
const error = ref(null);
const button = ref(null);
const box = ref(null);

async function show() {
    open.value = true;
    sent.value = false;
    error.value = null;
    await nextTick();
    box.value?.focus();
}

function close() {
    open.value = false;
    button.value.focus();
}

async function send() {
    saving.value = true;
    error.value = null;
    try {
        emit('sent', await reportIssue({ page: props.page, text: text.value.trim(), window: `${window.innerWidth} × ${window.innerHeight}` }));
        text.value = '';
        sent.value = true;
    } catch (e) {
        error.value = e.message;
    } finally {
        saving.value = false;
    }
}
</script>
