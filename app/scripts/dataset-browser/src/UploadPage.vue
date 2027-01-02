<template>
    <main class="flex-1 lg:overflow-y-auto p-3 sm:p-4">
        <div class="mx-auto space-y-3 pb-14" :class="sample ? 'max-w-[100rem]' : 'max-w-5xl'">
            <p v-if="error" role="alert" class="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800">{{ error }}</p>
            <p v-if="!limits && !error" class="text-sm text-gray-600" role="status">Loading…</p>
            <div v-if="limits && page !== 'guide'" class="float-right ml-2 flex gap-1.5">
                <button type="button" class="chip flex items-center gap-1" data-tour="guide" @click="$emit('go', GUIDE)"><AppIcon name="book" />Guide</button>
                <button v-if="page" type="button" class="chip flex items-center gap-1" @click="startTour"><AppIcon name="route" />Tour</button>
            </div>
            <UploadGuide v-if="limits && id === GUIDE" :limits="limits" @back="$emit('go', '')" />
            <UploadStart v-else-if="limits && !id" :limits="limits" :uploads="limits.uploads" @files="send($event)" @open="$emit('go', $event)" @remove="remove" @account="setAccount" />
            <template v-else-if="limits && batch">
                <UploadSubmit v-if="open === SUBMIT" :key="id" :batch="batch" :limits="limits" @changed="take" @account="setAccount" @open="$emit('go', `${id}/${$event}`)" @back="$emit('go', id)" />
                <UploadFiles v-else-if="open === FILES" :key="`${id} files`" :batch="batch" :limits="limits" @changed="take" @files="send($event, id)" @back="$emit('go', id)" @open="$emit('go', `${id}/${$event}`)" />
                <UploadSample v-else-if="sample" :key="sample.id" :batch="batch" :sample="sample" :limits="limits" @changed="take" @back="$emit('go', id)" @open="$emit('go', `${id}/${$event}`)" />
                <UploadList v-else :key="id" :batch="batch" :limits="limits" :chosen="chosen" @choose="chosen = $event" @changed="take" @files="send($event, id)" @open="$emit('go', `${id}/${$event}`)" @submit="$emit('go', `${id}/${SUBMIT}`)" @back="$emit('go', '')" @remove="remove(id)" />
            </template>
            <p v-else-if="limits && !error" class="text-sm text-gray-600" role="status">Loading…</p>
        </div>
        <UploadTour v-if="tour" :steps="tour" @end="endTour(page)" @never="endTour('none')" />
    </main>
</template>

<script setup>
/** Own spectra: upload, check, and publish in nmrXiv. The address says which upload is open, and which sample of it. */
import { computed, nextTick, onBeforeUnmount, onMounted, provide, ref, shallowRef, watch } from 'vue';
import AppIcon from './AppIcon.vue';
import UploadFiles from './UploadFiles.vue';
import UploadGuide from './UploadGuide.vue';
import UploadList from './UploadList.vue';
import UploadSample from './UploadSample.vue';
import UploadStart from './UploadStart.vue';
import UploadSubmit from './UploadSubmit.vue';
import UploadTour from './UploadTour.vue';
import { deleteUpload, loadUpload, loadUploads } from './api.js';
import { begin, isSending, sending } from './sending.js';
import { TOURS, remember, startsItself } from './tour.js';
import { isBusy, isComparing, isReady } from './uploads.js';

const SUBMIT = 'submit';
const FILES = 'files';
const GUIDE = 'guide';
const OFTEN = 2000; // milliseconds between questions to the server while it works
const SELDOM = 8000; // while files are arriving, or nmrXiv is at work

const props = defineProps({
    /** '', 'guide', '<upload>', '<upload>/<sample>', '<upload>/files' or '<upload>/submit'. */
    address: { type: String, required: true },
});
const emit = defineEmits(['go']);

const limits = shallowRef(null); // with the list of uploads
const batch = shallowRef(null);
const error = ref(null);
/** The samples to submit: those that are ready, but for the ones that the person took out. */
const chosen = shallowRef({ out: new Set() });
provide('chosen', computed(() => (batch.value?.samples ?? []).filter((s) => isReady(s) && !chosen.value.out.has(s.id))));
const id = computed(() => props.address.split('/')[0]);
const open = computed(() => props.address.split('/')[1] ?? '');
const sample = computed(() => batch.value?.samples.find((s) => s.id === open.value));

let turn = 0; // an answer that comes after a newer one must not replace it
function take(news) {
    turn += 1;
    if (news.id === id.value) {
        batch.value = news;
        plan();
    }
}

let timer = null;
function plan() {
    clearTimeout(timer);
    if (batch.value && (isBusy(batch.value) || isComparing(batch.value) || (isSending.value && sending.batch === id.value))) {
        timer = setTimeout(refresh, isBusy({ ...batch.value, samples: batch.value.samples.map((s) => ({ ...s, submission: null })) }) ? OFTEN : SELDOM);
    }
}

async function refresh() {
    const mine = (turn += 1);
    const wanted = id.value;
    try {
        const news = await loadUpload(wanted);
        if (mine === turn && wanted === id.value) {
            error.value = null;
            take(news);
        }
    } catch (e) {
        if (mine === turn && wanted === id.value) {
            error.value = e.message;
            if (e.status === 404) {
                batch.value = null;
            } else {
                timer = setTimeout(refresh, SELDOM); // the server is away while it is updated
            }
        }
    }
}

async function loadList() {
    try {
        limits.value = await loadUploads();
        error.value = null;
    } catch (e) {
        error.value = e.message;
    }
}

async function send(files, into = '') {
    error.value = null;
    try {
        const made = await begin(await files, limits.value, into);
        if (made === id.value) {
            await refresh();
        } else {
            emit('go', made);
        }
    } catch (e) {
        error.value = e.message;
    }
}

async function remove(which) {
    try {
        await deleteUpload(which);
        if (which === id.value) {
            emit('go', '');
        } else {
            await loadList();
        }
    } catch (e) {
        error.value = e.message;
    }
}

function setAccount(account) {
    limits.value = { ...limits.value, account, trouble: '' };
    if (batch.value) {
        batch.value = { ...batch.value, account };
    }
}

// The walk-through of the page that is open
const page = computed(() => {
    if (!limits.value || id.value === GUIDE) {
        return id.value === GUIDE ? GUIDE : '';
    }
    if (!id.value) {
        return 'start';
    }
    if (!batch.value?.samples.length) {
        return '';
    }

    return open.value === SUBMIT ? 'submit' : open.value === FILES ? 'files' : sample.value ? 'sample' : 'list';
});
const tour = shallowRef(null);
function startTour() {
    const steps = (TOURS[page.value] ?? []).filter(({ target }) => !target || document.querySelector(`[data-tour="${target}"]`)?.getClientRects().length);
    tour.value = steps.length ? steps : null;
}
function endTour(what) {
    remember(what);
    tour.value = null;
}
watch(
    () => (page.value && !isSending.value && !(batch.value && batch.value.parts.some((p) => p.state === 'waiting')) ? page.value : ''),
    async (now) => {
        tour.value = null;
        if (startsItself(now)) {
            await nextTick();
            startTour();
        }
    },
);

watch(id, (now) => {
    clearTimeout(timer);
    turn += 1;
    batch.value = null;
    error.value = null;
    chosen.value = { out: new Set() };
    void (now === GUIDE ? null : now ? refresh() : loadList());
});
watch(isSending, () => id.value && refresh()); // the last part has arrived
onMounted(async () => {
    await loadList();
    if (id.value && id.value !== GUIDE) {
        await refresh();
    }
});
onBeforeUnmount(() => {
    turn += 1;
    clearTimeout(timer);
});
</script>
