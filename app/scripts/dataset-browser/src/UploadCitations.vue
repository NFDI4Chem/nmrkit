<template>
    <section class="space-y-2 rounded-lg border border-gray-200 bg-white p-3 text-sm" data-tour="citations">
        <h3 class="font-bold">Citations <span class="font-normal text-gray-600">{{ needed ? '' : 'optional' }}</span></h3>
        <div class="flex flex-wrap items-end gap-2">
            <label class="label min-w-0 flex-1 basis-60 sm:max-w-sm">DOI of the article <input v-model="doi" class="field" :class="{ '!border-red-500': doiOf(doi) === null }" placeholder="10.1021/…" :aria-invalid="doiOf(doi) === null" @keydown.enter.prevent="find" /></label>
            <button type="button" class="chip !py-1.5 font-semibold" :disabled="busy || !doiOf(doi)" @click="find">{{ busy ? 'Searching…' : 'Find and add' }}</button>
            <button type="button" class="chip !py-1.5" @click="citations.push({ title: '', authors: '', text: '', doi: '' })">Enter by hand</button>
        </div>
        <p v-if="note" class="text-xs text-amber-800" role="status">{{ note }}</p>
        <p v-if="offered.length" class="flex flex-wrap items-center gap-2 rounded-md border border-sky-200 bg-sky-50 px-2.5 py-1.5 text-sky-950">
            <span class="flex-1 basis-60">The article has {{ count(offered.length, 'author') }}: {{ offered.slice(0, 4).map((a) => a.family).join(', ') }}{{ offered.length > 4 ? '…' : '' }}</span>
            <button type="button" class="chip font-semibold" @click="take">Use as authors</button>
        </p>
        <ol class="space-y-2">
            <li v-for="(citation, index) in citations" :key="index" class="rounded-md border border-gray-200 p-2.5">
                <div v-if="opened !== index && citation.title && citation.authors" class="flex items-start gap-1">
                    <p class="min-w-0 flex-1 [overflow-wrap:anywhere]"><b>{{ citation.title }}</b><br />{{ citation.authors }}<br /><span class="text-gray-600">{{ [citation.text, citation.doi].filter(Boolean).join(' · ') }}</span></p>
                    <button type="button" class="act" aria-label="Edit this citation" title="Edit" @click="opened = index"><AppIcon name="described" /></button>
                    <button type="button" class="act" aria-label="Remove this citation" title="Remove" @click="remove(index)"><AppIcon name="close" /></button>
                </div>
                <div v-else class="grid gap-2 sm:grid-cols-2" @focusin="opened = index">
                    <label class="label sm:col-span-2">Title * <input v-model="citation.title" class="field" maxlength="500" /></label>
                    <label class="label sm:col-span-2">Authors * <input v-model="citation.authors" class="field" maxlength="2000" /></label>
                    <label class="label">Journal, year, pages <input v-model="citation.text" class="field" maxlength="500" /></label>
                    <label class="label">DOI <input v-model="citation.doi" class="field" :class="{ '!border-red-500': doiOf(citation.doi) === null }" maxlength="200" /></label>
                    <div class="flex gap-2 sm:col-span-2"><button type="button" class="chip" @click="opened = -1">Done</button><button type="button" class="chip" @click="remove(index)">Remove</button></div>
                </div>
            </li>
        </ol>
    </section>
</template>

<script setup>
/** The articles about the data. A DOI finds the rest, as in nmrXiv. */
import { ref } from 'vue';
import AppIcon from './AppIcon.vue';
import { findArticle } from './api.js';
import { count, doiOf } from './uploads.js';

const props = defineProps({
    needed: { type: Boolean, required: true },
    /** The DOI that the person gave for the comparison of the samples. */
    known: { type: String, default: '' },
});
const emit = defineEmits(['authors']);
const citations = defineModel({ type: Array, required: true });

const doi = ref(citations.value.some((c) => c.doi === props.known) ? '' : props.known);
const busy = ref(false);
const note = ref('');
const offered = ref([]); // authors of the article that was found last
const opened = ref(-1);

async function find() {
    const wanted = doiOf(doi.value);
    if (!wanted || busy.value) {
        return;
    }
    if (citations.value.some((c) => c.doi.toLowerCase() === wanted.toLowerCase())) {
        note.value = 'This article is in the list already.';

        return;
    }
    busy.value = true;
    note.value = '';
    try {
        const found = await findArticle(wanted);
        citations.value.push(found?.citation ?? { title: '', authors: '', text: '', doi: wanted });
        offered.value = found?.authors ?? [];
        note.value = found ? '' : 'This DOI is not known yet. Please enter the rest by hand.';
        doi.value = '';
    } catch (e) {
        citations.value.push({ title: '', authors: '', text: '', doi: wanted });
        note.value = e.message;
        doi.value = '';
    } finally {
        busy.value = false;
    }
}
function take() {
    emit('authors', offered.value);
    offered.value = [];
}
function remove(index) {
    citations.value.splice(index, 1);
    opened.value = -1;
}
</script>
