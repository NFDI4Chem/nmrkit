<template>
    <form class="flex flex-wrap items-center gap-2 text-sm" @submit.prevent="save">
        <label class="flex items-center gap-2">
            <span>DOI of the article</span>
            <input v-model="doi" class="field !mt-0 !w-60" :class="{ '!border-red-500': wanted === null }" maxlength="200" placeholder="Optional" :aria-invalid="wanted === null" />
        </label>
        <button v-if="wanted !== batch.doi" type="submit" class="chip" :disabled="saving || wanted === null">Save</button>
        <InfoTip about="the comparison of the samples">
            <p>Similar compounds of one article are sometimes mixed up. When all samples are checked, each pair is tried with its structures exchanged. With the DOI, the samples that the dataset has from the same article are compared too.</p>
            <p>If both fit better exchanged, a hint is shown. It changes neither the check nor what can be submitted. A sample needs a ¹³C spectrum for this.</p>
        </InfoTip>
        <span v-if="wanted === null" class="text-xs text-red-700" role="alert">A DOI looks like 10.1021/abc123</span>
        <span v-else class="text-xs text-gray-600" :class="{ 'animate-pulse': isComparing(batch) }" role="status">{{ comparisonOf(batch) }}</span>
        <p v-if="error" role="alert" class="w-full text-red-700">{{ error }}</p>
    </form>
</template>

<script setup>
/** The article that the samples of an upload are from, to compare them with those that the dataset has from it. */
import { computed, ref, watch } from 'vue';
import InfoTip from './InfoTip.vue';
import { saveArticle } from './api.js';
import { comparisonOf, doiOf, isComparing } from './uploads.js';

const props = defineProps({ batch: { type: Object, required: true } });
const emit = defineEmits(['changed']);

const doi = ref(props.batch.doi);
const saving = ref(false);
const error = ref(null);
const wanted = computed(() => doiOf(doi.value));
watch(() => props.batch.doi, (now) => (doi.value = now));

async function save() {
    saving.value = true;
    error.value = null;
    try {
        emit('changed', await saveArticle(props.batch.id, wanted.value));
    } catch (e) {
        error.value = e.message;
    } finally {
        saving.value = false;
    }
}
</script>
