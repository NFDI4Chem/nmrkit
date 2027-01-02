<template>
    <div class="flex items-center gap-2">
        <button type="button" class="chip shrink-0" @click="$emit('back')">‹ All samples</button>
        <h2 class="text-xl font-bold">Submit to nmrXiv</h2>
    </div>
    <p v-if="limits.nmrxiv && siteName(limits.nmrxiv) !== 'nmrXiv'" class="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-950">Trial: samples go to {{ siteName(limits.nmrxiv) }}, not to nmrxiv.org. You need an account there.</p>
    <p v-if="!limits.nmrxiv" class="text-sm text-gray-600">Publishing in nmrXiv is not switched on yet.</p>
    <p v-else-if="!samples.length" class="text-sm text-gray-600">No sample is selected.</p>
    <form v-else class="space-y-3" @submit.prevent="ask">
        <UploadAccount :account="batch.account" :limits="limits" :back="`${batch.id}/submit`" @account="$emit('account', $event)" />

        <section class="rounded-lg border border-gray-200 bg-white p-3 text-sm" data-tour="samples">
            <h3 class="mb-1 font-bold">{{ count(samples.length, 'sample') }}</h3>
            <ul class="divide-y divide-gray-100">
                <li v-for="sample in samples" :key="sample.id" class="flex flex-wrap items-center gap-x-3 py-1.5">
                    <span class="min-w-0 flex-1 basis-48 font-semibold [overflow-wrap:anywhere]">{{ sample.name }}</span>
                    <span class="text-xs text-gray-600">{{ formatFormula(sample.structure.formula) }}, {{ count(sample.experiments.length, 'experiment') }}</span>
                    <Verdict :verdict="sample.verdict" />
                    <span v-if="asksForPeaks(sample)" class="w-full text-xs text-sky-800">No peaks assigned yet. <button type="button" class="font-semibold underline" @click="$emit('open', sample.id)">Assign peaks</button></span>
                    <span v-else-if="assignedOf(sample)" class="w-full text-xs text-gray-600">{{ assignedOf(sample) }}</span>
                    <span v-if="sample.in_dataset.some((k) => k.same)" class="w-full text-xs text-amber-800">This measurement is in the dataset already</span>
                </li>
            </ul>
            <p class="mt-2 text-xs text-gray-600">All original files of the experiments are published, with the names of files and folders in them.</p>
            <label v-if="extras.length" class="mt-2 flex items-start gap-2">
                <input v-model="form.extras" type="checkbox" class="mt-0.5 h-4 w-4 shrink-0 accent-teal-600" />
                <span class="[overflow-wrap:anywhere]">Publish the other files of these samples too: {{ extras.slice(0, 8).join(', ') }}<template v-if="extras.length > 8"> and {{ extras.length - 8 }} more</template></span>
            </label>
        </section>

        <fieldset v-if="limits.can.publications" class="rounded-lg border border-gray-200 bg-white p-3 text-sm" data-tour="mode">
            <legend class="float-left mb-2 w-full font-bold">How to publish</legend>
            <div class="clear-both grid gap-2 sm:grid-cols-2">
                <label v-for="[key, name, text] in MODES" :key="key" class="flex cursor-pointer items-start gap-2 rounded-md border p-2.5" :class="form.publish_as === key ? 'border-teal-600 bg-teal-50 ring-1 ring-teal-600' : 'border-gray-300 hover:border-teal-600'">
                    <input v-model="form.publish_as" type="radio" name="mode" :value="key" class="mt-0.5 h-4 w-4 shrink-0 accent-teal-600" />
                    <span><b>{{ name }}</b><span class="block text-gray-600">{{ text }}</span></span>
                </label>
            </div>
        </fieldset>

        <section class="space-y-2 rounded-lg border border-gray-200 bg-white p-3 text-sm" data-tour="about">
            <h3 class="font-bold">About the data <span v-if="!together" class="font-normal text-gray-600">optional</span></h3>
            <label v-if="together" class="label">Title * <input v-model="form.name" class="field" maxlength="250" /></label>
            <label class="label">Description<template v-if="together"> *</template> <textarea v-model="form.description" class="field" rows="3" maxlength="5000" :placeholder="together ? 'At least 20 letters' : 'For all samples'"></textarea></label>
            <label class="label">Keywords<template v-if="together"> *</template> <input v-model="form.keywords" class="field" maxlength="1000" placeholder="Separated by commas" /></label>
            <p v-if="wordsOf(form.keywords).length" class="flex flex-wrap gap-1"><span v-for="word in wordsOf(form.keywords)" :key="word" class="rounded-full bg-gray-100 px-2 py-0.5 text-xs">{{ word }}</span></p>
        </section>

        <UploadCitations v-model="form.citations" :needed="together" :known="batch.doi" @authors="useAuthors" />
        <UploadAuthors ref="authorList" v-model="form.authors" :roles="limits.roles" />

        <section class="rounded-lg border border-gray-200 bg-white p-3 text-sm" data-tour="licence">
            <div class="mb-2 flex flex-wrap items-baseline gap-x-3">
                <h3 class="font-bold">Licence</h3>
                <a :href="`${GUIDES}licenses`" target="_blank" rel="noopener noreferrer" class="text-xs text-teal-700 hover:underline">How to choose the right licence ↗</a>
            </div>
            <div class="grid gap-2 sm:grid-cols-2 lg:grid-cols-3" role="radiogroup" aria-label="Licence">
                <label v-for="licence in limits.licences" :key="licence.id" class="flex cursor-pointer items-start gap-2 rounded-md border p-2.5" :class="form.licence === licence.id ? 'border-teal-600 bg-teal-50 ring-1 ring-teal-600' : 'border-gray-300 hover:border-teal-600'" :title="licence.name">
                    <input v-model="form.licence" type="radio" name="licence" :value="licence.id" class="mt-0.5 h-4 w-4 shrink-0 accent-teal-600" />
                    <span><b>{{ shortLicence(licence) }}</b><span class="block text-xs text-gray-600">{{ licence.about }}</span></span>
                </label>
            </div>
        </section>

        <fieldset v-if="limits.can.publications" class="rounded-lg border border-gray-200 bg-white p-3 text-sm" data-tour="release">
            <legend class="float-left mb-1 w-full font-bold">Release</legend>
            <p v-if="!together" class="clear-both text-gray-600">Single samples are released at once. For an embargo, publish them as one publication.</p>
            <div v-else class="clear-both space-y-2">
                <label class="flex items-center gap-2"><input v-model="form.embargo" type="radio" name="release" :value="false" class="h-4 w-4 accent-teal-600" /> Now, with DOIs</label>
                <label class="flex items-center gap-2"><input v-model="form.embargo" type="radio" name="release" :value="true" class="h-4 w-4 accent-teal-600" /> Later, with an embargo</label>
                <div v-if="form.embargo" class="space-y-1 pl-6">
                    <label class="label w-48">Release date * <input v-model="form.release_date" type="date" class="field" :min="tomorrow()" /></label>
                    <p class="text-xs text-gray-600">You get the DOIs now. Until this day only you can see the data. In nmrXiv you can release them earlier or change the day. <a :href="`${GUIDES}embargo`" target="_blank" rel="noopener noreferrer" class="text-teal-700 hover:underline">About embargoes ↗</a></p>
                </div>
            </div>
        </fieldset>

        <section class="space-y-2 rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-950" data-tour="terms" aria-label="Terms">
            <label class="flex items-start gap-2">
                <input v-model="confirmed" type="checkbox" class="mt-0.5 h-4 w-4 shrink-0 accent-teal-600" />
                <span>I understand that publishing makes all underlying data publicly available on the nmrXiv platform {{ later ? 'after the set release date' : 'at once' }}.</span>
            </label>
            <label class="flex items-start gap-2">
                <input v-model="terms" type="checkbox" class="mt-0.5 h-4 w-4 shrink-0 accent-teal-600" />
                <span>I agree to the <a :href="`${limits.nmrxiv}/terms-of-service`" target="_blank" rel="noopener noreferrer" class="underline">Terms of Service</a> and <a :href="`${limits.nmrxiv}/privacy-policy`" target="_blank" rel="noopener noreferrer" class="underline">Privacy Policy</a> and hereby also grant nmrXiv permission to distribute the datasets and their metadata under the specified licence.</span>
            </label>
        </section>
        <p v-if="error" role="alert" class="text-sm text-red-700">{{ error }}</p>
        <p v-if="lacking.length" class="text-sm text-gray-600">Still needed: {{ lacking.join(', ') }}</p>
        <button type="submit" class="w-full rounded-md bg-teal-700 px-4 py-2.5 font-semibold text-white disabled:opacity-50 sm:w-auto" :disabled="lacking.length > 0 || saving">{{ later ? 'Publish with embargo…' : 'Publish now…' }}</button>

        <dialog ref="dialog" class="m-auto w-[32rem] max-w-[calc(100vw-2rem)] rounded-lg p-0 text-sm shadow-xl backdrop:bg-gray-900/40" aria-labelledby="sure">
            <div class="space-y-3 p-4">
                <h3 id="sure" class="text-lg font-bold">{{ later ? `Publish with an embargo until ${form.release_date}?` : `Publish ${count(samples.length, 'sample')} now?` }}</h3>
                <p>{{ later ? 'The publication gets a DOI, but stays private until the release date. You can change the date or release it earlier in nmrXiv.' : 'The data become public with a DOI. This cannot be undone.' }}</p>
                <p><b>Once published, the uploaded data can no longer be changed.</b></p>
                <div class="flex flex-wrap justify-end gap-2">
                    <button type="button" class="chip !px-3 !py-2" @click="dialog.close()">Cancel</button>
                    <button type="button" class="rounded-md bg-teal-700 px-4 py-2 font-semibold text-white disabled:opacity-50" :disabled="saving" @click="submit">{{ later ? 'Publish with embargo' : 'Publish now' }}</button>
                </div>
            </div>
        </dialog>
    </form>
</template>

<script>
const drafts = new Map(); // what was entered for each upload, while the page is open
</script>

<script setup>
/** The last step before samples become public, with the questions and the wording of nmrXiv. Nothing is chosen in advance that a person has to decide. */
import { computed, inject, onMounted, reactive, ref, watch } from 'vue';
import { formatFormula } from '@viewer/bag/chem.js';
import UploadAccount from './UploadAccount.vue';
import UploadAuthors from './UploadAuthors.vue';
import UploadCitations from './UploadCitations.vue';
import Verdict from './Verdict.vue';
import { submitUploaded } from './api.js';
import { GUIDES, asksForPeaks, assignedOf, blankAuthor, count, lackingOf, nameParts, shortLicence, siteName, submissionOf, tomorrow, wordsOf } from './uploads.js';

const props = defineProps({
    batch: { type: Object, required: true },
    limits: { type: Object, required: true },
});
const emit = defineEmits(['changed', 'account', 'back', 'open']);

const MODES = [
    ['samples', 'Each sample on its own', 'Every sample gets its own DOI and is public at once.'],
    ['project', 'As one publication', 'The samples belong together, for example to an article. The publication gets a DOI too, and can have an embargo.'],
];

function begun() {
    const before = props.batch.details; // of an earlier submission of this upload

    return reactive({
        publish_as: before.publish_as ?? 'samples',
        name: before.name ?? '',
        description: before.description ?? '',
        keywords: (before.keywords ?? []).join(', '),
        authors: before.authors?.map((author) => ({ ...blankAuthor(), ...author })) ?? [{ ...blankAuthor(), orcid: props.limits.orcid }],
        citations: before.citations ?? [],
        licence: before.licence ?? '',
        embargo: Boolean(before.release_date),
        release_date: before.release_date ?? '',
        extras: false,
    });
}
const form = drafts.get(props.batch.id) ?? begun();
drafts.set(props.batch.id, form);
if (!props.limits.can.publications) {
    form.publish_as = 'samples';
}

const confirmed = ref(false);
const terms = ref(false);
const saving = ref(false);
const error = ref(null);
const dialog = ref(null);
const authorList = ref(null);
const samples = inject('chosen');
const together = computed(() => form.publish_as === 'project');
const later = computed(() => together.value && form.embargo);
/** What came with the spectra. Structure files are not sent: nmrXiv gets the structure from the browser. */
const extras = computed(() => samples.value.flatMap((s) => s.extras.map(({ name }) => name)).filter((name) => !/\.(mol|sdf?)$/i.test(name)));
const lacking = computed(() => lackingOf(form, { account: props.batch.account, terms: confirmed.value && terms.value }));

// The agreement was given for other samples, or for another way.
watch([() => samples.value.map((s) => s.id).join(), () => form.extras, later, () => form.licence], () => (confirmed.value = terms.value = false));
watch(
    () => props.batch.account,
    (account) => {
        const [first] = form.authors;
        if (account && form.authors.length === 1 && !first.given && !first.family) {
            Object.assign(first, nameParts(account));
        }
    },
    { immediate: !props.limits.orcid },
);
onMounted(() => form.authors[0].orcid && authorList.value?.fill(form.authors[0]));

/** Those of an article, with what was entered about the same people before. */
function useAuthors(found) {
    const same = (a, b) => (a.orcid && a.orcid === b.orcid) || (a.family.toLowerCase() === b.family.toLowerCase() && a.given[0]?.toLowerCase() === b.given[0]?.toLowerCase());
    form.authors = found.map((author) => {
        const old = form.authors.find((a) => same(a, author));

        return { ...blankAuthor(), ...author, ...Object.fromEntries(Object.entries(old ?? {}).filter(([, value]) => value)) };
    });
}

function ask() {
    if (!lacking.value.length && !saving.value) {
        error.value = null;
        dialog.value.showModal();
    }
}
async function submit() {
    saving.value = true;
    try {
        const news = await submitUploaded(props.batch.id, submissionOf(form, samples.value.map((s) => s.id)));
        drafts.delete(props.batch.id);
        emit('changed', news);
        emit('back');
    } catch (e) {
        error.value = e.message;
        dialog.value?.close();
    } finally {
        saving.value = false;
    }
}
</script>
