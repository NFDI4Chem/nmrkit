<template>
    <div class="flex items-center gap-2">
        <button type="button" class="chip" @click="$emit('back')">‹ All samples</button>
        <h2 class="text-xl font-bold">Submit to nmrXiv</h2>
    </div>
    <p v-if="limits.nmrxiv && siteName(limits.nmrxiv) !== 'nmrXiv'" class="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-950">Trial: samples go to {{ siteName(limits.nmrxiv) }}, not to nmrxiv.org. You need an account and a token there.</p>
    <p v-if="!limits.nmrxiv" class="text-sm text-gray-600">Publishing in nmrXiv is not switched on yet.</p>
    <p v-else-if="!samples.length" class="text-sm text-gray-600">No sample is selected.</p>
    <form v-else class="space-y-3" @submit.prevent="submit">
        <section class="rounded-lg border border-gray-200 bg-white p-3 text-sm">
            <h3 class="mb-2 font-bold">nmrXiv account</h3>
            <div v-if="account" class="flex items-center gap-3">
                <span class="flex-1">Connected as <b>{{ account }}</b></span>
                <button type="button" class="font-semibold text-gray-600 underline" @click="disconnect">Disconnect</button>
            </div>
            <div v-else class="flex flex-wrap items-end gap-2">
                <label class="label min-w-0 flex-1 basis-60">
                    API token
                    <input v-model="token" type="password" autocomplete="off" class="field" spellcheck="false" @keydown.enter.prevent="connect" />
                </label>
                <button type="button" class="chip !py-1.5 font-semibold" :disabled="connecting || !token.trim()" @click="connect">Connect</button>
                <InfoTip about="the token" class="mb-1.5">
                    <p>Create one in nmrXiv under <a :href="`${limits.nmrxiv}/user/api-tokens`" target="_blank" rel="noopener noreferrer" class="text-teal-700 underline">API tokens</a>. The samples are published under this account.</p>
                    <p>The server keeps the token in memory only, until it restarts or you disconnect.</p>
                </InfoTip>
            </div>
        </section>

        <section class="space-y-2 rounded-lg border border-gray-200 bg-white p-3 text-sm">
            <h3 class="font-bold">Authors</h3>
            <div v-for="(author, index) in authors" :key="index" class="grid grid-cols-2 items-end gap-2 sm:grid-cols-[1fr_1fr_12rem_1.5fr_auto]">
                <label class="label">Given name <input v-model="author.given" class="field" maxlength="100" required /></label>
                <label class="label">Family name <input v-model="author.family" class="field" maxlength="100" required /></label>
                <label class="label">ORCID iD <input v-model="author.orcid" class="field" :class="{ '!border-red-500': orcidOf(author.orcid) === null }" placeholder="Optional" :aria-invalid="orcidOf(author.orcid) === null" /></label>
                <label class="label">Affiliation <input v-model="author.affiliation" class="field" maxlength="300" placeholder="Optional" /></label>
                <button type="button" class="act mb-1.5" :disabled="authors.length === 1" :class="{ invisible: authors.length === 1 }" :aria-label="`Remove author ${index + 1}`" title="Remove" @click="authors.splice(index, 1)"><AppIcon name="close" /></button>
            </div>
            <button type="button" class="chip" :disabled="authors.length >= 50" @click="authors.push(blank())">Add author</button>
        </section>

        <section class="space-y-3 rounded-lg border border-gray-200 bg-white p-3 text-sm">
            <h3 class="font-bold">About the data</h3>
            <label class="label">
                Licence
                <select v-model="licence" class="field sm:!w-72" required>
                    <option value="" disabled>Choose…</option>
                    <option v-for="(title, key) in limits.licences" :key="key" :value="key">{{ title }}</option>
                </select>
            </label>
            <label class="label">Description <textarea v-model="description" class="field" rows="2" maxlength="5000" placeholder="Optional, for all samples"></textarea></label>
            <label class="label sm:w-72">DOI of the article <input v-model="doi" class="field" :class="{ '!border-red-500': doiOf(doi) === null }" placeholder="Optional" :aria-invalid="doiOf(doi) === null" /></label>
        </section>

        <section class="rounded-lg border border-gray-200 bg-white p-3 text-sm">
            <h3 class="mb-1 font-bold">These become public</h3>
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
                <input v-model="withExtras" type="checkbox" class="mt-0.5 h-4 w-4 shrink-0 accent-teal-600" />
                <span class="[overflow-wrap:anywhere]">Publish the other files of these samples too: {{ extras.slice(0, 8).join(', ') }}<template v-if="extras.length > 8"> and {{ extras.length - 8 }} more</template></span>
            </label>
        </section>

        <label class="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-950">
            <input v-model="confirmed" type="checkbox" class="mt-0.5 h-4 w-4 shrink-0 accent-teal-600" />
            <span>I may publish these data. I know that nmrXiv publishes them right away with DOIs, and that this <b>cannot be undone</b>.</span>
        </label>
        <p v-if="error" role="alert" class="text-sm text-red-700">{{ error }}</p>
        <button type="submit" class="w-full rounded-md bg-teal-700 px-4 py-2.5 font-semibold text-white disabled:opacity-50 sm:w-auto" :disabled="!complete || saving">Publish {{ count(samples.length, 'sample') }} in nmrXiv</button>
        <p v-if="lacking" class="text-xs text-gray-600">Still needed: {{ lacking }}</p>
    </form>
</template>

<script setup>
/** The last step before samples become public. Nothing is chosen in advance that a person has to decide. */
import { computed, inject, ref, watch } from 'vue';
import { formatFormula } from '@viewer/bag/chem.js';
import AppIcon from './AppIcon.vue';
import InfoTip from './InfoTip.vue';
import Verdict from './Verdict.vue';
import { connectNmrXiv, disconnectNmrXiv, submitUploaded } from './api.js';
import { asksForPeaks, assignedOf, count, doiOf, nameParts, orcidOf, siteName } from './uploads.js';

const props = defineProps({
    batch: { type: Object, required: true },
    limits: { type: Object, required: true },
});
const emit = defineEmits(['changed', 'account', 'back', 'open']);

const blank = () => ({ given: '', family: '', orcid: '', affiliation: '' });
const before = props.batch.details; // of an earlier submission of this upload
const account = ref(props.batch.account);
const token = ref('');
const authors = ref(before.authors?.map((author) => ({ ...blank(), ...author })) ?? [{ ...blank(), ...nameParts(account.value) }]);
const licence = ref(before.licence ?? '');
const description = ref(before.description ?? '');
const doi = ref(before.doi || props.batch.doi);
const confirmed = ref(false);
const connecting = ref(false);
const saving = ref(false);
const error = ref(null);
const samples = inject('chosen');
/** What came with the spectra. Structure files are not sent: nmrXiv gets the structure from the browser. */
const extras = computed(() => samples.value.flatMap((s) => s.extras.map(({ name }) => name)).filter((name) => !/\.(mol|sdf?)$/i.test(name)));
const withExtras = ref(false);
watch(withExtras, () => (confirmed.value = false));
watch(() => props.batch.account, (now) => (account.value = now)); // the server forgets it when it restarts
watch(() => samples.value.map((s) => s.id).join(), () => (confirmed.value = false)); // it was given for other samples

const lacking = computed(() =>
    [
        !account.value && 'account',
        !authors.value.every((a) => a.given.trim() && a.family.trim()) && 'names of the authors',
        authors.value.some((a) => orcidOf(a.orcid) === null) && 'a valid ORCID iD',
        !licence.value && 'licence',
        doiOf(doi.value) === null && 'a valid DOI',
        !confirmed.value && 'your confirmation',
    ].filter(Boolean).join(', '),
);
const complete = computed(() => !lacking.value);

async function connect() {
    connecting.value = true;
    error.value = null;
    try {
        account.value = (await connectNmrXiv(token.value.trim())).account;
        token.value = '';
        emit('account', account.value);
        const [first] = authors.value;
        if (authors.value.length === 1 && !first.given && !first.family) {
            Object.assign(first, nameParts(account.value));
        }
    } catch (e) {
        error.value = e.message;
    } finally {
        connecting.value = false;
    }
}
async function disconnect() {
    error.value = null;
    try {
        await disconnectNmrXiv();
        account.value = '';
        emit('account', '');
    } catch (e) {
        error.value = e.message;
    }
}

async function submit() {
    if (!complete.value || saving.value) {
        return;
    }
    saving.value = true;
    error.value = null;
    try {
        const news = await submitUploaded(props.batch.id, {
            samples: samples.value.map((s) => s.id),
            licence: licence.value,
            authors: authors.value.map((a) => ({ ...a, orcid: orcidOf(a.orcid) })),
            description: description.value,
            doi: doiOf(doi.value),
            extras: withExtras.value,
            confirmed: true,
        });
        emit('changed', news);
        emit('back');
    } catch (e) {
        error.value = e.message;
    } finally {
        saving.value = false;
    }
}
</script>
