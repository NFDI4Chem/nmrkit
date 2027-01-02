<template>
    <section class="rounded-lg border border-gray-200 bg-white p-3 text-sm" aria-label="Your review">
        <div class="flex flex-wrap items-center gap-x-3 gap-y-2">
            <div class="flex items-center gap-1">
                <h3 class="text-base font-bold">Is the proposed structure correct?</h3>
                <InfoTip about="the review">
                    <slot name="about">
                        <p>The compound of this sample is not known. AILSA proposed the structure from the spectra and the molecular formula.</p>
                        <p>Compare it with the spectra, the assignments and the other candidates below. Your verdict is saved under your name.</p>
                    </slot>
                    <p>A structure is confirmed when {{ NEEDED }} spectroscopists known to the maintainers find it correct and nobody finds it incorrect. If they disagree, it is disputed. The maintainers can then add a confirmed structure to the dataset, marked as a proposal, with the names of those who confirmed it.</p>
                    <p>You see the names and notes of others after you have given your own verdict.</p>
                </InfoTip>
            </div>
            <div role="group" aria-label="Your verdict" class="flex gap-1.5">
                <button v-for="(name, key) in VERDICTS" :key="key" type="button" class="chip" :class="{ 'chip-on': verdict === key }" :aria-pressed="verdict === key" :disabled="saving" @click="choose(key)">{{ name }}</button>
            </div>
            <p v-if="saved" role="status" class="font-semibold text-green-700">Saved</p>
            <p class="ml-auto text-xs text-gray-600">{{ summary }}</p>
        </div>
        <p v-if="account.newcomer" class="mt-1 text-xs text-gray-600">Your verdict is kept as a suggestion and is not counted.</p>

        <form v-if="editing" class="mt-3 max-w-3xl space-y-3" @submit.prevent="save(verdict)">
            <template v-if="verdict !== 'correct'">
                <button v-if="!drawing" type="button" class="font-semibold text-teal-700 underline" @click="drawing = true">Propose another structure</button>
                <StructureInput v-else v-model="structure" label="Your structure (SMILES)" />
            </template>
            <label class="label">Note <textarea v-model="note" class="field" rows="2" maxlength="2000"></textarea></label>
            <div class="flex items-center gap-3">
                <button type="submit" class="rounded-md bg-teal-700 px-4 py-2 font-semibold text-white disabled:opacity-50" :disabled="saving">Save as {{ VERDICTS[verdict].toLowerCase() }}</button>
                <button type="button" class="font-semibold text-gray-600 underline" :disabled="saving" @click="reset">Cancel</button>
                <button v-if="mine" type="button" class="font-semibold text-gray-600 underline" :disabled="saving" @click="save('')">Withdraw</button>
            </div>
        </form>
        <p v-if="error" role="alert" class="mt-2 text-red-700">{{ error }}</p>

        <ul v-if="mine && !editing" class="mt-3 space-y-2 border-t border-gray-100 pt-2" aria-label="Verdicts">
            <li v-for="{ person, check } in given" :key="person" class="flex items-start gap-2">
                <span v-if="check.structure" class="flex h-16 w-24 shrink-0 items-center justify-center rounded border border-gray-200 [&>svg]:h-full [&>svg]:w-full" v-html="thumbnail(check.structure.smiles)"></span>
                <p class="min-w-0 [overflow-wrap:anywhere]"><b>{{ person }}</b> {{ VERDICTS[check.verdict] }}<span v-if="check.note" class="block text-gray-600">{{ check.note }}</span></p>
            </li>
        </ul>
    </section>
</template>

<script setup>
/** Confirm or reject a structure that was proposed for a sample without a known compound, by AILSA unless `send` says otherwise. */
import { computed, ref } from 'vue';
import InfoTip from './InfoTip.vue';
import StructureInput from './StructureInput.vue';
import { account } from './account.js';
import { saveReview } from './api.js';
import { VERDICTS } from './checking.js';
import { NEEDED } from './reviewing.js';
import { thumbnail } from './structure.js';

const props = defineProps({
    run: { type: Object, required: true },
    /** What the server tells of its reviews: { mine, counts, theirs }; undefined if there are none. */
    review: { type: Object, default: undefined },
    /** Saves the review under the id of the run. */
    send: { type: Function, default: saveReview },
});
const emit = defineEmits(['reviewed']);

const mine = computed(() => props.review?.mine ?? null);
const verdict = ref('');
const note = ref('');
const structure = ref('');
const drawing = ref(false);
const editing = ref(false);
const saving = ref(false);
const saved = ref(false);
const error = ref(null);

function reset() {
    verdict.value = mine.value?.verdict ?? '';
    note.value = mine.value?.note ?? '';
    structure.value = mine.value?.structure?.smiles ?? props.run.proposed;
    drawing.value = Boolean(mine.value?.structure);
    editing.value = false;
    error.value = null;
}
reset();

const given = computed(() => [{ person: 'You', check: mine.value }, ...Object.entries(props.review?.theirs ?? {}).map(([person, check]) => ({ person, check }))]);
const summary = computed(() => {
    const counts = Object.entries(VERDICTS).flatMap(([key, name]) => (props.review?.counts[key] ? `${name} ${props.review.counts[key]}` : []));

    return counts.length ? `Verdicts so far: ${counts.join(', ')}` : 'No verdicts yet';
});

function choose(key) {
    verdict.value = key;
    editing.value = true;
    saved.value = false;
}

async function save(choice) {
    if (saving.value) {
        return;
    }
    saving.value = true;
    error.value = null;
    const drawn = structure.value.trim();
    // The structure counts only if the person changed it.
    const own = choice !== 'correct' && drawing.value && drawn !== props.run.proposed ? drawn : '';
    try {
        const answer = await props.send(props.run.case, choice ? { verdict: choice, proposed: props.run.proposed, note: note.value, structure: own } : { verdict: '' });
        emit('reviewed', answer.review ?? undefined);
        saved.value = Boolean(choice);
        await Promise.resolve();
        reset();
    } catch (e) {
        error.value = `Not saved. ${e.message}`;
    } finally {
        saving.value = false;
    }
}
</script>
