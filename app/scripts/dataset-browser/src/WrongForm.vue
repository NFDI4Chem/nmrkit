<template>
    <form class="space-y-3 text-sm" aria-label="What is wrong" @submit.prevent="$emit('save', given())">
        <div class="flex items-center justify-between">
            <h3 class="font-bold">What is wrong?</h3>
            <button type="button" class="fold" aria-label="Close" @click="$emit('close')">✕</button>
        </div>
        <div role="group" aria-label="What is wrong" class="flex flex-wrap gap-1.5">
            <button v-for="(name, key) in KINDS" :key="key" type="button" class="chip" :class="{ 'chip-on': wrong === key }" :aria-pressed="wrong === key" @click="wrong = wrong === key ? '' : key">{{ name }}</button>
        </div>
        <fieldset v-if="samples.length > 1" class="space-y-1">
            <legend class="label">Only these samples, if not all</legend>
            <label v-for="id in samples" :key="id" class="mr-3 inline-flex items-center gap-1.5 font-mono text-xs"><input v-model="chosen" type="checkbox" :value="id" class="h-4 w-4 accent-teal-600" /> {{ id }}</label>
        </fieldset>
        <template v-if="wrong === 'structure'">
            <StructureInput v-model="structure" label="Right structure, if you know it" />
            <p class="text-xs text-gray-600">It is saved as a proposal. The compound itself stays as it is.</p>
        </template>
        <label class="label">Note <textarea v-model="note" class="field" rows="2" maxlength="2000"></textarea></label>
        <p v-if="error" role="alert" class="text-red-700">{{ error }}</p>
        <button type="submit" class="w-full rounded-md bg-red-700 px-3 py-2 font-semibold text-white disabled:opacity-50" :disabled="saving">Save as wrong</button>
    </form>
</template>

<script setup>
/** Why a compound and its spectra do not belong together, and the right structure. */
import { ref } from 'vue';
import StructureInput from './StructureInput.vue';

const props = defineProps({
    /** The structure of the compound, to start drawing from. */
    smiles: { type: String, default: '' },
    /** The ids of its samples. */
    samples: { type: Array, required: true },
    /** What the person saved before, if anything. */
    before: { type: Object, default: null },
    saving: { type: Boolean, default: false },
    error: { type: String, default: null },
});
defineEmits(['save', 'close']);

const KINDS = { structure: 'Structure', spectra: 'Spectra', other: 'Something else' };
const wrong = ref(props.before?.wrong ?? '');
const chosen = ref([...(props.before?.samples ?? [])]);
const start = props.before?.structure?.smiles ?? props.smiles;
const structure = ref(start);
const note = ref(props.before?.note ?? '');

/** The structure counts only if the person changed it. */
function given() {
    const drawn = structure.value.trim();
    const changed = wrong.value === 'structure' && drawn && drawn !== props.smiles;

    return { verdict: 'wrong', wrong: wrong.value, samples: chosen.value, note: note.value, structure: changed ? drawn : '' };
}
</script>
