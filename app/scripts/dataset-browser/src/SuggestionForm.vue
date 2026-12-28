<template>
    <form class="space-y-3 rounded-lg border border-gray-200 bg-white p-3 text-sm" aria-label="Your suggestion" @submit.prevent="submit">
        <StructureInput v-model="structure" label="SMILES" />
        <p class="min-h-[1.25rem]" role="status">
            <template v-if="drawn">
                <b class="tabular-nums">{{ formatFormula(drawn) }}</b>
                <template v-if="formula">
                    <span v-if="!off.length" class="ml-1.5 font-semibold text-green-700">✓ fits the formula</span>
                    <span v-else class="ml-1.5 text-amber-800">{{ offText }}</span>
                </template>
            </template>
            <span v-else-if="structure.trim()" class="text-amber-800">This structure cannot be read yet.</span>
        </p>
        <div role="group" aria-label="How sure are you" class="flex flex-wrap items-center gap-1.5">
            <button v-for="(name, key) in SURE" :key="key" type="button" class="chip" :class="{ 'chip-on': sure === key }" :aria-pressed="sure === key" @click="sure = sure === key ? '' : key">{{ name }}</button>
        </div>
        <label class="label">Note <textarea v-model="note" class="field" rows="2" maxlength="2000"></textarea></label>
        <p v-if="error" role="alert" class="text-red-700">{{ error }}</p>
        <div class="flex items-center gap-3">
            <button type="submit" class="flex-1 rounded-md bg-teal-700 px-3 py-2 font-semibold text-white disabled:opacity-50" :disabled="saving || !drawn">{{ before ? 'Save changes' : 'Suggest this molecule' }}</button>
            <button v-if="before" type="button" class="font-semibold text-gray-600 underline" :disabled="saving" @click="$emit('save', { structure: '' })">Take it back</button>
        </div>
    </form>
</template>

<script setup>
/** Draw the molecule that explains the spectra. A formula that does not fit is told, but does not stop anyone: it can be wrong itself. */
import { computed, ref } from 'vue';
import { formatFormula } from '@viewer/bag/chem.js';
import StructureInput from './StructureInput.vue';
import { SURE, difference, formulaOf } from './challenge.js';

const props = defineProps({
    /** The formula that the paper prints; empty if there is none. */
    formula: { type: String, default: '' },
    /** What the person saved before, if anything. */
    before: { type: Object, default: null },
    saving: { type: Boolean, default: false },
    error: { type: String, default: null },
});
const emit = defineEmits(['save']);

const structure = ref(props.before?.smiles ?? '');
const sure = ref(props.before?.sure ?? '');
const note = ref(props.before?.note ?? '');
const drawn = computed(() => formulaOf(structure.value));
const off = computed(() => (drawn.value && props.formula ? difference(drawn.value, props.formula) : []));
const offText = computed(() => {
    const list = (sign) => off.value.filter(([, n]) => Math.sign(n) === sign).map(([element, n]) => `${Math.abs(n)} ${element}`).join(', ');

    return [list(1) && `${list(1)} too many`, list(-1) && `${list(-1)} missing`].filter(Boolean).join('; ');
});

function submit() {
    emit('save', { structure: structure.value.trim(), sure: sure.value, note: note.value });
}
</script>
