<template>
    <dialog ref="dialog" class="w-[min(46rem,95vw)] rounded-lg p-5 backdrop:bg-gray-900/40" aria-labelledby="structure-search" @close="$emit('close')">
        <form class="space-y-3" @submit.prevent="search">
            <h2 id="structure-search" class="text-lg font-bold">Search by structure</h2>
            <StructureInput v-model="text" label="Structure as SMILES, or SMARTS for a substructure" @update:model-value="error = null" />
            <fieldset class="grid gap-x-4 gap-y-1 text-sm sm:grid-cols-2">
                <legend class="label mb-1">Find compounds that</legend>
                <label v-for="(label, value) in MODES" :key="value" class="flex items-center gap-2">
                    <input v-model="mode" type="radio" name="mode" :value="value" class="accent-teal-600" />
                    {{ label }}
                </label>
            </fieldset>
            <p v-if="error" role="alert" class="text-sm text-red-700">{{ error }}</p>
            <div class="flex items-center justify-end gap-2">
                <p v-if="busy" class="mr-auto text-sm text-gray-500">Searching. The first search takes a few seconds longer.</p>
                <button type="button" class="rounded-md border border-gray-300 px-3 py-1.5 text-sm hover:border-teal-600" @click="dialog.close()">Cancel</button>
                <button type="submit" class="rounded-md bg-teal-600 px-3 py-1.5 text-sm font-semibold text-white disabled:opacity-50" :disabled="busy || !text.trim()">
                    Search
                </button>
            </div>
        </form>
    </dialog>
</template>

<script setup>
import { onMounted, ref } from 'vue';
import StructureInput from './StructureInput.vue';
import { searchStructure } from './api.js';
import { MODES } from './filters.js';

const props = defineProps({ last: { type: Object, default: null } });
const emit = defineEmits(['close', 'found']);

const dialog = ref(null);
const text = ref(props.last?.structure ?? '');
const mode = ref(props.last?.mode ?? 'substructure');
const busy = ref(false);
const error = ref(null);

async function search() {
    const structure = text.value.trim();
    busy.value = true;
    error.value = null;
    try {
        emit('found', { structure, mode: mode.value, found: await searchStructure(structure, mode.value) });
        dialog.value?.close();
    } catch (e) {
        error.value = e.message;
    } finally {
        busy.value = false;
    }
}

onMounted(() => dialog.value.showModal());
</script>
