<template>
    <form class="space-y-3" @submit.prevent="save">
        <p v-if="!fields && !error" class="text-sm text-gray-500">Loading…</p>
        <p v-if="fields && account.newcomer" class="text-sm text-gray-600">Only people known to the maintainers can change these fields.</p>
        <fieldset v-if="fields" :disabled="account.newcomer" class="min-w-0 space-y-3">
            <div class="grid gap-3 sm:grid-cols-2">
                <label class="label">
                    Compound name
                    <input v-model="fields.compound_name" class="field" :placeholder="compound?.compound_name" maxlength="500" />
                </label>
                <label class="label">
                    CAS number
                    <input v-model="fields.cas" class="field" :placeholder="compound?.cas" maxlength="12" />
                </label>
            </div>
            <label class="label">
                Structure (SMILES)
                <input v-model="fields.smiles" class="field font-mono" :placeholder="compound?.smiles" spellcheck="false" />
            </label>
            <div v-if="structure" class="flex justify-center rounded-md border border-gray-100" v-html="structure"></div>
            <p v-else-if="fields.smiles.trim()" class="!mt-1 text-xs text-amber-700">This SMILES cannot be drawn.</p>

            <div class="grid gap-3 sm:grid-cols-3">
                <label class="label">
                    Sample
                    <select v-model="fields.sample_type" class="field">
                        <option value="">Not given</option>
                        <option value="pure">Pure</option>
                        <option value="mixture">Mixture</option>
                    </select>
                </label>
                <label class="label">
                    Quality
                    <select v-model="fields.quality" class="field">
                        <option value="">Not given</option>
                        <option value="good">Good</option>
                        <option value="usable">Usable</option>
                        <option value="poor">Poor</option>
                    </select>
                </label>
                <label class="label">
                    Concentration
                    <input v-model="fields.concentration" class="field" placeholder="20 mg/mL" maxlength="500" />
                </label>
            </div>
            <label class="label">
                Tags
                <input v-model="tags" class="field" placeholder="separated by commas" />
            </label>
            <label class="label">
                Notes
                <textarea v-model="fields.notes" class="field" rows="3" maxlength="20000"></textarea>
            </label>

            <fieldset>
                <legend class="sr-only">More fields</legend>
                <div v-for="(row, index) in custom" :key="index" class="mt-1 flex items-center gap-1.5">
                    <input v-model="row.name" class="field !mt-0" placeholder="Name" :aria-label="`Name of field ${index + 1}`" maxlength="500" />
                    <input v-model="row.value" class="field !mt-0" placeholder="Value" :aria-label="`Value of field ${index + 1}`" maxlength="5000" />
                    <button type="button" class="px-1 text-lg leading-none text-gray-500 hover:text-red-700" :aria-label="`Remove field ${index + 1}`" @click="custom.splice(index, 1)">
                        &times;
                    </button>
                </div>
                <button type="button" class="mt-2 text-sm font-medium text-teal-600 hover:underline" @click="custom.push({ name: '', value: '' })">
                    Add a field
                </button>
            </fieldset>

            <button
                type="submit"
                class="rounded-md bg-teal-600 px-4 py-2 text-sm font-semibold text-white hover:bg-teal-500 disabled:bg-gray-200 disabled:text-gray-500"
                :disabled="!dirty || saving"
            >
                {{ saving ? 'Saving…' : 'Save' }}
            </button>
        </fieldset>

        <p v-if="error" role="alert" class="text-sm text-red-700">
            {{ error }}
            <button v-if="reloadable" type="button" class="font-semibold underline" @click="load">Reload</button>
        </p>
        <p v-else-if="revision && !dirty" role="status" class="text-xs text-gray-500">Saved {{ savedText }}</p>
    </form>
</template>

<script setup>
import { computed, onMounted, ref, watch } from 'vue';
import { account } from './account.js';
import { structureSvg } from './structure.js';
import { loadMetadata, saveMetadata } from './api.js';

const props = defineProps({
    id: { type: String, required: true },
    compound: { type: Object, default: null },
});
const emit = defineEmits(['dirty', 'saved']);

const fields = ref(null);
const tags = ref('');
const custom = ref([]);
const revision = ref(0);
const savedText = ref('');
const savedAs = ref('');
const saving = ref(false);
const error = ref(null);
const reloadable = ref(false);

const structure = computed(() => structureSvg(fields.value?.smiles.trim(), 260, 170));
const edited = computed(() => ({
    ...fields.value,
    tags: [...new Set(tags.value.split(',').map((t) => t.trim()).filter(Boolean))],
    custom: Object.fromEntries(custom.value.map((r) => [r.name.trim(), r.value.trim()]).filter(([name]) => name)),
}));
const dirty = computed(() => Boolean(fields.value) && JSON.stringify([edited.value, unnamed.value]) !== savedAs.value);
/** Values without a name cannot be stored; they count as a change so that they are not lost silently. */
const unnamed = computed(() => custom.value.filter((r) => !r.name.trim() && r.value.trim()).length);

watch(dirty, (value) => emit('dirty', value));

function show(document) {
    fields.value = { ...document.fields };
    tags.value = document.fields.tags.join(', ');
    custom.value = Object.entries(document.fields.custom).map(([name, value]) => ({ name, value }));
    revision.value = document.revision;
    savedAs.value = JSON.stringify([edited.value, 0]);
    savedText.value = document.updated
        ? [new Date(document.updated).toLocaleString(), document.author && `by ${document.author}`].filter(Boolean).join(' ')
        : '';
}

async function load() {
    error.value = null;
    try {
        show(await loadMetadata(props.id));
    } catch (e) {
        error.value = e.message;
        reloadable.value = true;
    }
}

async function save() {
    const names = custom.value.map((r) => r.name.trim()).filter(Boolean);
    error.value = null;
    reloadable.value = false;
    if (unnamed.value) {
        error.value = 'Give every added field a name.';
    } else if (new Set(names).size !== names.length) {
        error.value = 'Two added fields have the same name.';
    }
    if (error.value) {
        return;
    }
    saving.value = true;
    try {
        const sent = JSON.stringify([edited.value, 0]);
        const saved = await saveMetadata(props.id, revision.value, edited.value);
        if (JSON.stringify([edited.value, unnamed.value]) === sent) {
            show(saved);
        } else {
            // The person kept typing while it was saved: keep their text, still marked as unsaved.
            revision.value = saved.revision;
            savedAs.value = sent;
        }
        emit('saved');
    } catch (e) {
        error.value = e.message;
        reloadable.value = e.status === 409;
    } finally {
        saving.value = false;
    }
}

onMounted(load);
</script>
