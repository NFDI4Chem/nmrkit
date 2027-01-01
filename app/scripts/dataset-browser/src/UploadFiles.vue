<template>
    <div class="flex flex-wrap items-center gap-2">
        <button type="button" class="chip" @click="$emit('back')">‹ All samples</button>
        <h2 class="mr-auto text-xl font-bold">Files</h2>
        <div class="flex gap-1 rounded-lg bg-gray-100 p-1" role="group" aria-label="View">
            <button type="button" class="segment" aria-pressed="false" @click="$emit('back')">Samples</button>
            <button type="button" class="segment segment-on" aria-pressed="true">Files</button>
        </div>
    </div>

    <div class="flex flex-wrap items-center gap-2 text-sm">
        <input v-model="search" type="search" class="field !mt-0 min-w-0 flex-1 basis-48 sm:max-w-xs" placeholder="Find a folder or experiment" aria-label="Find a folder or experiment" />
        <label class="flex items-center gap-1.5">
            <span class="max-sm:sr-only">Sort by</span>
            <select v-model="order" class="field !mt-0 !w-auto">
                <option v-for="(name, key) in ORDERS" :key="key" :value="key">{{ name }}</option>
            </select>
        </label>
        <button type="button" class="chip" @click="opened = new Set(allOpen ? [] : batch.samples.map((s) => s.id))">{{ allOpen ? 'Close all' : 'Open all' }}</button>
        <button type="button" class="chip" :disabled="busy || batch.samples.length >= limits.mostSamples" @click="askForFolder(false)">New folder</button>
        <InfoTip about="the files">
            <p>Each folder is one sample. Select experiments to move them to another folder, or drag them there.</p>
            <p>The measured files are never changed. A moved experiment is checked again with the structure of its new folder.</p>
        </InfoTip>
    </div>
    <form v-if="naming" class="flex flex-wrap items-center gap-2 rounded-lg border border-gray-200 bg-white p-3 text-sm" @submit.prevent="makeFolder">
        <input ref="nameField" v-model="newName" class="field !mt-0 min-w-0 flex-1 basis-48 sm:max-w-xs" maxlength="120" placeholder="Name of the new folder" aria-label="Name of the new folder" @keydown.esc="naming = null" />
        <button type="submit" class="chip font-semibold" :disabled="busy || !newName.trim()">{{ naming.move ? `Create and move ${count(experiments.length, 'experiment')}` : 'Create' }}</button>
        <button type="button" class="chip" @click="naming = null">Cancel</button>
    </form>
    <p v-if="error" role="alert" class="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800">{{ error }}</p>

    <ul class="overflow-hidden rounded-lg border border-gray-200 bg-white text-sm" aria-label="Folders">
        <li
            v-for="{ sample, shown } in rows"
            :key="sample.id"
            class="border-b border-gray-200 last:border-b-0"
            :class="{ 'bg-teal-50 ring-2 ring-inset ring-teal-600': target === sample.id }"
            @dragover="over($event, sample)"
            @dragleave="leave"
            @drop="drop($event, sample)"
        >
            <div class="flex min-h-[2.75rem] items-center gap-2 px-2">
                <input type="checkbox" class="h-4 w-4 shrink-0 accent-teal-600" :class="{ invisible: isSubmitted(sample) }" :checked="chosen.has(sample.id)" :indeterminate.prop="!chosen.has(sample.id) && sample.experiments.some((e) => chosen.has(keyOf(sample, e)))" :aria-label="`Select ${sample.name}`" @change="toggleSample(sample)" />
                <form v-if="renaming === sample.id" class="flex min-w-0 flex-1 gap-2 py-1" @submit.prevent="rename(sample)">
                    <input ref="renameField" v-model="newName" class="field !mt-0 min-w-0 flex-1" maxlength="120" aria-label="Name of the folder" @keydown.esc="renaming = ''" />
                    <button type="submit" class="chip" :disabled="busy || !newName.trim()">Save</button>
                </form>
                <template v-else>
                    <button type="button" class="flex min-w-0 flex-1 items-center gap-2 py-1.5 text-left" :aria-expanded="isOpen(sample)" @click="flip(opened, sample.id)">
                        <AppIcon name="down" class="shrink-0 text-gray-500 transition-transform" :class="{ '-rotate-90': !isOpen(sample) }" />
                        <span class="min-w-0">
                            <span class="font-semibold [overflow-wrap:anywhere]">{{ sample.name }}</span>
                            <span class="ml-2 text-xs text-gray-600 max-sm:ml-0 max-sm:block">{{ about(sample) }}</span>
                        </span>
                    </button>
                    <UploadState class="shrink-0 text-right max-sm:max-w-[6rem]" :sample="sample" />
                    <button v-if="!isSubmitted(sample)" type="button" class="act shrink-0" :aria-label="`Rename ${sample.name}`" title="Rename" @click="startRenaming(sample.id, sample.name)"><AppIcon name="described" /></button>
                    <button type="button" class="act shrink-0" :aria-label="`Open the sample ${sample.name}`" title="Spectra and structure" @click="$emit('open', sample.id)"><AppIcon name="spectrum" /></button>
                </template>
            </div>
            <ul v-if="isOpen(sample)" class="pb-1.5">
                <li v-for="e in shown" :key="e.name">
                    <div class="flex items-center gap-2 py-0.5 pl-6 pr-2 hover:bg-teal-50/60 sm:pl-9" :draggable="!isSubmitted(sample) && renaming !== keyOf(sample, e)" @dragstart="drag($event, sample, e)" @dragend="stopDragging">
                        <input type="checkbox" class="h-4 w-4 shrink-0 accent-teal-600" :class="{ invisible: isSubmitted(sample) }" :checked="isChosen(sample, e)" :aria-label="`Select ${e.name} of ${sample.name}`" @change="toggle(sample, e)" />
                        <form v-if="renaming === keyOf(sample, e)" class="flex min-w-0 flex-1 gap-2" @submit.prevent="rename(sample, e)">
                            <input ref="renameField" v-model="newName" class="field !mt-0 min-w-0 flex-1 font-mono" maxlength="120" aria-label="Name of the experiment" @keydown.esc="renaming = ''" />
                            <button type="submit" class="chip" :disabled="busy || !newName.trim()">Save</button>
                        </form>
                        <template v-else>
                            <button type="button" class="flex min-w-0 flex-1 flex-wrap items-baseline gap-x-2 py-1 text-left" :aria-expanded="inside.has(keyOf(sample, e))" @click="look(sample, e)">
                                <span class="font-mono text-xs [overflow-wrap:anywhere]">{{ e.name }}</span>
                                <span class="font-semibold">{{ nameOf(e) }}</span>
                                <span class="text-xs text-gray-600 [overflow-wrap:anywhere]">{{ [e.solvent, e.pulse, e.title].filter(Boolean).join(' · ') }}</span>
                            </button>
                            <span class="shrink-0 text-xs tabular-nums text-gray-600">{{ megabytes(e.bytes) }}</span>
                            <button v-if="!isSubmitted(sample)" type="button" class="act shrink-0" :aria-label="`Rename ${e.name}`" title="Rename" @click="startRenaming(keyOf(sample, e), e.name)"><AppIcon name="described" /></button>
                        </template>
                    </div>
                    <ul v-if="inside.has(keyOf(sample, e))" class="mb-1 ml-14 mr-2 max-h-64 overflow-auto rounded-md border border-gray-200 bg-gray-50 px-2 py-1 font-mono text-xs sm:ml-[4.5rem]">
                        <li v-if="!filesOf(sample, e)" class="text-gray-600">Loading…</li>
                        <li v-for="file in filesOf(sample, e) ?? []" :key="file.path" class="flex gap-3">
                            <button v-if="isText(file)" type="button" class="min-w-0 flex-1 text-left text-teal-700 underline [overflow-wrap:anywhere]" @click="read(sample, file)">{{ file.short }}</button>
                            <span v-else class="min-w-0 flex-1 [overflow-wrap:anywhere]">{{ file.short }}</span>
                            <span class="shrink-0 tabular-nums text-gray-600">{{ megabytes(file.size) }}</span>
                        </li>
                    </ul>
                </li>
                <li v-for="x in extrasOf(sample)" :key="`extra ${x.name}`" class="flex items-center gap-2 py-1 pl-12 pr-2 text-xs sm:pl-[3.75rem]">
                    <a :href="extraOf(batch.id, sample.id, x.name)" class="min-w-0 flex-1 font-mono text-teal-700 underline [overflow-wrap:anywhere]" download>{{ x.name }}</a>
                    <span class="tabular-nums text-gray-600">{{ megabytes(x.bytes) }}</span>
                </li>
                <li v-if="!shown.length && !extrasOf(sample).length" class="py-1.5 pl-12 text-xs text-gray-600 sm:pl-[3.75rem]">{{ sample.experiments.length ? 'Nothing found here' : 'Empty. Move experiments here.' }}</li>
            </ul>
        </li>
        <li v-if="!rows.length" class="p-8 text-center text-gray-600">{{ wanted ? 'Nothing found' : 'No folders' }}</li>
    </ul>

    <DropZone v-if="batch.samples.length < limits.mostSamples" class="flex flex-wrap items-center justify-center gap-3 p-3 text-sm text-gray-600" :disabled="isSending || Boolean(dragged)" @files="$emit('files', $event)">Add more samples</DropZone>
    <p v-if="sending.batch === batch.id && isSending" class="text-sm text-gray-600" role="status">Uploading… {{ Math.floor(share * 100) }}%. Keep this page open.</p>

    <details v-if="batch.removed.length" class="rounded-lg border border-gray-200 bg-white px-3 py-2 text-sm">
        <summary class="cursor-pointer font-semibold">Removed ({{ batch.removed.length }})</summary>
        <ul class="mt-2 divide-y divide-gray-100">
            <li v-for="gone in batch.removed" :key="gone.id" class="flex items-center gap-3 py-1">
                <span class="min-w-0 flex-1 [overflow-wrap:anywhere]">{{ gone.in }}<template v-if="gone.experiment"> / <span class="font-mono text-xs">{{ gone.experiment }}</span></template></span>
                <button type="button" class="chip" :disabled="busy" @click="restore([gone.id])">Restore</button>
            </li>
        </ul>
        <div class="mt-2 flex flex-wrap gap-2 border-t border-gray-200 pt-2">
            <button type="button" class="chip" :disabled="busy" @click="restore(batch.removed.map((r) => r.id))">Restore all</button>
            <button type="button" class="chip !text-red-700" :disabled="busy" @click="empty">Delete for good</button>
        </div>
    </details>
    <p v-if="batch.not_kept.length" class="text-xs text-gray-600 [overflow-wrap:anywhere]">Not kept, because they belong to no sample or are too large: {{ batch.not_kept.join(', ') }}</p>

    <div v-if="chosen.size || note" class="sticky bottom-0 z-20 -mx-3 flex max-lg:pr-16 lg:max-2xl:pr-36 flex-wrap items-center gap-2 border-t border-gray-200 bg-white px-3 py-2.5 text-sm sm:mx-0 sm:rounded-lg sm:border sm:shadow-lg" role="region" aria-label="Selected files">
        <template v-if="chosen.size">
            <span class="mr-auto font-semibold">{{ selectedText }}</span>
            <select class="field !mt-0 !w-40" aria-label="Move to" :disabled="busy || !experiments.length" @change="moveTo">
                <option value="">Move to…</option>
                <option value="new">New folder…</option>
                <option v-for="s in targets" :key="s.id" :value="s.id">{{ s.name }}</option>
            </select>
            <a :href="zipOf(batch.id, items)" class="chip flex items-center gap-1.5" download><AppIcon name="download" />Download</a>
            <button type="button" class="chip" :disabled="busy" @click="remove">Remove</button>
            <button type="button" class="act" aria-label="Clear the selection" title="Clear the selection" @click="chosen = new Set()"><AppIcon name="close" /></button>
        </template>
        <template v-else>
            <span class="flex-1" role="status">{{ note.text }}</span>
            <button v-if="note.undo" type="button" class="font-semibold text-teal-700 underline" :disabled="busy" @click="undo">Undo</button>
            <button type="button" class="act" aria-label="Close" @click="note = null"><AppIcon name="close" /></button>
        </template>
    </div>

    <dialog ref="dialog" class="w-[95vw] max-w-4xl rounded-lg p-4 backdrop:bg-gray-900/40" aria-label="Text of a file" @close="text = null" @click.self="dialog.close()">
        <div class="mb-2 flex items-center gap-3">
            <h3 class="min-w-0 flex-1 font-mono text-sm font-bold [overflow-wrap:anywhere]">{{ text?.name }}</h3>
            <button type="button" class="chip" @click="dialog.close()">Close</button>
        </div>
        <pre class="max-h-[70vh] overflow-auto whitespace-pre-wrap rounded-md bg-gray-50 p-3 text-xs [overflow-wrap:anywhere]">{{ text?.body }}</pre>
    </dialog>
</template>

<script setup>
/** The folders of an upload with their experiments and files: select, move, rename, remove and bring back. */
import { computed, nextTick, ref, shallowRef, watch } from 'vue';
import AppIcon from './AppIcon.vue';
import DropZone from './DropZone.vue';
import InfoTip from './InfoTip.vue';
import UploadState from './UploadState.vue';
import { addFolder, emptyRemoved, extraOf, loadSeveral, loadUploadedFiles, moveUploaded, removeUploaded, renameExperiment, restoreUploaded, saveUploaded, uploadedFiles, zipOf } from './api.js';
import { ORDERS, filesIn, foldersOf } from './folders.js';
import { isSending, sending, share } from './sending.js';
import { count, isSubmitted, megabytes, nameOf } from './uploads.js';

const MOST_TEXT = 300_000; // bytes that are shown as text
const props = defineProps({
    batch: { type: Object, required: true },
    limits: { type: Object, required: true },
});
const emit = defineEmits(['changed', 'files', 'open', 'back']);

// What is listed
const search = ref('');
const order = ref('upload');
const opened = ref(new Set(props.batch.samples.length <= 5 ? props.batch.samples.map((s) => s.id) : []));
const inside = ref(new Set()); // experiments whose files are listed
const wanted = computed(() => search.value.trim().toLowerCase());
const rows = computed(() => foldersOf(props.batch.samples, wanted.value, order.value));
const allOpen = computed(() => props.batch.samples.every((s) => opened.value.has(s.id)));
const isOpen = (sample) => Boolean(wanted.value) || opened.value.has(sample.id);
const keyOf = (sample, e) => `${sample.id}/${e.name}`;
const extrasOf = (sample) => sample.extras.filter(({ name }) => !wanted.value || `${sample.name} ${name}`.toLowerCase().includes(wanted.value));
const about = ({ experiments: all, extras }) => [count(all.length, 'experiment'), extras.length && count(extras.length, 'other file'), megabytes([...all, ...extras].reduce((sum, { bytes }) => sum + bytes, 0))].filter(Boolean).join(', ');
function flip(set, key) {
    set.delete(key) || set.add(key);
}

const lists = ref({}); // the files by sample, as { of, files }
async function look(sample, e) {
    flip(inside.value, keyOf(sample, e));
    await fetchFiles(sample);
}
const stateOf = (sample) => sample.experiments.map((e) => e.name).join('\n');
async function fetchFiles(sample) {
    const of = stateOf(sample);
    if (lists.value[sample.id]?.of !== of) {
        try {
            lists.value = { ...lists.value, [sample.id]: { of, files: await loadUploadedFiles(props.batch.id, sample.id) } };
        } catch (problem) {
            error.value = problem.message;
        }
    }
}
const filesOf = (sample, e) => (lists.value[sample.id]?.of === stateOf(sample) ? filesIn(lists.value[sample.id].files, e.name) : null);
watch(
    () => props.batch.samples,
    (samples) => samples.filter((s) => s.experiments.some((e) => inside.value.has(keyOf(s, e)))).forEach(fetchFiles),
);

const isText = ({ short, size }) => size > 0 && size <= MOST_TEXT && (/(^|\/)(acqu\d?s?|proc\d?s?|procpar|title|pulseprogram|text|log|auditp\.txt|audita\.txt|cpdprg\d*|uxnmr\.(info|par))$/i.test(short) || /\.(txt|csv|xml|json|jdx|dx)$/i.test(short));
const dialog = ref(null);
const text = shallowRef(null);
async function read(sample, { path, short }) {
    try {
        const [blob] = await loadSeveral([path], uploadedFiles(props.batch.id, sample.id));
        text.value = { name: short, body: await blob.text() };
        dialog.value.showModal();
    } catch (problem) {
        error.value = problem.message;
    }
}

// What is selected: <sample> for a whole folder, <sample>/<experiment> for one experiment
const chosen = ref(new Set());
const isChosen = (sample, e) => chosen.value.has(sample.id) || chosen.value.has(keyOf(sample, e));
function toggleSample(sample) {
    const whole = chosen.value.has(sample.id);
    sample.experiments.forEach((e) => chosen.value.delete(keyOf(sample, e)));
    whole ? chosen.value.delete(sample.id) : chosen.value.add(sample.id);
}
function toggle(sample, e) {
    if (chosen.value.delete(sample.id)) {
        sample.experiments.filter((o) => o !== e).forEach((o) => chosen.value.add(keyOf(sample, o)));
    } else {
        flip(chosen.value, keyOf(sample, e));
    }
}
watch(
    () => props.batch.samples,
    (samples) => {
        const there = new Set(samples.filter((s) => !isSubmitted(s)).flatMap((s) => [s.id, ...s.experiments.map((e) => keyOf(s, e))]));
        chosen.value = new Set([...chosen.value].filter((key) => there.has(key)));
    },
);
/** As the server takes them. */
const items = computed(() => props.batch.samples.flatMap((s) => (chosen.value.has(s.id) ? [{ sample: s.id, experiment: '' }] : s.experiments.filter((e) => chosen.value.has(keyOf(s, e))).map((e) => ({ sample: s.id, experiment: e.name })))));
const experiments = computed(() => props.batch.samples.flatMap((s) => s.experiments.filter((e) => isChosen(s, e)).map((e) => ({ sample: s.id, experiment: e.name }))));
const targets = computed(() => props.batch.samples.filter((s) => !isSubmitted(s)));
const selectedText = computed(() => {
    const folders = items.value.filter((i) => !i.experiment).length;
    const single = items.value.length - folders;

    return `${[folders && count(folders, 'folder'), single && count(single, 'experiment')].filter(Boolean).join(' and ')} selected`;
});

// What a person changes
const busy = ref(false);
const error = ref(null);
const note = shallowRef(null); // { text, undo }
async function run(work) {
    busy.value = true;
    error.value = null;
    note.value = null;
    try {
        const news = await work();
        emit('changed', news);

        return news;
    } catch (problem) {
        error.value = problem.message;

        return null;
    } finally {
        busy.value = false;
    }
}
const nameOfSample = (id) => props.batch.samples.find((s) => s.id === id)?.name ?? '';

async function move(what, to, name = nameOfSample(to)) {
    const news = await run(() => moveUploaded(props.batch.id, what, to));
    if (news) {
        chosen.value = new Set();
        opened.value.add(to);
        note.value = { text: `${count(news.moved.length, 'experiment')} moved to ${name}`, undo: () => moveBack(news.moved) };
    }
}
/** To where each was, and under its name there if it was changed. */
async function moveBack(moved) {
    for (const from of new Set(moved.map((m) => m.from))) {
        const those = moved.filter((m) => m.from === from);
        const news = await run(() => moveUploaded(props.batch.id, those.map(({ sample, experiment }) => ({ sample, experiment })), from));
        if (!news) {
            return;
        }
        for (const back of news.moved) {
            const { was } = those.find((m) => m.experiment === back.was);
            if (back.experiment !== was && !(await run(() => renameExperiment(props.batch.id, from, back.experiment, was)))) {
                return;
            }
        }
    }
}
function moveTo({ target: { value }, target: field }) {
    field.value = '';
    if (value === 'new') {
        void askForFolder(true);
    } else if (value) {
        void move(experiments.value, value);
    }
}
async function remove() {
    const text = selectedText.value.replace('selected', 'removed');
    const news = await run(() => removeUploaded(props.batch.id, items.value));
    if (news) {
        note.value = { text, undo: () => restore(news.put_away) };
    }
}
const restore = (ids) => run(() => restoreUploaded(props.batch.id, ids));
const undo = () => note.value.undo();
function empty() {
    if (window.confirm(`Delete ${count(props.batch.removed.length, 'removed item')} for good? This cannot be undone.`)) {
        void run(() => emptyRemoved(props.batch.id));
    }
}

const naming = shallowRef(null); // { move }: whether the selected experiments go into the new folder
const newName = ref('');
const nameField = ref(null);
async function askForFolder(moving) {
    naming.value = { move: moving };
    renaming.value = '';
    newName.value = '';
    await nextTick();
    nameField.value.focus();
}
async function makeFolder() {
    const { move: moving } = naming.value;
    const name = newName.value.trim();
    const news = await run(() => addFolder(props.batch.id, name));
    if (news) {
        naming.value = null;
        opened.value.add(news.made);
        if (moving) {
            await move(experiments.value, news.made, name);
        }
    }
}

const renaming = ref('');
const renameField = ref([]);
async function startRenaming(key, name) {
    naming.value = null;
    renaming.value = key;
    newName.value = name;
    await nextTick();
    renameField.value[0]?.select();
}
async function rename(sample, e = null) {
    const name = newName.value.trim();
    if (await run(() => (e ? renameExperiment(props.batch.id, sample.id, e.name, name) : saveUploaded(props.batch.id, sample.id, { name })))) {
        renaming.value = '';
    }
}

// Drag and drop between folders
const dragged = shallowRef(null);
const target = ref('');
function drag(event, sample, e) {
    dragged.value = isChosen(sample, e) ? experiments.value : [{ sample: sample.id, experiment: e.name }];
    event.dataTransfer.effectAllowed = 'move';
    event.dataTransfer.setData('text/plain', e.name);
}
const canTake = (sample) => dragged.value && !isSubmitted(sample) && dragged.value.some((i) => i.sample !== sample.id);
function over(event, sample) {
    if (canTake(sample)) {
        event.preventDefault();
        target.value = sample.id;
    }
}
function leave(event) {
    if (!event.currentTarget.contains(event.relatedTarget)) {
        target.value = '';
    }
}
function drop(event, sample) {
    if (canTake(sample)) {
        event.preventDefault();
        void move(dragged.value, sample.id);
    }
    stopDragging();
}
function stopDragging() {
    dragged.value = null;
    target.value = '';
}
</script>
