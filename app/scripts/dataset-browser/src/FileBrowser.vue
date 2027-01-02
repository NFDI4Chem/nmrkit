<template>
    <div class="overflow-hidden rounded-lg border border-gray-200 bg-white text-sm" :class="{ 'ring-2 ring-teal-600': dropping }" data-tour="files" @dragover="overAll" @dragleave="leaveAll" @drop="dropAll">
        <div class="flex flex-wrap items-center gap-1.5 border-b border-gray-200 bg-gray-50 px-2 py-1.5">
            <button type="button" class="act" aria-label="Up" title="Up" :disabled="place.length <= root.length" :class="{ 'opacity-30': place.length <= root.length }" @click="go(place.slice(0, -1))"><AppIcon name="up" /></button>
            <nav class="flex min-w-0 flex-1 basis-48 flex-wrap items-center gap-x-0.5" aria-label="Path">
                <template v-for="(step, index) in steps" :key="step.path.join('/')">
                    <span v-if="index" class="text-gray-400" aria-hidden="true">/</span>
                    <button type="button" class="flex items-center gap-1 rounded px-1 py-0.5 hover:bg-gray-200 [overflow-wrap:anywhere]" :class="{ 'font-semibold': index === steps.length - 1, 'bg-teal-100 ring-1 ring-teal-600': target === `path ${index}` }" :aria-current="index === steps.length - 1 ? 'location' : undefined" @click="go(step.path)"><AppIcon v-if="!index" :name="root.length ? 'folder' : 'home'" />{{ step.name }}</button>
                </template>
            </nav>
            <input v-model="search" type="search" class="field !mt-0 !w-40 max-sm:!w-full max-sm:order-last" placeholder="Search" aria-label="Search in the files" />
            <div class="flex rounded-md bg-gray-200 p-0.5" role="group" aria-label="View">
                <button v-for="[key, name] in VIEWS" :key="key" type="button" class="rounded p-1" :class="view === key ? 'bg-white text-teal-700 shadow-sm' : 'text-gray-600'" :aria-pressed="view === key" :aria-label="name" :title="name" @click="view = key"><AppIcon :name="key" /></button>
            </div>
            <button v-if="!root.length" type="button" class="chip flex items-center gap-1" :disabled="busy || batch.samples.length >= limits.mostSamples" @click="askForFolder(false)"><AppIcon name="plus" />New folder</button>
        </div>

        <form v-if="naming" class="flex flex-wrap items-center gap-2 border-b border-gray-200 p-2" @submit.prevent="naming.entry ? rename() : makeFolder()">
            <input ref="nameField" v-model="newName" class="field !mt-0 min-w-0 flex-1 basis-48 sm:max-w-xs" maxlength="120" :aria-label="naming.title" :placeholder="naming.title" @keydown.esc="naming = null" />
            <button type="submit" class="chip font-semibold" :disabled="busy || !newName.trim()">{{ naming.entry ? 'Rename' : naming.move ? `Create and move ${count(experiments.length, 'experiment')}` : 'Create' }}</button>
            <button type="button" class="chip" @click="naming = null">Cancel</button>
        </form>
        <p v-if="error" role="alert" class="border-b border-red-200 bg-red-50 px-3 py-2 text-red-800">{{ error }}</p>

        <div class="flex min-h-[18rem]" :class="root.length ? 'max-h-[28rem]' : 'max-h-[max(24rem,calc(100vh-22rem))]'">
            <div class="hidden w-60 min-w-[10rem] max-w-[50%] shrink-0 resize-x flex-col overflow-auto border-r border-gray-200 md:flex">
                <div class="sticky top-0 z-10 flex items-center border-b border-gray-200 bg-white px-2 py-1 text-xs font-semibold text-gray-600">
                    <span class="mr-auto">Folders</span>
                    <button type="button" class="hover:text-teal-700" @click="open = new Set(open.size ? [] : tree.map((row) => row.key))">{{ open.size ? 'Close all' : 'Open all' }}</button>
                </div>
                <ul class="p-1" aria-label="Folders">
                    <li v-for="row in tree" :key="row.key" class="flex items-center rounded pr-1" :class="{ 'bg-teal-50 font-semibold text-teal-800': isHere(row), 'bg-teal-100 ring-1 ring-teal-600': target === row.key }" :style="{ paddingLeft: `${(row.depth - (root.length ? 1 : 0)) * 0.9}rem` }" @dragover="over($event, row)" @dragleave="leave" @drop="drop($event, row)">
                        <button type="button" class="flex h-7 w-5 shrink-0 items-center justify-center text-gray-500" :class="{ invisible: row.leaf }" :aria-label="`${open.has(row.key) ? 'Close' : 'Open'} ${row.name}`" :aria-expanded="open.has(row.key)" @click="unfold(row)"><AppIcon name="down" class="!h-3 !w-3 transition-transform" :class="{ '-rotate-90': !open.has(row.key) }" /></button>
                        <button type="button" class="flex min-w-0 flex-1 items-center gap-1.5 py-1 text-left" :title="row.name" @click="go(row.path)"><AppIcon :name="row.type === 'experiment' ? 'spectrum' : 'folder'" :class="colour(row)" /><span class="truncate">{{ row.name }}</span></button>
                    </li>
                </ul>
            </div>

            <div class="relative min-w-0 flex-1 overflow-auto">
                <p v-if="!entries" class="p-8 text-center text-gray-600" role="status">Loading…</p>
                <p v-else-if="!entries.length" class="p-8 text-center text-gray-600">{{ search.trim() ? 'Nothing found' : 'This folder is empty.' }}</p>
                <table v-else-if="view === 'rows'" class="w-full">
                    <thead class="sticky top-0 z-10 bg-white text-left text-xs text-gray-600 shadow-[0_1px_0_#e5e7eb]">
                        <tr>
                            <th class="w-8 py-1.5 pl-3"><input v-if="selectable.length" type="checkbox" class="h-4 w-4 align-middle accent-teal-600" :checked="allChosen" :indeterminate.prop="chosen.size > 0 && !allChosen" aria-label="Select all" @change="chosen = new Set(allChosen ? [] : selectable.map((e) => e.key))" /></th>
                            <th v-for="[key, name, style] in columns" :key="key" class="px-2 py-1.5 font-semibold" :class="style" :aria-sort="order === key ? (down ? 'descending' : 'ascending') : 'none'"><button type="button" class="hover:text-teal-700" @click="sortBy(key)">{{ name }}<span aria-hidden="true" :class="{ invisible: order !== key }"> {{ down ? '↓' : '↑' }}</span></button></th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr v-for="entry in entries" :key="entry.key" class="border-b border-gray-100 last:border-b-0 hover:bg-teal-50/60" :class="{ 'bg-teal-50': chosen.has(entry.key), 'outline outline-2 -outline-offset-2 outline-teal-600': target === entry.key }" :draggable="canMove(entry)" @dragstart="drag($event, entry)" @dragend="stopDragging" @dragover="over($event, entry)" @dragleave="leave" @drop="drop($event, entry)">
                            <td class="py-1.5 pl-3"><input v-if="canChoose(entry)" type="checkbox" class="h-4 w-4 align-middle accent-teal-600" :checked="chosen.has(entry.key)" :aria-label="`Select ${entry.name}`" @change="flip(entry.key)" /></td>
                            <td class="max-w-0 px-2 py-1.5 w-1/2">
                                <component :is="tagOf(entry)" v-bind="linkOf(entry)" class="flex max-w-full items-start gap-2 text-left" :class="{ 'hover:underline': tagOf(entry) !== 'span' }" @click="openEntry(entry, $event)">
                                    <AppIcon :name="iconOf(entry)" class="mt-0.5" :class="colour(entry)" />
                                    <span class="min-w-0"><span class="font-medium [overflow-wrap:anywhere]">{{ entry.name }}</span><span v-if="search.trim() && entry.type !== 'sample'" class="block text-xs text-gray-500">in {{ entry.sample.name }}</span><span v-if="entry.about" class="block truncate text-xs text-gray-600">{{ entry.about }}</span></span>
                                </component>
                            </td>
                            <td class="px-2 py-1.5 text-gray-700 max-sm:hidden">{{ entry.kind }}</td>
                            <td class="whitespace-nowrap px-2 py-1.5 text-right tabular-nums text-gray-600">{{ sizeOf(entry) }}</td>
                            <td v-if="!root.length && !place.length" class="px-2 py-1.5"><UploadState v-if="entry.type === 'sample'" :sample="entry.sample" /></td>
                        </tr>
                    </tbody>
                </table>
                <ul v-else class="grid grid-cols-[repeat(auto-fill,minmax(8.5rem,1fr))] gap-2 p-3">
                    <li v-for="entry in entries" :key="entry.key" class="relative rounded-md border hover:border-teal-600" :class="[chosen.has(entry.key) ? 'border-teal-600 bg-teal-50' : 'border-gray-200', { 'ring-2 ring-teal-600': target === entry.key }]" :draggable="canMove(entry)" @dragstart="drag($event, entry)" @dragend="stopDragging" @dragover="over($event, entry)" @dragleave="leave" @drop="drop($event, entry)">
                        <input v-if="canChoose(entry)" type="checkbox" class="absolute left-1.5 top-1.5 h-4 w-4 accent-teal-600" :checked="chosen.has(entry.key)" :aria-label="`Select ${entry.name}`" @change="flip(entry.key)" />
                        <component :is="tagOf(entry)" v-bind="linkOf(entry)" class="flex h-full w-full flex-col items-center gap-1 px-2 pb-2 pt-4 text-center" :title="entry.about" @click="openEntry(entry, $event)">
                            <AppIcon :name="iconOf(entry)" class="!h-9 !w-9" :class="colour(entry)" />
                            <span class="line-clamp-2 font-medium [overflow-wrap:anywhere]">{{ entry.name }}</span>
                            <span class="text-xs text-gray-600">{{ entry.type === 'sample' ? entry.about : entry.kind }}</span>
                        </component>
                    </li>
                </ul>
            </div>
        </div>

        <div class="flex min-h-[2.75rem] flex-wrap items-center gap-2 border-t border-gray-200 bg-gray-50 px-2 py-1.5" role="region" aria-label="Selected files">
            <template v-if="chosen.size">
                <span class="mr-auto font-semibold">{{ selectedText }}</span>
                <template v-if="experiments.length && changeable">
                    <select class="field !mt-0 !w-36" aria-label="Move to" :disabled="busy" @change="moveTo">
                        <option value="">Move to…</option>
                        <option value="new">New folder…</option>
                        <option v-for="s in targets" :key="s.id" :value="s.id">{{ s.name }}</option>
                    </select>
                </template>
                <button v-if="single" type="button" class="chip" :disabled="busy" @click="askForName(single)">Rename</button>
                <button v-if="single?.type === 'sample' && !root.length" type="button" class="chip" @click="$emit('open', single.sample.id)">Open sample</button>
                <a :href="zipOf(batch.id, items)" class="chip flex items-center gap-1" download><AppIcon name="download" />Download</a>
                <button v-if="changeable" type="button" class="chip !text-red-700" :disabled="busy" @click="remove">Remove</button>
                <button type="button" class="act" aria-label="Select nothing" title="Select nothing" @click="chosen = new Set()"><AppIcon name="close" /></button>
            </template>
            <template v-else-if="note">
                <span class="mr-auto" role="status">{{ note.text }}</span>
                <button type="button" class="chip font-semibold" :disabled="busy" @click="note.undo()">Undo</button>
                <button type="button" class="act" aria-label="Close" @click="note = null"><AppIcon name="close" /></button>
            </template>
            <span v-else class="text-xs text-gray-600">{{ summary }}</span>
        </div>

        <dialog ref="dialog" class="m-auto w-[48rem] max-w-[calc(100vw-2rem)] rounded-lg p-0 shadow-xl backdrop:bg-gray-900/40" :aria-label="text?.name" @click="$event.target === dialog && dialog.close()">
            <template v-if="text">
                <div class="bar"><b class="min-w-0 flex-1 truncate font-mono">{{ text.name }}</b><button type="button" class="act" aria-label="Close" @click="dialog.close()"><AppIcon name="close" /></button></div>
                <pre class="max-h-[70vh] overflow-auto whitespace-pre-wrap p-3 text-xs [overflow-wrap:anywhere]">{{ text.body }}</pre>
            </template>
        </dialog>
    </div>
</template>

<script setup>
/** The files of an upload, or of one sample of it: folders on the left, what is in the open one on the right, as in nmrXiv. The measured files themselves are never changed. */
import { computed, nextTick, ref, shallowRef, watch } from 'vue';
import AppIcon from './AppIcon.vue';
import UploadState from './UploadState.vue';
import { addFolder, extraOf, loadSeveral, loadUploadedFiles, moveUploaded, removeUploaded, renameExperiment, restoreUploaded, saveUploaded, uploadedFiles, zipOf } from './api.js';
import { entriesAt, isText, placeIn, searchIn, sizeOf, sorted, treeOf } from './folders.js';
import { count, isSubmitted, megabytes } from './uploads.js';

const VIEWS = [['rows', 'As a list'], ['tiles', 'As tiles']];

const props = defineProps({
    batch: { type: Object, required: true },
    limits: { type: Object, required: true },
    /** The sample to show alone; empty for the whole upload. */
    only: { type: String, default: '' },
    /** Whether files can be dropped here to add samples. */
    receives: { type: Boolean, default: false },
});
const emit = defineEmits(['changed', 'open', 'receive']);

const root = computed(() => (props.only ? [props.only] : []));
const samples = computed(() => (props.only ? props.batch.samples.filter((s) => s.id === props.only) : props.batch.samples));
const place = ref([...root.value]);
const view = ref('rows');
const search = ref('');
const order = ref(null);
const down = ref(false);
const open = ref(new Set(root.value));
const nameOfSample = (id) => props.batch.samples.find((s) => s.id === id)?.name ?? '';

// The files of the samples, which are asked for when a folder inside one is opened
const lists = ref({}); // by sample, as { of, files }
const stateOf = (sample) => sample.experiments.map((e) => e.name).join('\n');
const files = computed(() => Object.fromEntries(props.batch.samples.filter((s) => lists.value[s.id]?.of === stateOf(s)).map((s) => [s.id, lists.value[s.id].files])));
async function fetchFiles(id) {
    const sample = props.batch.samples.find((s) => s.id === id);
    if (sample && !files.value[id]) {
        const of = stateOf(sample);
        try {
            lists.value = { ...lists.value, [id]: { of, files: await loadUploadedFiles(props.batch.id, id) } };
        } catch (problem) {
            error.value = problem.message;
        }
    }
}
const inner = computed(() => [...new Set([place.value, ...[...open.value].map((key) => key.split('/'))].filter((path) => path.length > 1).map(([id]) => id))]);
watch([inner, () => props.batch.samples], () => inner.value.forEach(fetchFiles));

const steps = computed(() => {
    const [id, ...inside] = place.value;
    const all = [...(props.only ? [] : [{ name: 'Upload', path: [] }]), ...(id ? [{ name: nameOfSample(id), path: [id] }] : []), ...inside.map((name, n) => ({ name, path: [id, ...inside.slice(0, n + 1)] }))];

    return all;
});
const tree = computed(() => treeOf(samples.value, files.value, open.value));
const isHere = ({ path }) => path.join('/') === place.value.join('/');
const entries = computed(() => {
    const found = search.value.trim() ? searchIn(samples.value, search.value) : entriesAt(samples.value, files.value, place.value);

    return found && sorted(found, order.value ?? (place.value.length > 1 ? 'name' : null), down.value);
});
const columns = computed(() => [['name', 'Name', ''], ['kind', 'Kind', 'max-sm:hidden'], ['size', 'Size', 'text-right'], ...(!props.only && !place.value.length ? [['state', 'State', '']] : [])]);
const summary = computed(() => (entries.value?.length ? `${count(entries.value.length, 'item')}, ${megabytes(entries.value.reduce((sum, e) => sum + e.bytes, 0))}` : ''));
function sortBy(key) {
    down.value = order.value === key && !down.value;
    order.value = key;
}

function go(path) {
    place.value = path;
    search.value = '';
    chosen.value = new Set();
    naming.value = null;
    path.forEach((_, n) => n < path.length - 1 && open.value.add(path.slice(0, n + 1).join('/')));
}
function unfold(row) {
    open.value.delete(row.key) || open.value.add(row.key);
}
const iconOf = ({ type, folder }) => (type === 'experiment' ? 'spectrum' : folder ? 'folder' : 'file');
const colour = ({ type, folder }) => (type === 'sample' ? 'text-sky-600' : type === 'experiment' ? 'text-teal-700' : folder ? 'text-amber-600' : 'text-gray-500');
const tagOf = (entry) => (entry.type === 'extra' ? 'a' : entry.folder || isText(entry) ? 'button' : 'span');
const linkOf = (entry) => (entry.type === 'extra' ? { href: extraOf(props.batch.id, entry.sample.id, entry.name), download: '' } : tagOf(entry) === 'button' ? { type: 'button' } : {});
function openEntry(entry) {
    if (entry.folder) {
        go(entry.path);
    } else if (isText(entry)) {
        void read(entry);
    }
}
const dialog = ref(null);
const text = shallowRef(null);
async function read({ name, sample, file, experiment }) {
    try {
        const [blob] = await loadSeveral([file ?? experiment.name], uploadedFiles(props.batch.id, sample.id));
        text.value = { name, body: await blob.text() };
        await nextTick();
        dialog.value.showModal();
    } catch (problem) {
        error.value = problem.message;
    }
}

// What is selected: samples and experiments
const chosen = ref(new Set());
const canChoose = ({ type }) => type === 'sample' || type === 'experiment';
const canMove = ({ type, sample }) => type === 'experiment' && !isSubmitted(sample);
const selectable = computed(() => (entries.value ?? []).filter(canChoose));
const allChosen = computed(() => selectable.value.length > 0 && selectable.value.every((e) => chosen.value.has(e.key)));
function flip(key) {
    chosen.value.delete(key) || chosen.value.add(key);
}
const picked = computed(() => selectable.value.filter((e) => chosen.value.has(e.key)));
/** As the server takes them. */
const asItem = ({ sample, experiment }) => ({ sample: sample.id, experiment: experiment?.name ?? '' });
const items = computed(() => picked.value.map(asItem));
const experiments = computed(() => picked.value.flatMap((e) => (e.type === 'experiment' ? [asItem(e)] : e.sample.experiments.map((x) => ({ sample: e.sample.id, experiment: x.name })))));
const changeable = computed(() => picked.value.every((e) => !isSubmitted(e.sample)));
const single = computed(() => (picked.value.length === 1 && changeable.value ? picked.value[0] : null));
const targets = computed(() => props.batch.samples.filter((s) => !isSubmitted(s) && experiments.value.some((e) => e.sample !== s.id)));
const selectedText = computed(() => {
    const folders = picked.value.filter((e) => e.type === 'sample').length;

    return `${[folders && count(folders, 'sample'), picked.value.length - folders && count(picked.value.length - folders, 'experiment')].filter(Boolean).join(' and ')} selected`;
});
watch(search, () => (chosen.value = new Set()));
watch(
    () => props.batch.samples,
    () => {
        place.value = props.only ? [props.only, ...placeIn(samples.value, place.value).slice(1)] : placeIn(samples.value, place.value);
        const there = new Set(selectable.value.map((e) => e.key));
        chosen.value = new Set([...chosen.value].filter((key) => there.has(key)));
    },
);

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

async function move(what, to, name = nameOfSample(to)) {
    const news = await run(() => moveUploaded(props.batch.id, what, to));
    if (news) {
        chosen.value = new Set();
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
function moveTo({ target: field }) {
    const { value } = field;
    field.value = '';
    if (value === 'new') {
        void askForFolder(true);
    } else if (value) {
        void move(experiments.value, value);
    }
}
async function remove() {
    const said = selectedText.value.replace('selected', 'removed');
    const news = await run(() => removeUploaded(props.batch.id, items.value));
    if (news) {
        note.value = { text: said, undo: () => run(() => restoreUploaded(props.batch.id, news.put_away)) };
    }
}

const naming = shallowRef(null); // { title, move } for a new folder, which the selected experiments go into or not, or { title, entry }
const newName = ref('');
const nameField = ref(null);
async function ask(what, name) {
    naming.value = what;
    newName.value = name;
    await nextTick();
    nameField.value.select();
}
const askForFolder = (moving) => ask({ title: 'Name of the new folder', move: moving }, '');
const askForName = (entry) => ask({ title: 'New name', entry }, entry.name);
async function makeFolder() {
    const { move: moving } = naming.value;
    const name = newName.value.trim();
    const news = await run(() => addFolder(props.batch.id, name));
    if (news) {
        naming.value = null;
        if (moving) {
            await move(experiments.value, news.made, name);
        }
    }
}
async function rename() {
    const { entry } = naming.value;
    const name = newName.value.trim();
    if (await run(() => (entry.experiment ? renameExperiment(props.batch.id, entry.sample.id, entry.name, name) : saveUploaded(props.batch.id, entry.sample.id, { name })))) {
        naming.value = null;
    }
}

// Drag and drop: experiments to another sample, and new files from the computer
const dragged = shallowRef(null);
const target = ref('');
const dropping = ref(false);
function drag(event, entry) {
    dragged.value = chosen.value.has(entry.key) ? experiments.value : [asItem(entry)];
    event.dataTransfer.effectAllowed = 'move';
    event.dataTransfer.setData('text/plain', entry.name);
}
const canTake = ({ type, sample }) => dragged.value && type === 'sample' && !isSubmitted(sample) && dragged.value.some((i) => i.sample !== sample.id);
function over(event, entry) {
    if (canTake(entry)) {
        event.preventDefault();
        target.value = entry.key;
    }
}
function leave(event) {
    if (!event.currentTarget.contains(event.relatedTarget)) {
        target.value = '';
    }
}
function drop(event, entry) {
    if (canTake(entry)) {
        event.preventDefault();
        void move(dragged.value, entry.sample.id);
    }
    stopDragging();
}
function stopDragging() {
    dragged.value = null;
    target.value = '';
}
const fromComputer = (event) => props.receives && !dragged.value && event.dataTransfer.types.includes('Files');
function overAll(event) {
    if (fromComputer(event)) {
        event.preventDefault();
        dropping.value = true;
    }
}
function leaveAll(event) {
    dropping.value = dropping.value && event.currentTarget.contains(event.relatedTarget);
}
function dropAll(event) {
    dropping.value = false;
    if (fromComputer(event)) {
        event.preventDefault();
        emit('receive', event.dataTransfer);
    }
}
</script>
