<template>
    <div class="flex flex-wrap items-center gap-2">
        <button type="button" class="chip" @click="$emit('back')">‹ All samples</button>
        <form v-if="renaming" class="flex min-w-0 flex-1 gap-2" @submit.prevent="rename">
            <input ref="nameField" v-model="name" class="field !mt-0 min-w-0 flex-1" maxlength="120" aria-label="Name of the sample" @keydown.esc="renaming = false" />
            <button type="submit" class="chip" :disabled="saving || !name.trim()">Save</button>
        </form>
        <h2 v-else class="min-w-0 flex-1 max-sm:order-last max-sm:basis-full text-lg font-bold [overflow-wrap:anywhere]">{{ sample.name }} <button v-if="!fixed" type="button" class="act align-middle" aria-label="Rename" title="Rename" @click="startRenaming"><AppIcon name="described" /></button></h2>
        <UploadState class="max-sm:ml-auto" :sample="sample" />
        <button type="button" class="chip" aria-label="Previous sample" :disabled="!around.before" @click="$emit('open', around.before)">‹</button>
        <button type="button" class="chip" aria-label="Next sample" :disabled="!around.after" @click="$emit('open', around.after)">›</button>
    </div>

    <p v-if="error" role="alert" class="text-sm text-red-700">{{ error }}</p>
    <p v-if="sample.submission?.state === 'failed'" class="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800">Not published: {{ sample.submission.error }}. You can submit it again.</p>
    <p v-if="sample.error || sample.unreadable" class="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-950">{{ sample.error || sample.unreadable }}</p>
    <p v-if="known.length" class="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-950">
        {{ known.some((k) => k.same) ? 'This measurement is in the dataset already:' : 'The dataset has this compound:' }}
        <template v-for="(k, index) in known.slice(0, 5)" :key="k.sample">{{ index ? ', ' : ' ' }}<a :href="`#${k.sample}`" class="font-semibold text-teal-700 underline">{{ k.sample }}</a></template><template v-if="known.length > 5"> and {{ known.length - 5 }} more</template>
    </p>
    <p v-for="other in sample.exchanges ?? []" :key="other.with" class="rounded-lg border border-sky-200 bg-sky-50 px-3 py-2 text-sm text-sky-950 [overflow-wrap:anywhere]">
        {{ other.text }}
        <a v-if="other.ours" :href="`#${other.sample}`" class="font-semibold text-teal-700 underline">Open {{ other.sample }}</a>
        <button v-else type="button" class="font-semibold text-teal-700 underline" @click="$emit('open', other.with)">Open {{ other.name || other.with }}</button>
    </p>

    <section v-if="sample.verdict && needsReason(sample) && !fixed" class="space-y-2 rounded-lg border border-amber-200 bg-amber-50 p-3">
        <label class="label !text-amber-950">
            Why is this structure right? Your comment is needed before the sample can be submitted.
            <textarea v-model="reason" class="field" rows="2" maxlength="1000" placeholder="For example: OH not visible in CD3OD"></textarea>
        </label>
        <button type="button" class="chip font-semibold" :disabled="saving || reason.trim() === sample.reason" @click="save({ reason })">{{ reason.trim() === sample.reason && reason ? 'Saved' : 'Save comment' }}</button>
    </section>

    <p v-if="!fixed && tab !== 'assign' && asksForPeaks(sample) && spectra.length" class="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-lg border border-sky-200 bg-sky-50 px-3 py-2 text-sm text-sky-950">
        <span class="flex-1 basis-60">Please say which peak belongs to which atom. Most can be confirmed in one step.</span>
        <button type="button" class="chip font-semibold" @click="startAssigning">Assign peaks</button>
    </p>

    <div class="grid gap-3 lg:grid-cols-[25rem_minmax(0,1fr)]" data-tour="spectra">
        <div class="flex min-w-0 flex-col gap-3">
            <StructureMap v-if="sample.structure" fill class="lg:min-h-[20rem] lg:flex-1" :smiles="sample.structure.smiles" :assigned="assigned && { ...assigned, signals }" :focus="focus" :assignable="tab === 'assign' ? assigning.assignable.value : null" @point="pointed = $event" @keep="keep" />
            <div v-else-if="!drawing" class="flex flex-1 flex-col items-center justify-center gap-3 rounded-lg border border-dashed border-gray-300 bg-white p-6 text-sm text-gray-600">
                {{ sample.structures.length ? 'Your files give different structures. Choose the right one.' : 'No structure yet' }}
            </div>
            <div v-if="!fixed" class="space-y-2">
                <div v-if="sample.structures.length > 1" class="flex flex-wrap gap-2" role="group" aria-label="Structures in your files">
                    <button v-for="made in sample.structures" :key="made.inchikey" type="button" class="rounded-lg border bg-white p-1 text-xs text-gray-600" :class="made.inchikey === sample.structure?.inchikey ? 'border-teal-600 ring-1 ring-teal-600' : 'border-gray-300 hover:border-teal-600'" :aria-pressed="made.inchikey === sample.structure?.inchikey" :disabled="saving" :title="made.smiles" @click="save({ structure: made.smiles })">
                        <!-- eslint-disable-next-line vue/no-v-html -->
                        <span aria-hidden="true" v-html="thumbnail(made.smiles)"></span>{{ made.from === 'you' ? 'Drawn by you' : made.from }}
                    </button>
                </div>
                <button v-if="!drawing" type="button" class="chip" @click="startDrawing">{{ sample.structure ? 'Change structure' : 'Draw or paste structure' }}</button>
                <form v-else class="space-y-2 rounded-lg border border-gray-200 bg-white p-3" @submit.prevent="useDrawn">
                    <StructureInput v-model="structure" label="SMILES" />
                    <div class="flex gap-2">
                        <button type="submit" class="rounded-md bg-teal-700 px-3 py-1.5 text-sm font-semibold text-white disabled:opacity-50" :disabled="saving || !formulaOf(structure)">Use this structure</button>
                        <button type="button" class="chip" @click="drawing = false">Cancel</button>
                    </div>
                </form>
            </div>
        </div>
        <SpectraCard class="min-w-0" :prepared="prepared" :viewer="String(turn)" :message="message" :signals="focus?.signals ?? []" :moved="moved" v-on="tab === 'assign' ? { pick: assigning.pick } : {}" />
    </div>
    <p v-if="missing" class="text-xs text-gray-600">Not shown: {{ missing }}</p>

    <section ref="results" class="rounded-lg border border-gray-200 bg-white">
        <div class="flex flex-wrap items-center gap-1 border-b border-gray-200 px-2 pt-1.5" data-tour="tabs">
            <button v-for="[key, title] in tabs" :key="key" type="button" class="tab" :class="{ 'tab-on': tab === key }" :aria-pressed="tab === key" @click="openTab(key)">{{ title }}</button>
            <span class="ml-auto pb-1 text-xs text-gray-600 max-sm:hidden">{{ assignedOf(sample) }}</span>
        </div>
        <AssignPanel v-if="tab === 'assign'" class="h-80" bulk :work="assigning" @point="pointed = $event" @choose="showOne" />
        <QuickCheck v-else-if="tab === 'check'" :check="assigned.check" :structure="assigned.molfile" :focus="focus" :signals="signals" @point="pointed = $event" @keep="keep" />
        <FileBrowser v-else-if="tab === 'files'" class="!rounded-t-none !border-0" :batch="batch" :limits="limits" :only="sample.id" @changed="$emit('changed', $event)" @open="$emit('open', $event)" />
        <div v-else class="text-sm">
            <div class="overflow-x-auto">
                <table class="w-full">
                    <thead class="text-left text-xs text-gray-600"><tr class="border-b border-gray-200"><th class="px-3 py-1.5">Experiment</th><th class="px-3">Kind</th><th class="px-3">Solvent</th><th class="px-3 max-sm:hidden">Pulse program</th><th class="px-3 max-sm:hidden">Title</th><th class="px-3 text-right">Size</th></tr></thead>
                    <tbody class="divide-y divide-gray-100">
                        <tr v-for="experiment in sample.experiments" :key="experiment.name">
                            <td class="px-3 py-1.5 font-mono text-xs [overflow-wrap:anywhere]">{{ experiment.name }}</td>
                            <td class="px-3 font-semibold">{{ nameOf(experiment) }}</td>
                            <td class="px-3">{{ experiment.solvent || '–' }}</td>
                            <td class="px-3 max-sm:hidden">{{ experiment.pulse || '–' }}</td>
                            <td class="px-3 max-sm:hidden [overflow-wrap:anywhere]">{{ experiment.title || '–' }}</td>
                            <td class="whitespace-nowrap px-3 text-right tabular-nums text-gray-600">{{ megabytes(experiment.bytes) }}</td>
                        </tr>
                    </tbody>
                </table>
            </div>
            <div v-if="!fixed" class="flex flex-wrap items-center gap-2 border-t border-gray-200 px-3 py-2">
                <button type="button" class="chip" :disabled="saving" title="The sample stays here, but is not submitted" @click="save({ left_out: !sample.left_out })">{{ sample.left_out ? 'Take in again' : 'Leave out this sample' }}</button>
                <button v-if="sample.experiments.length > 1" type="button" class="chip" :disabled="saving" title="If the folder holds one spectrum each of several samples" @click="split">One sample per experiment</button>
                <label v-if="others.length" class="flex items-center gap-1.5">
                    <span>Merge with</span>
                    <select class="field !mt-0 !w-48" :disabled="saving" @change="merge">
                        <option value="">Sample…</option>
                        <option v-for="other in others" :key="other.id" :value="other.id">{{ other.name }}</option>
                    </select>
                </label>
            </div>
        </div>
    </section>
</template>

<script setup>
/** One uploaded sample: its structure, its spectra and how they agree. */
import { computed, nextTick, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue';
import AppIcon from './AppIcon.vue';
import AssignPanel from './AssignPanel.vue';
import FileBrowser from './FileBrowser.vue';
import QuickCheck from './QuickCheck.vue';
import SpectraCard from './SpectraCard.vue';
import StructureInput from './StructureInput.vue';
import StructureMap from './StructureMap.vue';
import UploadState from './UploadState.vue';
import { assignableSpectra } from './ahead.js';
import { loadUpload, loadUploadedCheck, mergeUploaded, saveUploaded, saveUploadedAssignments, splitUploaded } from './api.js';
import { useAssigning } from './assigning.js';
import { formulaOf } from './challenge.js';
import { combine, eachOf, inOrder, loadSpectrum, withinBudget } from './spectra.js';
import { thumbnail } from './structure.js';
import { asksForPeaks, assignedOf, count, isSubmitted, megabytes, nameOf, needsReason, spectraOf } from './uploads.js';
import { withUsers } from './users.js';

const props = defineProps({
    batch: { type: Object, required: true },
    sample: { type: Object, required: true },
    limits: { type: Object, required: true },
});
const emit = defineEmits(['changed', 'back', 'open']);

const fixed = computed(() => isSubmitted(props.sample));
/** The same measurement, or else others of the same compound. */
const known = computed(() => (props.sample.in_dataset.some((k) => k.same) ? props.sample.in_dataset.filter((k) => k.same) : props.sample.in_dataset));
const others = computed(() => props.batch.samples.filter((s) => s.id !== props.sample.id && !isSubmitted(s)));
const around = computed(() => {
    const at = props.batch.samples.findIndex((s) => s.id === props.sample.id);

    return { before: props.batch.samples[at - 1]?.id, after: props.batch.samples[at + 1]?.id };
});

// Changes
const saving = ref(false);
const error = ref(null);
async function run(work) {
    saving.value = true;
    error.value = null;
    try {
        emit('changed', await work());

        return true;
    } catch (e) {
        error.value = e.message;

        return false;
    } finally {
        saving.value = false;
    }
}
const save = (change) => run(() => saveUploaded(props.batch.id, props.sample.id, change));

const renaming = ref(false);
const name = ref('');
const nameField = ref(null);
async function startRenaming() {
    name.value = props.sample.name;
    renaming.value = true;
    await nextTick();
    nameField.value.focus();
}
async function rename() {
    renaming.value = !(await save({ name: name.value }));
}

const drawing = ref(false);
const structure = ref('');
function startDrawing() {
    structure.value = props.sample.structure?.smiles ?? '';
    drawing.value = true;
}
async function useDrawn() {
    drawing.value = !(await save({ structure: structure.value.trim() }));
}

const reason = ref(props.sample.reason);
watch(() => props.sample.verdict, () => (reason.value = props.sample.reason));

function split() {
    if (window.confirm(`Make ${props.sample.experiments.length} samples of this one, each with one experiment?`)) {
        void run(() => splitUploaded(props.batch.id, props.sample.id));
    }
}
function merge({ target }) {
    const other = others.value.find((s) => s.id === target.value);
    target.value = '';
    if (other && window.confirm(`Put the experiments of ${other.name} into ${props.sample.name}?`)) {
        void run(() => mergeUploaded(props.batch.id, props.sample.id, [other.id]));
    }
}

// The check, and what is lit up in structure, plot and spectrum
const assigned = shallowRef(null);
const pointed = shallowRef(null);
const kept = shallowRef(null);
const focus = computed(() => pointed.value ?? (tab.value === 'assign' ? assigning.focus.value : kept.value));
function keep(choice, alone = false) {
    if (tab.value === 'assign') {
        if (choice?.key.startsWith('atom')) {
            assigning.clickAtom(Number(choice.key.slice(5)), alone);
            pointed.value = null; // so that the peak being assigned is lit up, with its new atoms
        }

        return;
    }
    kept.value = choice && choice.key !== kept.value?.key ? choice : null;
}
const signals = computed(() => (assigned.value ? withUsers(assigned.value) : []));
const moved = (_, nucleus) => assigned.value?.check?.samples[0].results.find((r) => r.nucleus === nucleus)?.moved ?? 0;
watch(
    () => `${props.sample.structure?.inchikey} ${props.sample.verdict}`,
    async (wanted, before = '') => {
        // While only the check is new, what the person is assigning stays on the screen.
        if (wanted.split(' ')[0] !== before.split(' ')[0]) {
            kept.value = pointed.value = null;
            assigned.value = null;
        }
        await loadCheck(wanted);
    },
    { immediate: true },
);
async function loadCheck(wanted) {
    if (!props.sample.structure) {
        return;
    }
    const found = await loadUploadedCheck(props.batch.id, props.sample.id).catch((e) => ({ molfile: '', signals: [], check: null, users: [], error: e.message }));
    if (left || wanted !== `${props.sample.structure?.inchikey} ${props.sample.verdict}`) {
        return;
    }
    if (assigned.value && assigning.saving.value) { // the answer may be older than what is being saved
        const stop = watch(assigning.saving, (now) => {
            if (!now) {
                stop();
                void loadCheck(wanted);
            }
        });
    } else {
        assigned.value = found;
    }
}

// The spectra. NMRium's objects have private fields, so Vue must not wrap them.
const prepared = shallowRef(null);
const turn = ref(0);
const message = ref('Loading spectra…');
const missing = ref('');
let left = false;

// Assigning peaks, which needs one spectrum at a time on the screen.
const opened = shallowRef([]); // all spectra of the sample
const alone = shallowRef(null); // the one that is shown alone
const inside = computed(() => [{ id: props.sample.id, spectra: opened.value }]);
const spectra = computed(() => (assigned.value?.molfile ? assignableSpectra(inside.value) : []));
const chosen = ref('check');
const tabs = computed(() => [...(assigned.value?.check ? [['check', 'Quick check']] : []), ...(spectra.value.length && !fixed.value ? [['assign', 'Assign peaks']] : []), ['experiments', 'Experiments'], ['files', 'Files']]);
const tab = computed({ get: () => (tabs.value.some(([key]) => key === chosen.value) ? chosen.value : 'experiments'), set: (key) => (chosen.value = key) });
const assigning = useAssigning({
    compound: props.sample.id,
    me: () => 'you',
    assigned,
    samples: inside,
    spectrum: alone,
    prepared,
    load: () => loadUploadedCheck(props.batch.id, props.sample.id),
    storeIn: (_, sample, edit) => saveUploadedAssignments(props.batch.id, sample, edit),
    onSaved: () => loadUpload(props.batch.id).then((news) => !left && emit('changed', news), () => {}), // for the counts
});
watch(tab, (now, before) => {
    kept.value = pointed.value = null;
    if (now === 'assign') {
        void showOne(spectra.value[0]);
    } else if (before === 'assign') {
        void show();
    }
});
const results = ref(null);
/** The spectra can fill the window, so what the tab shows is brought into view. */
async function openTab(key) {
    tab.value = key;
    await nextTick();
    results.value.scrollIntoView({ block: results.value.offsetHeight > window.innerHeight * 0.8 ? 'start' : 'end' });
}
const startAssigning = () => openTab('assign');
async function showOne(spectrum) {
    const mine = (turn.value += 1);
    alone.value = spectrum;
    prepared.value = null;
    missing.value = '';
    message.value = 'Loading spectrum…';
    const result = await loadSpectrum(spectrum).catch((e) => ({ problem: e.message }));
    if (!left && mine === turn.value) {
        message.value = result.problem ?? 'NMRium cannot show this spectrum.';
        prepared.value = result.state ? combine([result]) : null;
    }
}

async function show() {
    alone.value = null;
    const mine = (turn.value += 1);
    const stale = () => left || mine !== turn.value;
    prepared.value = null;
    missing.value = '';
    message.value = 'Loading spectra…';
    try {
        const all = await spectraOf(props.batch.id, props.sample);
        if (stale()) {
            return;
        }
        opened.value = all;
        const [now, later] = withinBudget(inOrder(all));
        const found = [];
        const closed = later.map((s) => s.label);
        let done = 0;
        await eachOf(now, async (spectrum, index) => {
            if (stale()) {
                return;
            }
            const result = await loadSpectrum(spectrum).catch(() => null);
            if (result?.state) {
                found[index] = result;
            } else {
                closed.push(spectrum.label);
            }
            done += 1;
            if (!stale()) {
                message.value = `Loading spectra… ${done} of ${count(now.length, 'spectrum', 'spectra')}`;
            }
        });
        if (!stale()) {
            missing.value = closed.join(', ');
            message.value = 'NMRium cannot show these spectra.';
            prepared.value = combine(found.filter(Boolean));
        }
    } catch (e) {
        if (!stale()) {
            message.value = e.message;
        }
    }
}
onMounted(show);
watch(() => props.sample.experiments.map((e) => e.name).join('\n'), () => {
    if (chosen.value === 'assign') {
        chosen.value = 'check';
    }
    void show();
}); // after a merge or a split
onBeforeUnmount(() => (left = true));
</script>
