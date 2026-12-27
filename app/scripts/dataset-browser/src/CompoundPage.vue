<template>
    <div class="space-y-4 p-4">
        <div class="flex flex-wrap items-start gap-4 lg:flex-nowrap">
            <StructureMap v-if="compound?.smiles" class="shrink-0" :smiles="compound.smiles" :assigned="assigned" @pick="atom = $event" />
            <div class="min-w-0 flex-1 space-y-2">
                <header>
                    <h2 class="text-xl font-bold [overflow-wrap:anywhere]" :class="{ 'font-mono': !compound?.name }">{{ title }}</h2>
                    <p class="text-sm text-gray-700">
                        {{ [compound?.formula && formatFormula(compound.formula), compound?.cas, group.id].filter(Boolean).join(' · ') }}
                    </p>
                    <p class="text-sm text-gray-500">{{ count(group.samples.length, 'sample') }}{{ samples ? `, ${count(all.length, 'spectrum', 'spectra')}` : '' }}</p>
                    <p v-if="compound?.review" class="text-sm text-amber-800">To check: {{ compound.review }}</p>
                </header>
                <section v-if="all.length" class="space-y-2 rounded-lg border border-gray-200 bg-white p-3" aria-label="Spectra">
                    <button v-if="all.length > 1" type="button" class="chip font-semibold" :class="{ 'chip-on': !active }" :aria-pressed="!active" @click="showAll()">
                        All spectra ({{ all.length }})
                    </button>
                    <ul class="max-h-28 space-y-1.5 overflow-y-auto">
                        <li v-for="sample in samples" :key="sample.id" class="flex flex-wrap items-center gap-1.5">
                            <button
                                type="button"
                                class="mr-1 font-mono text-sm hover:underline"
                                :class="sample.id === current.id ? 'font-bold text-teal-700' : 'text-gray-600'"
                                :aria-pressed="sample.id === current.id"
                                title="Show the details of this sample"
                                @click="choose(sample)"
                            >
                                {{ sample.id }}
                            </button>
                            <button
                                v-for="spectrum in sample.spectra"
                                :key="spectrum.key"
                                type="button"
                                class="chip"
                                :class="{ 'chip-on': spectrum === active, 'opacity-60': spectrum.closed || !spectrum.path }"
                                :aria-pressed="spectrum === active"
                                @click="showOne(sample, spectrum)"
                            >
                                {{ spectrum.title }} <span class="text-xs opacity-80">{{ spectrum.place }}</span>
                            </button>
                            <span v-if="sample.error" class="text-sm text-red-700">{{ sample.error }}</span>
                        </li>
                    </ul>
                </section>
            </div>
        </div>

        <p v-if="error" role="alert" class="text-sm text-red-700">{{ error }}</p>
        <p v-if="!samples" class="text-sm text-gray-500">Opening {{ count(available.length, 'sample') }}…</p>
        <p v-else-if="!available.length" class="text-sm text-gray-600">None of these samples has a standardised copy, so there are no spectra to open.</p>
        <template v-else>
            <p v-for="note in notes" :key="note" class="text-sm text-amber-700">{{ note }}</p>
            <p v-if="waiting.length" class="text-sm text-gray-700">
                {{ count(waiting.length, 'large spectrum', 'large spectra') }} not loaded yet.
                <button type="button" class="font-semibold text-teal-700 underline" @click="showAll(true)">Load {{ waiting.length === 1 ? 'it' : 'them' }} too ({{ megabytes(waiting) }})</button>
            </p>
            <label v-if="active && hasBoth(active.files)" class="flex items-center gap-2 text-sm text-gray-700">
                <input v-model="withRaw" type="checkbox" class="h-4 w-4 accent-teal-600" @change="showOne(current, active)" />
                Also show the raw signal, processed by NMRium
            </label>
            <SpectrumViewer v-if="prepared" :key="turn" :prepared="prepared" :list="!active" :signals="signals" />
            <div v-else class="nmrium-host flex items-center justify-center rounded-lg border border-gray-200 bg-white p-6 text-center text-sm text-gray-600">
                {{ progress || 'There is no spectrum to show.' }}
            </div>

            <div class="grid items-start gap-4 lg:grid-cols-2 2xl:grid-cols-3">
                <div class="min-w-0 space-y-4">
                    <label v-if="samples.length > 1" class="label">
                        Details of sample
                        <select class="field font-mono" :value="current.id" @change="pick">
                            <option v-for="sample in samples" :key="sample.id" :value="sample.id">{{ sample.id }} · {{ collectionName(sample.row.collection) }}</option>
                        </select>
                    </label>
                    <p v-if="others.length" class="text-sm text-gray-700">
                        {{ current.id }} is a mixture. It also holds
                        <template v-for="(other, index) in others" :key="other.id">{{ index ? ', ' : '' }}<a :href="`#${other.id}`" class="text-teal-700 underline">{{ other.name }}</a></template>.
                    </p>
                    <RecordInfo v-if="current.metadata" :id="current.id" :metadata="current.metadata" :size="megabytes([current.bag])" :show-names="showNames" />
                </div>
                <div class="min-w-0 space-y-4">
                    <section v-if="rows.length" class="rounded-lg border border-gray-200 bg-white p-4">
                        <h3 class="text-base font-bold">Spectrum info</h3>
                        <dl class="mt-2">
                            <div v-for="row in rows" :key="row.key" class="flex justify-between gap-4 border-b border-gray-100 py-1.5 text-sm">
                                <dt class="text-gray-500">{{ row.label }}</dt>
                                <dd class="break-all text-right">{{ row.value }}</dd>
                            </div>
                        </dl>
                    </section>
                    <LicenceList :samples="samples" />
                    <BagCheck v-if="current.bag" :key="current.id" :bag="current.bag" :size="megabytes([current.bag])" />
                </div>
                <MetadataForm :id="current.id" :key="current.id" :compound="label" @dirty="setDirty" @saved="$emit('saved', current.id)" />
            </div>
        </template>
    </div>
</template>

<script setup>
import { computed, markRaw, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue';
import { formatFormula } from '@viewer/bag/chem.js';
import { buildSpectrumInfoRows } from '@viewer/bag/spectrumInfo.js';
import BagCheck from './BagCheck.vue';
import LicenceList from './LicenceList.vue';
import MetadataForm from './MetadataForm.vue';
import RecordInfo from './RecordInfo.vue';
import SpectrumViewer from './SpectrumViewer.vue';
import { hasBoth } from './bag.js';
import { collectionName } from './collections.js';
import { unknownName } from './filters.js';
import { combine, eachOf, inOrder, loadSpectrum, openSample, sizeOf, withinBudget } from './spectra.js';
import StructureMap from './StructureMap.vue';
import { loadAssignments } from './api.js';
import { signalsAt } from './assignments.js';

const props = defineProps({
    /** A compound with its samples, from groupByCompound. */
    group: { type: Object, required: true },
    /** The sample whose details to show first. */
    first: { type: String, default: null },
    /** What the compounds are; null while names are hidden. */
    answers: { type: Object, default: null },
    /** Every compound, to name the others in a mixture. */
    groups: { type: Array, default: () => [] },
    mayLeave: { type: Function, required: true },
    showNames: { type: Boolean, default: true },
});
const emit = defineEmits(['dirty', 'saved']);

// NMRium's objects have private fields, so Vue must not wrap them.
const samples = shallowRef(null);
const current = shallowRef(null);
const active = shallowRef(null); // null: all spectra
const prepared = shallowRef(null);
const assigned = shallowRef(null); // null: not loaded
const atom = ref(null); // the atom under the pointer
const waiting = shallowRef([]);
const notes = ref([]);
const progress = ref('');
const withRaw = ref(false);
const turn = ref(0);
const error = ref(null);
let left = false;

const available = computed(() => props.group.samples.filter((s) => !s.missing));
const all = computed(() => samples.value?.flatMap((s) => s.spectra) ?? []);
const compound = computed(() => props.answers?.compounds[props.group.id]);
const label = computed(() => props.answers?.samples[current.value.id] ?? null);
const title = computed(() => {
    if (props.group.unknown) {
        return unknownName(props.group, props.answers);
    }

    return compound.value?.name || props.group.id;
});
const others = computed(() =>
    props.groups
        .filter((g) => g.id !== props.group.id && g.samples.some((s) => s.id === current.value.id))
        .map((g) => ({ id: g.id, name: props.answers?.compounds[g.id]?.name || g.id })),
);
const rows = computed(() => (active.value ? buildSpectrumInfoRows(prepared.value?.state.data.spectra[0] ?? null, active.value.variables) : []));

const signals = computed(() => signalsAt(assigned.value?.signals, atom.value));

const count = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
const megabytes = (things) => {
    const bytes = things.reduce((sum, thing) => sum + sizeOf(thing), 0);

    return bytes < 1e6 ? `${Math.ceil(bytes / 1e3)} kB` : `${Math.round(bytes / 1e6).toLocaleString()} MB`;
};

function start(text) {
    prepared.value = null;
    notes.value = [];
    waiting.value = [];
    progress.value = text;
    turn.value += 1; // a slow earlier spectrum must not replace a later one

    return turn.value;
}

/** Show the spectra of every sample together. Very large ones only when the person asks. */
async function showAll(evenLarge = false) {
    const mine = start('Loading spectra…');
    active.value = null;
    const wanted = inOrder(all.value.filter((s) => s.path && !s.closed));
    const [now, later] = evenLarge ? [wanted, []] : withinBudget(wanted);
    const found = [];
    const problems = [];
    let done = 0;
    await eachOf(now, async (spectrum, index) => {
        if (left || mine !== turn.value) {
            return;
        }
        try {
            const result = await loadSpectrum(spectrum);
            found[index] = result;
            if (!result.state) {
                problems.push(`${spectrum.sample} ${spectrum.place}: ${result.warnings.join(' ') || 'could not be read'}`);
            }
        } catch (e) {
            problems.push(`${spectrum.sample} ${spectrum.place}: ${e.message}`);
        }
        done += 1;
        if (mine === turn.value) {
            progress.value = `Loading spectra… ${done} of ${now.length}`;
        }
    });
    if (left || mine !== turn.value) {
        return;
    }
    const closed = all.value.filter((s) => s.closed || !s.path);
    const doubtful = now.filter((s) => s.doubtful);
    const names = (list) => list.map((s) => `${s.sample} ${s.place}`).join(', ');
    notes.value = [
        ...(closed.length ? [`NMRium cannot open ${names(closed)}.`] : []),
        ...(doubtful.length ? [`The automatic phasing looks wrong, so peaks are unreliable: ${names(doubtful)}.`] : []),
        ...problems,
    ];
    waiting.value = later;
    progress.value = '';
    prepared.value = combine(found.filter((r) => r?.state));
}

async function showOne(sample, spectrum) {
    if (!choose(sample)) {
        return;
    }
    const mine = start(`Loading ${spectrum.title}…`);
    active.value = spectrum;
    if (!spectrum.path) {
        progress.value = 'The files of this spectrum are not in the bag.';
    } else if (spectrum.closed) {
        progress.value = `NMRium cannot open this spectrum. Its files are in the bag, in the folder ${spectrum.place}.`;
    } else {
        try {
            const result = await loadSpectrum(spectrum, withRaw.value);
            if (mine === turn.value) {
                notes.value = [
                    ...(spectrum.doubtful ? ['The automatic phasing of this spectrum looks wrong, so its peaks are unreliable.'] : []),
                    ...result.warnings,
                ];
                progress.value = '';
                prepared.value = result.state ? combine([result]) : null;
            }
        } catch (e) {
            if (mine === turn.value) {
                progress.value = e.message;
            }
        }
    }
}

/** Show the details of a sample, unless there is unsaved metadata the person wants to keep. */
function choose(sample) {
    if (sample.id !== current.value.id) {
        if (!props.mayLeave()) {
            return false;
        }
        setDirty(false);
        current.value = sample;
    }

    return true;
}

function pick(event) {
    if (!choose(samples.value.find((s) => s.id === event.target.value))) {
        event.target.value = current.value.id;
    }
}

const setDirty = (value) => emit('dirty', value);

// The peaks of the atoms tell the structure, so they wait until names are shown.
watch(
    () => Boolean(compound.value?.smiles),
    async (known) => {
        atom.value = null;
        if (known && !assigned.value) {
            assigned.value = await loadAssignments(props.group.id).catch((e) => ({ molfile: '', signals: [], error: e.message }));
        }
    },
    { immediate: true },
);
onMounted(async () => {
    try {
        const opened = [];
        await eachOf(available.value, async (row, index) => {
            if (!left) {
                opened[index] = markRaw(await openSample(row));
            }
        });
        if (left) {
            return;
        }
        current.value = opened.find((s) => s.id === props.first) ?? opened[0] ?? null;
        samples.value = opened;
        if (opened.length) {
            await showAll();
        }
    } catch (e) {
        error.value = e.message;
    }
});
onBeforeUnmount(() => (left = true));
</script>
