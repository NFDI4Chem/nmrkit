<template>
    <!-- While checking, structure and peaks stand below each other, so that the spectrum has the height of the screen beside them.
         Otherwise structure and spectra stand side by side, and the rest below them. -->
    <div :class="checking ? 'space-y-3 p-3 lg:flex lg:gap-4 lg:space-y-0 lg:p-4' : 'flex flex-col gap-4 p-4 lg:grid lg:grid-cols-[25rem_minmax(0,1fr)]'">
        <div :class="checking ? 'flex flex-col gap-2 lg:w-[25rem] lg:shrink-0' : 'contents'">
            <StructureMap v-if="compound?.smiles" :fill="!checking" :class="checking ? 'order-2 shrink-0' : 'order-2'" :smiles="compound.smiles" :assigned="assigned && { ...assigned, signals }" :focus="focus" :arrows="arrows" :assignable="tab === 'assign' ? assigning.assignable.value : null" @point="pointed = $event" @keep="keep">
                <template v-if="tab === 'correlations'" #default>
                    <CorrelationPanel v-model:filter="filter" v-model:as="as" class="flex-1" v-bind="panel" @point="pointed = $event" @keep="keep" />
                </template>
            </StructureMap>
            <div v-else-if="unnamed" class="order-2 h-72 rounded-lg border border-gray-200 bg-white lg:h-auto" role="status">
                <div class="bar text-sm font-semibold text-gray-700">Structure</div>
                <p class="p-3 text-xs text-gray-600">Loading…</p>
            </div>
            <header :class="{ 'order-1 lg:col-span-2': !checking }">
                <div class="flex items-start gap-2">
                    <h2 class="min-w-0 flex-1 font-bold [overflow-wrap:anywhere]" :class="[checking ? 'text-base leading-snug' : 'text-xl', { 'font-mono': !compound?.name && !group.unknown && !unnamed }]"><span v-if="unnamed" class="inline-block h-5 w-72 max-w-full animate-pulse rounded bg-gray-200 align-middle"><span class="sr-only">{{ title }}</span></span><template v-else>{{ title }}</template></h2>
                    <a v-if="checking" :href="`#${group.id}`" class="shrink-0 pt-1 text-xs font-semibold text-teal-700 hover:underline" title="The page of this compound, with all its spectra">Full page</a>
                    <a v-if="!checking && download" :href="download.href" class="chip flex h-7 shrink-0 items-center gap-1.5 !py-0 hover:border-teal-600" :title="download.title" download><AppIcon name="download" class="text-gray-500" /><span class="max-sm:sr-only">{{ download.label }}</span></a>
                    <VoteButtons v-if="!checking && !group.unknown" :id="group.id" :votes="votes" @voted="$emit('voted', $event)" />
                    <button v-if="!checking" type="button" class="chip h-7 !py-0" aria-label="Previous compound" title="Previous compound in the list" :disabled="!around.previous" @click="$emit('select', around.previous)">‹</button>
                    <button v-if="!checking" type="button" class="chip h-7 !py-0" aria-label="Next compound" title="Next compound in the list" :disabled="!around.next" @click="$emit('select', around.next)">›</button>
                </div>
                <div class="flex flex-wrap items-center gap-x-1.5 text-sm text-gray-600">
                    <span>{{ facts }}</span>
                    <NewBadge :sample="newestOf(group)" />
                    <NutmegLinks v-if="nutmeg" v-bind="nutmeg" :measured="measured" />
                    <InfoTip v-if="compound?.inchikey" about="the compound"><p>InChIKey <span class="font-mono">{{ compound.inchikey }}</span></p></InfoTip>
                </div>
                <div v-if="compound?.stereo" class="flex items-center gap-1.5 text-sm">
                    <span>Stereoisomer <b>{{ compound.stereo }}</b></span>
                    <InfoTip about="the stereoisomer">This is what the source calls it. The structure does not show it.</InfoTip>
                </div>
                <div v-if="compound?.review" class="flex items-center gap-1.5 text-sm font-semibold text-amber-800">
                    Needs review
                    <InfoTip about="what to check">{{ compound.review }}</InfoTip>
                </div>
            </header>
            <ul v-if="checking && reasons.length" class="order-1 max-h-40 space-y-1 overflow-auto rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-950" aria-label="Why to check it">
                <li v-for="{ key, sample, about, text } in reasons" :key="key"><span v-if="samples?.length > 1" class="mr-1 font-mono text-xs">{{ sample }}</span><b v-if="about">{{ about }}</b> {{ text }}</li>
            </ul>
            <slot name="beside" />
            <div v-if="all.length" class="rounded-lg border border-gray-200 bg-white" :class="checking ? 'order-3' : 'order-4 lg:col-span-2'">
                <div class="flex flex-wrap gap-1 px-2 pt-1.5" :class="tab ? 'border-b border-gray-200' : 'pb-1.5'">
                    <button v-for="{ key, name } in tabs" :key="key" type="button" class="tab" :class="{ 'tab-on': tab === key }" :aria-expanded="tab === key" @click="chosen = tab === key ? null : key">
                        {{ name }}
                        <Verdict v-if="key === 'check' && !checking" :verdict="assigned.check.verdict" />
                        <span v-if="tab === key" class="text-xs text-gray-500" aria-hidden="true">▴</span>
                    </button>
                </div>
                <PeakTable v-if="tab === 'peaks'" class="h-64" :signals="signals" :focus="focus" @point="pointed = $event" @keep="keep" />
                <QuickCheck v-else-if="tab === 'check'" :id="group.id" class="h-64" :check="assigned.check" @point="pointed = $event" @keep="keep" />
                <CorrelationPanel v-else-if="tab === 'correlations'" v-model:filter="filter" v-model:as="as" class="h-80" v-bind="panel" @point="pointed = $event" @keep="keep" />
                <AssignPanel v-else-if="tab === 'assign'" class="h-64" :work="assigning" @point="pointed = $event" @choose="show([$event])" />
                <CalculatedPanel
                    v-else-if="tab === 'calculated'"
                    class="md:h-96"
                    :compound="group.id"
                    :found="calculated"
                    :current="calculation"
                    :rows="calculatedList"
                    :measured="solvent ? [solvent] : solvents.map((s) => s.name)"
                    :same-solvent="calculatedIn(signals).length > 0"
                    :focus="focus"
                    @loaded="calculated = $event"
                    @choose="openCalculation = $event"
                    @point="pointed = $event"
                    @keep="keep"
                />
                <SpectrumTable v-else-if="tab === 'spectra'" :samples="listed" :names="names" :shown="shown" :show-names="showNames" @show="show" />
            </div>
        </div>

        <div :class="checking ? 'min-w-0 flex-1 space-y-4 lg:sticky lg:top-4 lg:self-start' : 'contents'">
            <div v-if="error || notes.length || waiting.length || (active && tab !== 'assign' && hasBoth(active.files)) || (checking?.single && single.length > 1)" :class="checking ? 'space-y-4' : 'order-1 space-y-1 lg:col-span-2'">
                <p v-if="error" role="alert" class="text-sm text-red-700">{{ error }}</p>
                <p v-for="note in notes" :key="note" class="text-sm text-amber-700">{{ note }}</p>
                <p v-if="waiting.length" class="text-sm text-gray-700">
                    {{ count(waiting.length, 'large spectrum', 'large spectra') }} not loaded.
                    <button type="button" class="font-semibold text-teal-700 underline" @click="showMany(asked, true)">Load ({{ megabytes(waiting) }})</button>
                </p>
                <div v-if="checking?.single && single.length > 1" class="flex flex-wrap gap-1.5" role="group" aria-label="Spectra">
                    <button v-for="spectrum in single" :key="spectrum.label" type="button" class="chip" :class="{ 'chip-on': shown.has(spectrum) }" :aria-pressed="shown.has(spectrum)" @click="show([spectrum])">{{ spectrum.title }}</button>
                </div>
                <label v-if="active && tab !== 'assign' && hasBoth(active.files)" class="flex items-center gap-2 text-sm text-gray-700">
                    <input v-model="withRaw" type="checkbox" class="h-4 w-4 accent-teal-600" @change="showOne(active)" />
                    Show the raw signal too
                </label>
            </div>
            <SpectraCard :class="place" :prepared="onScreen" :viewer="`${turn} ${complete} ${finished ? openedKey : ''}`" :message="!samples && !error ? `Opening ${count(available.length, 'sample')}…` : progress || 'No spectra to show.'" :signals="focus?.signals" :moved="moved" @pick="tab === 'assign' && assigning.pick($event)" @touch="touched = true">
                <template #tools><SolventBar :solvents="solvents" choosable :chosen="solvent" @choose="chooseSolvent" /></template>
                <p v-if="prepared && (more || progress)" role="status" class="absolute bottom-2 right-2 rounded bg-white/90 px-2 py-1 text-sm text-gray-700 shadow">
                    <button v-if="more" type="button" class="font-semibold text-teal-700 underline" @click="showAll(more)">Show the 2D spectra too</button>
                    <template v-else>{{ progress }}</template>
                </p>
            </SpectraCard>
        </div>

        <div v-if="samples?.length && !checking" class="order-5 space-y-4 empty:hidden lg:col-span-2">
            <details v-if="rows.length" class="rounded-lg border border-gray-200 bg-white px-4 py-3">
                <summary class="cursor-pointer text-base font-bold">Measurement parameters</summary>
                <dl class="mt-2 grid gap-x-8 gap-y-2 text-sm sm:grid-cols-2 xl:grid-cols-4">
                    <div v-for="row in rows" :key="row.key">
                        <dt class="text-xs text-gray-500">{{ row.label }}</dt>
                        <dd class="[overflow-wrap:anywhere]">{{ row.value }}</dd>
                    </div>
                </dl>
            </details>

            <section v-if="detailed" class="rounded-lg border border-gray-200 bg-white" aria-label="Sample details">
                <div class="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-gray-200 px-4 py-3">
                    <h3 class="text-base font-bold">Sample details</h3>
                    <span class="font-mono text-sm">{{ current.id }}</span>
                    <span class="min-w-0 flex-1 text-sm text-gray-600">{{ sampleFacts(current.row) }}</span>
                    <button v-if="samples.length > 1" type="button" class="fold" aria-label="Close the sample details" title="Close" @click="close"><AppIcon name="close" /></button>
                </div>
                <div class="grid divide-y divide-gray-200 lg:grid-cols-2 lg:divide-x lg:divide-y-0">
                    <div class="min-w-0 space-y-4 p-4">
                        <p v-if="others.length" class="text-sm text-gray-700">
                            Mixture with
                            <template v-for="(other, index) in others" :key="other.id">{{ index ? ', ' : '' }}<a :href="`#${other.id}`" class="text-teal-700 underline">{{ other.name }}</a></template>
                        </p>
                        <RecordInfo v-if="current.metadata" :metadata="current.metadata" :known="{ ...label, ...current.row }" :unknown="group.unknown" :show-names="showNames" />
                        <BagCheck v-if="current.bag" :key="current.id" :bag="current.bag" :size="megabytes([current.bag])" />
                    </div>
                    <div class="min-w-0 space-y-4 p-4">
                        <details>
                            <summary class="cursor-pointer text-sm font-bold" title="Saved next to the bag, which stays as it is">Your metadata</summary>
                            <MetadataForm :id="current.id" :key="current.id" class="mt-3" :compound="label" @dirty="setDirty" @saved="$emit('saved', current.id)" />
                        </details>
                        <SampleHistory :id="current.id" :key="current.id" :compound="group.unknown ? '' : group.id" :show-names="showNames" />
                    </div>
                </div>
            </section>
        </div>
    </div>
</template>

<script setup>
import { computed, markRaw, nextTick, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue';
import { assignmentsOf, resultOf, samplesOf } from './ahead.js';
import { firstToCheck } from './checking.js';
import { formatFormula } from '@viewer/bag/chem.js';
import { buildSpectrumInfoRows } from '@viewer/bag/spectrumInfo.js';
import AppIcon from './AppIcon.vue';
import AssignPanel from './AssignPanel.vue';
import BagCheck from './BagCheck.vue';
import CalculatedPanel from './CalculatedPanel.vue';
import CorrelationPanel from './CorrelationPanel.vue';
import InfoTip from './InfoTip.vue';
import MetadataForm from './MetadataForm.vue';
import PeakTable from './PeakTable.vue';
import QuickCheck from './QuickCheck.vue';
import RecordInfo from './RecordInfo.vue';
import SampleHistory from './SampleHistory.vue';
import SolventBar from './SolventBar.vue';
import SpectraCard from './SpectraCard.vue';
import SpectrumTable from './SpectrumTable.vue';
import Verdict from './Verdict.vue';
import VoteButtons from './VoteButtons.vue';
import { peakRows } from './assignments.js';
import { besideMeasured, calculatedRows } from './calculations.js';
import { arrowsOf, chosen as chosenOf, correlate, hasCorrelations, peaksOf } from './correlations.js';
import { hasBoth } from './bag.js';
import { newestOf, unknownName } from './filters.js';
import { canJoin, combine, eachOf, inOrder, isotopes, loadSpectrum, sampleFacts, sizeOf, withinBudget } from './spectra.js';
import { inSolvent, solventOf, solventsOf } from './solvents.js';
import { useAssigning } from './assigning.js';
import { withUsers } from './users.js';
import NewBadge from './NewBadge.vue';
import NutmegLinks from './NutmegLinks.vue';
import StructureMap from './StructureMap.vue';
import { loadCalculations } from './api.js';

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
    /** From the server: { me, votes }. */
    votes: { type: Object, required: true },
    /** The compounds before and after this one in the list: { previous, next }. */
    around: { type: Object, default: () => ({}) },
    /** What Nutmeg calculated of this compound: { url, jobs }. */
    nutmeg: { type: Object, default: null },
    /** While names and structures are on their way. Their places stay free. */
    naming: { type: Boolean, default: false },
    showNames: { type: Boolean, default: true },
    /** On the page for checking compounds: { doubts }, what somebody found wrong with the samples. Then only what helps to decide is shown.
     * With `single`, one spectrum at a time, as for samples without a compound. */
    checking: { type: Object, default: null },
});
const emit = defineEmits(['dirty', 'saved', 'select', 'voted', 'assigned']);

// NMRium's objects have private fields, so Vue must not wrap them.
const samples = shallowRef(null);
const current = shallowRef(null);
/** Whether the person chose one sample. Its details stand below then; they always do if there is only one. */
const picked = ref(false);
const detailed = computed(() => picked.value || samples.value.length === 1);
const unnamed = computed(() => props.naming && !props.checking && !props.group.unknown);
/** Beside the structure, if there is one. */
const place = computed(() => (props.checking ? '' : ['order-3 min-w-0', compound.value?.smiles || unnamed.value ? '' : 'lg:col-span-2']));
const shown = shallowRef(new Set()); // the spectra on the screen, or on their way there
const active = computed(() => (shown.value.size === 1 ? [...shown.value][0] : null));
const asked = shallowRef([]); // what the person chose, also what is too large to load at once
const prepared = shallowRef(null);
const assigned = shallowRef(null); // null: not loaded
const merged = computed(() => (assigned.value ? withUsers(assigned.value) : [])); // the signals from all origins
const tabs = computed(() => [
    { key: 'spectra', name: 'Samples' },
    ...(merged.value.length ? [{ key: 'peaks', name: 'Peaks' }] : []),
    ...(merged.value.length && hasCorrelations(all.value) ? [{ key: 'correlations', name: 'Correlations' }] : []),
    ...(assigned.value?.check ? [{ key: 'check', name: 'Quick check' }] : []),
    ...(calculated.value && (calculated.value.connected || calculated.value.calculations.length) ? [{ key: 'calculated', name: 'Calculated' }] : []),
    ...(assigning.spectra.value.length ? [{ key: 'assign', name: 'Assign' }] : []),
]);
const chosen = ref(props.checking ? 'assign' : null); // folded at first, so that the spectra are in view
const tab = computed(() => tabs.value.find(({ key }) => key === chosen.value)?.key ?? null);
const solvent = ref(null); // null: all of them
const solvents = computed(() => solventsOf(samples.value ?? []));
/** The solvents of all samples, as the table of samples writes them. */
const measured = computed(() => new Set(props.group.samples.flatMap((s) => String(s.solvent ?? '').split(';')).filter(Boolean).map(solventOf)));
const listed = computed(() => inSolvent(samples.value ?? [], solvent.value));
const signals = computed(() => {
    const ids = new Set(listed.value.map((s) => s.id));

    return merged.value.filter((s) => ids.has(s.sample));
});
const moved = (sample, nucleus) => assigned.value?.check?.samples.find((s) => s.sample === sample)?.results.find((r) => r.nucleus === nucleus)?.moved ?? 0;
// What is lit up in the structure, the peak table and the spectrum: { atoms, signals }. The
// pointer goes before what a click has kept.
const pointed = shallowRef(null);
const kept = shallowRef(null);
const focus = computed(() => pointed.value ?? (tab.value === 'assign' ? assigning.focus.value : kept.value));
// What Nutmeg calculated: while its tab is open, its spectra stand beside the measured ones.
const calculated = shallowRef(null); // null: not loaded
const openCalculation = ref(null);
const keyOfCalculation = (c) => `${c.solvent}-${c.method}`;
const calculation = computed(() => {
    const all = calculated.value?.calculations ?? [];

    return all.find((c) => keyOfCalculation(c) === openCalculation.value) ?? all[0] ?? null;
});
const openedKey = computed(() => (calculation.value ? keyOfCalculation(calculation.value) : ''));
const finished = computed(() => tab.value === 'calculated' && calculation.value?.status === 'complete');
const calculatedSolvent = computed(() => calculated.value?.solvents[calculation.value?.solvent]);
const calculatedIn = (list) => {
    const ids = new Set(all.value.filter((s) => s.solvent === calculatedSolvent.value).map((s) => s.sample));

    return list.filter((s) => ids.has(s.sample));
};
const calculatedList = computed(() => {
    if (!finished.value) {
        return [];
    }
    const alike = calculatedIn(signals.value);

    return calculatedRows(calculation.value, alike.length ? alike : signals.value);
});
const onScreen = computed(() => (finished.value ? besideMeasured(calculation.value, calculatedSolvent.value, prepared.value) : prepared.value));
const filter = ref('all');
const as = ref('list');
const correlations = computed(() => {
    const peaks = tab.value === 'correlations' ? peaksOf(listed.value) : [];

    return { picked: peaks.length > 0, found: correlate(peaks, signals.value, assigned.value?.molfile ?? '') };
});
const panel = computed(() => ({ ...correlations.value, rows: peakRows(signals.value), focus: focus.value }));
const arrows = computed(() => (tab.value === 'correlations' ? arrowsOf(chosenOf(correlations.value.found, filter.value), focus.value) : []));
const waiting = shallowRef([]);
const notes = ref([]);
const progress = ref('');
const withRaw = ref(false);
const turn = ref(0);
const complete = ref(true); // false while the 2D spectra are still coming
const touched = ref(false); // whether the person has begun to look around in the spectra
const more = shallowRef(null); // all spectra, when only the 1D ones are on screen
const error = ref(null);
let left = false;
const assigning = useAssigning({
    compound: props.group.id,
    me: () => props.votes.me,
    assigned,
    samples: listed,
    spectrum: active,
    prepared,
    onSaved: (users) => emit('assigned', { id: props.group.id, users }),
});
// One spectrum at a time, so that it is clear which peak is meant.
watch(tab, (now) => {
    kept.value = null;
    if (now === 'assign' && !assigning.spectra.value.includes(active.value)) {
        show([props.checking ? firstToCheck(assigning.spectra.value, assigned.value.check, props.checking.doubts) : assigning.spectra.value[0]]);
    }
});

const available = computed(() => props.group.samples.filter((s) => !s.missing));
const all = computed(() => samples.value?.flatMap((s) => s.spectra) ?? []);
const single = computed(() => inOrder(all.value.filter((s) => s.path)));
const compound = computed(() => props.answers?.compounds[props.group.id]);
const label = computed(() => props.answers?.samples[current.value.id] ?? null);
const title = computed(() => {
    if (props.group.unknown) {
        return unknownName(props.group, props.answers);
    }

    return compound.value?.name || props.group.id;
});
/** Why the compound has to be checked. */
const reasons = computed(() => [
    ...(props.checking?.doubts ?? []).map(({ sample, looks, suggestion }, index) => ({ key: index, sample, about: '', text: [looks, suggestion].filter(Boolean).map((t) => `${t[0].toUpperCase()}${t.slice(1)}.`).join(' ') })),
    ...(assigned.value?.check?.samples ?? []).flatMap(({ sample, results }) =>
        results
            .filter(({ verdict }) => verdict === 'look at it' || verdict === 'does not fit')
            .map((r) => ({ key: `${sample} ${r.nucleus}`, sample, about: isotopes(r.nucleus), text: `${r.reason}${r.mean_deviation === null ? '' : `, mean deviation ${r.mean_deviation} ppm`}` })),
    ),
]);
const facts = computed(() => {
    const { formula, cas, name } = compound.value ?? {};
    const samplesOf = count(props.group.samples.length, 'sample') + (samples.value ? `, ${count(all.value.length, 'spectrum', 'spectra')}` : '');

    // The id is the title already when there is no name.
    return [formula && formatFormula(formula), cas, (name || props.group.unknown) && props.group.id, samplesOf].filter(Boolean).join(' · ');
});
/** The samples that their source calls something else, which can be another stereoisomer. */
const names = computed(() => {
    const found = props.group.samples.map((s) => [s.id, props.answers?.samples[s.id]?.compound_name]);

    return new Set(found.map(([, name]) => name)).size > 1 ? Object.fromEntries(found) : {};
});
const others = computed(() =>
    props.groups
        .filter((g) => g.id !== props.group.id && g.samples.some((s) => s.id === current.value.id))
        .map((g) => ({ id: g.id, name: props.answers?.compounds[g.id]?.name || g.id })),
);
const rows = computed(() => (active.value ? buildSpectrumInfoRows(prepared.value?.state.data.spectra[0] ?? null, active.value.variables) : []));

/** Click once to keep something lit up, and again to let it go. */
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
    more.value = null;
    touched.value = false;
    complete.value = true;
    turn.value += 1; // a slow earlier spectrum must not replace a later one

    return turn.value;
}

/** Show what the person clicked in the table. The details below follow the sample. */
function show(spectra) {
    const owners = new Set(spectra.map((s) => s.sample));
    if (owners.size === 1 && !choose(samples.value.find((s) => owners.has(s.id)))) {
        return;
    }
    picked.value = owners.size === 1;
    void (spectra.length === 1 ? showOne(spectra[0]) : showMany(spectra));
}

function chooseSolvent(name) {
    const wanted = inSolvent(samples.value, name);
    if (!wanted.some((s) => s.id === current.value.id) && !choose(samples.value.find((s) => s.id === wanted[0].id))) {
        return;
    }
    solvent.value = name;
    kept.value = null;
    void showMany(wanted.flatMap((s) => s.spectra));
}

function showAll(everything) {
    more.value = null;
    complete.value = true;
    prepared.value = everything;
}

/** Show several spectra together, the 1D ones as soon as they are there. Very large ones only when the person asks. */
async function showMany(spectra, evenLarge = false) {
    const mine = start('Loading spectra…');
    asked.value = spectra;
    const wanted = inOrder(spectra.filter(canJoin));
    const [now, later] = evenLarge ? [wanted, []] : withinBudget(wanted);
    shown.value = new Set(now);
    const found = [];
    const problems = [];
    let done = 0;
    const flat = now.filter((spectrum) => !spectrum.nuclei.includes('-')).length; // these come first
    let flatLeft = flat;
    await eachOf(now, async (spectrum, index) => {
        if (left || mine !== turn.value) {
            return;
        }
        try {
            const result = await loadSpectrum(spectrum);
            found[index] = result;
            if (!result.state) {
                problems.push(`${spectrum.sample} ${spectrum.label}: ${result.warnings.join(' ') || 'could not be read'}`);
            }
        } catch (e) {
            problems.push(`${spectrum.sample} ${spectrum.label}: ${e.message}`);
        }
        done += 1;
        if (mine === turn.value) {
            progress.value = `Loading spectra… ${done} of ${now.length}`;
            flatLeft -= index < flat ? 1 : 0;
            if (index < flat && !flatLeft && done < now.length) {
                complete.value = false;
                prepared.value = combine(found.slice(0, flat).filter((r) => r?.state));
            }
        }
    });
    if (left || mine !== turn.value) {
        return;
    }
    const closed = spectra.filter((s) => s.closed || !s.path);
    const unsplit = spectra.filter((s) => s.path && s.unsplit);
    const doubtful = now.filter((s) => s.doubtful);
    const unknownAxis = now.filter((s) => s.unknownAxis);
    const names = (list) => list.map((s) => `${s.sample} ${s.label}`).join(', ');
    notes.value = [
        ...(closed.length ? [`NMRium cannot open ${names(closed)}.`] : []),
        ...(unsplit.length ? [`Not shown, because it is a combined measurement (NOAH): ${names(unsplit)}.`] : []),
        ...(doubtful.length ? [`Phasing looks wrong, peaks are unreliable: ${names(doubtful)}.`] : []),
        ...(unknownAxis.length ? [`The second axis may be wrong: ${names(unknownAxis)}.`] : []),
        ...problems,
    ];
    waiting.value = later;
    progress.value = '';
    const everything = combine(found.filter((r) => r?.state));
    if (touched.value) {
        more.value = everything; // NMRium would start anew, and lose the place they are at
    } else {
        showAll(everything);
    }
}

async function showOne(spectrum) {
    const mine = start(`Loading ${spectrum.title}…`);
    shown.value = new Set([spectrum]);
    if (!spectrum.path) {
        progress.value = 'The files of this spectrum are not in the bag.';
    } else if (spectrum.closed) {
        progress.value = `NMRium cannot open this spectrum. Its files are in the bag, in the folder ${props.showNames ? spectrum.place : spectrum.label}.`;
    } else {
        try {
            const result = await (withRaw.value ? loadSpectrum(spectrum, true) : resultOf(spectrum));
            if (mine === turn.value) {
                notes.value = [
                    ...(spectrum.unsplit ? ['This is a combined measurement (NOAH), so it shows no usable peaks.'] : []),
                    ...(spectrum.doubtful ? ['Phasing looks wrong, peaks are unreliable.'] : []),
                    ...(spectrum.unknownAxis ? ['The second axis may be wrong.'] : []),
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

function close() {
    if (props.mayLeave()) {
        setDirty(false);
        picked.value = false;
    }
}

/** The chosen sample, or all that are listed. */
const download = computed(() => {
    const wanted = (picked.value ? [current.value] : listed.value).filter((s) => s?.bag);
    if (!wanted.length) {
        return null;
    }
    const size = megabytes(wanted.map((s) => s.bag));
    if (wanted.length === 1) {
        return { href: `/api/samples/${wanted[0].id}/bag.zip`, label: `Download ${wanted[0].id} (${size})`, title: 'The BagIt archive of this sample' };
    }

    return { href: `/api/compounds/${props.group.id}/bags.zip?${wanted.map((s) => `sample=${s.id}`).join('&')}`, label: `Download ${wanted.length} samples (${size})`, title: `The BagIt archives of ${solvent.value ? `the samples in ${solvent.value}` : 'all samples'} in one zip file. Choose a sample below to download it alone.` };
});

const setDirty = (value) => emit('dirty', value);

let reading = null; // the assignments on their way
// The peaks of the atoms tell the structure, so they wait until names are shown.
watch(
    () => Boolean(compound.value?.smiles),
    async (known) => {
        kept.value = null;
        if (known && !calculated.value && !props.checking) {
            loadCalculations(props.group.id).then(
                (found) => (calculated.value = found),
                () => {}, // the page works without them
            );
        }
        if (known && !assigned.value) {
            reading = assignmentsOf(props.group.id).catch((e) => ({ molfile: '', signals: [], check: null, error: e.message }));
            assigned.value = await reading;
        }
    },
    { immediate: true },
);
onMounted(async () => {
    try {
        const opened = (await samplesOf(props.group.id, available.value)).map((sample) => markRaw(sample));
        if (left) {
            return;
        }
        current.value = opened.find((s) => s.id === props.first) ?? opened[0] ?? null;
        samples.value = opened;
        picked.value = opened.some((s) => s.id === props.first);
        if (props.checking) {
            await reading;
            await nextTick();
            if (tab.value === 'assign') {
                return; // it shows one spectrum at a time
            }
        }
        if (props.checking?.single && single.value.length) {
            show([single.value.find(canJoin) ?? single.value[0]]);
        } else if (opened.length && !left) {
            await showMany(all.value);
        }
    } catch (e) {
        error.value = e.message;
    }
});
onBeforeUnmount(() => (left = true));
</script>
