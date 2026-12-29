<template>
    <main class="flex min-h-0 flex-1 flex-col">
        <div class="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-gray-200 bg-white px-3 py-2 lg:px-4">
            <h2 class="sr-only">Propose structures</h2>
            <div v-if="given" class="flex items-center gap-4 text-sm" role="group" aria-label="Your progress">
                <span class="leading-tight"><b class="tabular-nums">{{ done.today }}/{{ GOAL }}</b><span class="block text-xs text-gray-500">today</span></span>
                <span class="leading-tight" title="Days in a row on which you proposed a structure"><b class="tabular-nums"><span aria-hidden="true">🔥</span> {{ done.streak }}</b><span class="block text-xs text-gray-500">{{ done.streak === 1 ? 'day' : 'days' }}</span></span>
                <span class="leading-tight"><b class="tabular-nums">{{ done.total }}</b><span class="block text-xs text-gray-500">proposed</span></span>
                <InfoTip about="the challenge">
                    <p>The compound of these samples is not identified yet. Draw the structure that explains the spectra.</p>
                    <p>Your proposal is saved. The sample itself stays unidentified.</p>
                    <p>You see the proposals of others after you have given your own.</p>
                    <p v-if="people.length">Proposals so far: {{ people.map(([name, count]) => `${name} ${count}`).join(', ') }}.</p>
                </InfoTip>
            </div>
            <div class="flex w-full min-w-0 items-center gap-2 sm:w-auto sm:flex-1 sm:justify-end">
                <select v-model="queue" class="field !mt-0 !w-auto min-w-0 flex-1 !py-1 sm:flex-none" aria-label="Which samples">
                    <option v-for="[key, name] in QUEUES" :key="key" :value="key">{{ name }} ({{ queues[key].length.toLocaleString() }})</option>
                </select>
                <select v-model="view" class="field !mt-0 !w-auto min-w-0 flex-1 !py-1 sm:flex-none" aria-label="Which proposals">
                    <option v-for="(name, key) in VIEWS" :key="key" :value="key">{{ name }} ({{ counts[key].toLocaleString() }})</option>
                </select>
            </div>
        </div>

        <p v-if="failed" role="alert" class="p-6 text-sm text-red-700">{{ failed }}</p>
        <p v-else-if="!ready" class="p-6 text-sm text-gray-500">Loading…</p>
        <p v-else-if="!sample" class="p-10 text-center text-sm text-gray-600">{{ id ? `${id} is not a sample without a compound.` : 'Nothing here.' }}</p>
        <div v-else class="flex min-h-0 flex-1 flex-col">
            <div ref="scroller" class="min-h-0 flex-1 lg:overflow-y-auto">
                <CompoundPage :key="group.id" :group="group" :may-leave="() => true" :votes="{ me: '', votes: {} }" :checking="{ single: true }">
                    <template #beside>
                        <section class="rounded-lg border border-gray-200 bg-white px-3 py-2 text-sm" aria-label="What is known">
                            <template v-if="sample.formula">
                                <div class="flex items-center gap-1.5">
                                    <b class="text-xl tabular-nums">{{ formatFormula(sample.formula) }}</b>
                                    <InfoTip about="the formula">
                                        <p>Read by a program from the paper's supporting information. The mass printed beside it fits. It can still belong to another compound of the same paper: when we read some of the papers ourselves, about {{ RIGHT[sample.grade] }} of 100 such formulas were right.</p>
                                    </InfoTip>
                                </div>
                                <p class="text-gray-600">Formula from the paper, tentative<template v-if="rings !== null"> · {{ rings }} {{ rings === 1 ? 'degree' : 'degrees' }} of unsaturation</template></p>
                            </template>
                            <p v-else class="font-semibold text-gray-700">No formula known</p>
                            <template v-if="sample.doi">
                                <button v-if="!sawPaper" type="button" class="mt-1 font-semibold text-teal-700 underline" title="Your proposal will note that you have seen the paper" @click="opened = new Set([...opened, group.id])">Hint: show the paper</button>
                                <p v-else class="mt-1 [overflow-wrap:anywhere]">{{ sample.number ? `Compound ${sample.number} of ` : 'From ' }}<a :href="`https://doi.org/${sample.doi}`" class="text-teal-700 underline" target="_blank" rel="noopener noreferrer">{{ sample.doi }}</a></p>
                            </template>
                        </section>
                        <div v-if="wide || drawing" :class="{ 'fixed inset-0 z-30 overflow-y-auto bg-gray-50 p-3': !wide }">
                            <div v-if="!wide" class="mb-2 flex items-center justify-between">
                                <b>{{ sample.formula ? formatFormula(sample.formula) : 'No formula known' }}</b>
                                <button type="button" class="fold" aria-label="Close" @click="drawing = false">✕</button>
                            </div>
                            <SuggestionForm :key="`${group.id} ${mine?.at}`" :formula="sample.formula" :before="mine" :saving="saving" :error="error" @save="save" />
                        </div>
                        <section v-if="mine && (others.length || known.ailsa)" class="space-y-2 rounded-lg border border-gray-200 bg-white p-3 text-sm" aria-label="Proposals of others">
                            <div v-if="known.ailsa" class="flex items-start gap-2">
                                <span class="flex h-16 w-24 shrink-0 items-center justify-center rounded border border-gray-200" v-html="thumbnail(known.ailsa.proposed)"></span>
                                <p class="min-w-0"><b>AILSA</b> (computer-assisted)<span v-if="known.ailsa.inchikey === mine.inchikey" class="block font-semibold text-green-700">Same as yours</span><a :href="`#ailsa/${known.ailsa.case}`" class="block font-semibold text-teal-700 underline">Review its proposal</a></p>
                            </div>
                            <div v-for="other in others" :key="other.person" class="flex items-start gap-2">
                                <span class="flex h-16 w-24 shrink-0 items-center justify-center rounded border border-gray-200" v-html="thumbnail(other.smiles)"></span>
                                <p class="min-w-0 [overflow-wrap:anywhere]"><b>{{ other.person }}</b> {{ SURE[other.sure] }}<span v-if="other.inchikey === mine.inchikey" class="block font-semibold text-green-700">Same as yours</span><span class="block text-gray-600">{{ other.note }}</span></p>
                            </div>
                        </section>
                    </template>
                </CompoundPage>
            </div>
            <div class="sticky bottom-0 z-20 border-t border-gray-200 bg-white px-3 py-2 [padding-bottom:max(0.5rem,env(safe-area-inset-bottom))]">
                <div class="mx-auto flex max-w-3xl flex-wrap items-center gap-2">
                    <button type="button" class="big w-11 shrink-0 text-xl" aria-label="Previous sample" title="Previous (←)" :disabled="!previous" @click="$emit('select', previous)">‹</button>
                    <button v-if="!wide" type="button" class="big flex-1 !border-teal-700 !bg-teal-700 text-white" @click="drawing = true">{{ mine ? 'Change my proposal' : 'Propose a structure' }}</button>
                    <p class="order-first w-full text-center text-xs text-gray-600 lg:order-none lg:w-auto lg:flex-1" role="status">
                        <span class="tabular-nums">{{ place }}</span>
                        <span v-if="saved === group.id" class="ml-2 font-semibold text-green-700">Saved</span>
                        <span v-else-if="!mine && known?.others" class="ml-2">{{ known.others }} {{ known.others === 1 ? 'proposal' : 'proposals' }} by others</span>
                    </p>
                    <button type="button" class="big w-11 shrink-0 text-xl" aria-label="Next sample" title="Next (→)" :disabled="!next" @click="$emit('select', next)">›</button>
                </div>
            </div>
        </div>
    </main>
</template>

<script setup>
/** One sample without a compound after the other, to suggest the molecule that explains its spectra. */
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue';
import { formatFormula } from '@viewer/bag/chem.js';
import CompoundPage from './CompoundPage.vue';
import InfoTip from './InfoTip.vue';
import SuggestionForm from './SuggestionForm.vue';
import { loadChallenge, loadSuggestions, saveSuggestion } from './api.js';
import { GOAL, QUEUES, RIGHT, SURE, VIEWS, asChecks, isIn, queueOf, unsaturation } from './challenge.js';
import { progressOf } from './checking.js';
import { thumbnail } from './structure.js';

const props = defineProps({
    /** The sample in the address; empty for the first one of the list. */
    id: { type: String, default: '' },
    loading: { type: Boolean, default: false },
    /** Rows of standardised/index.csv. */
    samples: { type: Array, required: true },
});
const emit = defineEmits(['select']);

const challenge = shallowRef(null);
const given = shallowRef(null); // from the server: { me, people, samples }
const failed = ref(null);
const queue = ref('formula');
const view = ref('open');
const saving = ref(false);
const error = ref(null);
const saved = ref(null); // the sample just saved
const drawing = ref(false); // on a phone, whether the editor is open
const opened = shallowRef(new Set()); // samples whose paper was shown
const scroller = ref(null);

const screen = window.matchMedia('(min-width: 1024px)');
const wide = ref(screen.matches);
const onScreen = () => (wide.value = screen.matches);

const byId = computed(() => new Map(props.samples.map((s) => [s.id, s])));
const ready = computed(() => Boolean(!props.loading && challenge.value && given.value));
const queues = computed(() => Object.fromEntries(QUEUES.map(([name]) => [name, ready.value ? queueOf(challenge.value, byId.value, name) : []])));
const knownOf = (id) => given.value?.samples[id];
const counts = computed(() => Object.fromEntries(Object.keys(VIEWS).map((name) => [name, queues.value[queue.value].filter((id) => isIn(name, knownOf(id))).length])));

/** The list stays as it was when it was chosen, so that a sample does not vanish once it has a suggestion. */
const list = shallowRef([]);
watch(
    [ready, queue, view],
    ([now], [before] = []) => {
        if (!now) {
            return;
        }
        list.value = queues.value[queue.value].filter((id) => isIn(view.value, knownOf(id)));
        if (before && list.value.length && !list.value.includes(props.id)) {
            emit('select', list.value[0]); // another list was chosen
        }
    },
    { immediate: true },
);

const current = computed(() => props.id || list.value[0]);
const sample = computed(() => challenge.value?.[current.value]);
const group = computed(() => ({ id: current.value, unknown: true, samples: [byId.value.get(current.value)].filter(Boolean) }));
const known = computed(() => knownOf(current.value));
const mine = computed(() => known.value?.mine ?? null);
const others = computed(() => Object.entries(known.value?.theirs ?? {}).map(([person, suggestion]) => ({ person, ...suggestion })));
const sawPaper = computed(() => opened.value.has(current.value) || Boolean(mine.value?.saw_paper));
const rings = computed(() => unsaturation(sample.value.formula));
const at = computed(() => list.value.indexOf(current.value));
const previous = computed(() => list.value[at.value - 1]);
const next = computed(() => list.value[at.value + 1]);
const place = computed(() => (at.value < 0 ? 'Not in this list' : `${(at.value + 1).toLocaleString()} of ${list.value.length.toLocaleString()}`));
const done = computed(() => progressOf(asChecks(given.value.samples, given.value.me), given.value.me));
const people = computed(() => Object.entries(given.value.people).sort((a, b) => b[1] - a[1]));

async function save(suggestion) {
    if (saving.value) {
        return;
    }
    const id = current.value;
    saving.value = true;
    error.value = null;
    try {
        const answer = await saveSuggestion(id, { ...suggestion, saw_paper: sawPaper.value });
        given.value = { me: answer.me, people: answer.people, samples: { ...given.value.samples, [id]: answer.sample } };
        saved.value = answer.sample.mine ? id : null;
        if (current.value === id) {
            drawing.value = false;
        }
    } catch (e) {
        error.value = `Not saved. ${e.message}`;
    } finally {
        saving.value = false;
    }
}

watch(current, () => {
    drawing.value = false;
    error.value = null;
    saved.value = null;
    scroller.value?.scrollTo(0, 0);
    window.scrollTo(0, 0); // on a phone the whole page scrolls
});

function onKey(event) {
    const typing = event.target.closest?.('input, textarea, select, canvas, dialog, [contenteditable]');
    if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey || typing || drawing.value || document.querySelector('.nmrium-host:hover, dialog[open]')) {
        return; // NMRium and the editor have keys of their own
    }
    const to = { ArrowRight: next.value, ArrowLeft: previous.value }[event.key];
    if (to && ready.value) {
        emit('select', to);
    }
}

onMounted(async () => {
    window.addEventListener('keydown', onKey);
    screen.addEventListener('change', onScreen);
    try {
        [challenge.value, given.value] = await Promise.all([loadChallenge(), loadSuggestions()]);
    } catch (e) {
        failed.value = e.message;
    }
});
onBeforeUnmount(() => {
    window.removeEventListener('keydown', onKey);
    screen.removeEventListener('change', onScreen);
});
</script>
