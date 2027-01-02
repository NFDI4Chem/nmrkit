<template>
    <div class="flex min-h-screen flex-col lg:h-screen">
        <header class="flex flex-wrap items-center justify-between gap-x-3 gap-y-2 border-b border-gray-200 bg-white px-4 py-2.5">
            <a href="#" class="flex items-center gap-3" title="Start page">
                <AppLogo />
                <span class="hidden h-6 w-px bg-gray-200 sm:block" aria-hidden="true"></span>
                <h1 class="sr-only text-lg font-bold sm:not-sr-only">{{ engine ? 'Prediction' : 'Dataset browser' }}</h1>
            </a>
            <nav class="order-last flex w-full flex-wrap gap-x-2.5 gap-y-1 text-xs sm:order-none sm:ml-auto sm:w-auto sm:gap-x-4 sm:text-sm font-semibold text-gray-700" aria-label="Pages">
                <a :href="`#${group?.id ?? lastGroup ?? ''}`" class="hover:text-teal-700" :class="{ 'text-teal-700 underline underline-offset-4': !elsewhere }">Compounds</a>
                <HeaderMenu id="contribute" title="Contribute" :pages="CONTRIBUTE" :current="checking ? CHECK : matching ? MATCHES : challenge ? CHALLENGE : uploading ? UPLOAD : issues ? ISSUES : null" />
                <template v-if="settings.prediction || asking">
                    <a :href="`#${PREDICTION}`" class="hover:text-teal-700" :class="{ 'text-teal-700 underline underline-offset-4': predicting }">Prediction</a>
                </template>
                <a v-if="settings.ailsa || asking" :href="`#${AILSA}`" class="hover:text-teal-700" :class="{ 'text-teal-700 underline underline-offset-4': ailsa }">AILSA</a>
                <a v-if="settings.nutmeg || asking" :href="settings.nutmeg" target="_blank" rel="noopener noreferrer" class="hover:text-teal-700" title="Calculates NMR spectra with density functional theory. Opens in a new tab">Nutmeg<span aria-hidden="true" class="ml-0.5 text-gray-400">↗</span></a>
                <HeaderMenu v-if="about.length" id="about" title="About the data" :pages="about" :current="explaining ? METHOD : framed" at-end />
            </nav>
            <AccountMenu v-if="settings.signin" />
        </header>

        <p v-if="error" role="alert" class="border-b border-red-200 bg-red-50 px-4 py-2 text-sm text-red-800">
            {{ error }}
            <button type="button" class="ml-2 font-semibold underline" @click="load">Try again</button>
        </p>

        <PredictionPage v-if="visited" v-show="predicting" :method="`#${METHOD}`" />
        <ArticlePage v-if="explaining" :address="METHOD" :part="explaining.id" />
        <CheckPage v-if="checking" :id="checking.id" :loading="loading" :groups="groups" :answers="shownAnswers" :status="status" :votes="votes" @select="select($event ? `${CHECK}/${$event}` : CHECK)" @assigned="onAssigned" @show-names="showNames = true" />
        <ChallengePage v-if="challenge" :id="challenge.id" :loading="loading" :samples="samples" @select="select(`${CHALLENGE}/${$event}`)" />
        <MatchPage v-if="matching" :id="matching.id" :loading="loading" :samples="samples" :show-names="showNames" @select="select($event ? `${MATCHES}/${$event}` : MATCHES)" @show-names="showNames = true" />
        <AilsaPage v-if="ailsa" :case-id="ailsa.id" :loading="loading" :samples="samples" :answers="shownAnswers" :show-names="showNames" @show-names="showNames = true" />
        <template v-for="{ id, name, version } in frames" :key="id">
            <FramePage v-if="seen.has(id)" v-show="selected === id" :src="`/api/${id}.html`" :title="name" :version="version" />
        </template>
        <UploadPage v-if="uploading" :address="uploading.id" @go="select($event ? `${UPLOAD}/${$event}` : UPLOAD)" />
        <IssuesPage v-if="issues" ref="reports" />
        <p v-if="framed && asking" class="flex-1 bg-white p-10 text-center text-sm text-gray-500" role="status">Loading…</p>
        <div v-show="!elsewhere" class="grid min-h-0 flex-1" :class="folded ? 'lg:grid-cols-[2.75rem_minmax(0,1fr)]' : 'lg:grid-cols-[20rem_minmax(0,1fr)]'">
            <div v-if="folded" class="border-b border-gray-200 bg-white p-1.5 lg:border-b-0 lg:border-r">
                <button ref="unfold" type="button" class="fold" aria-label="Show the list of compounds" title="Show the list of compounds" aria-expanded="false" data-collapse @click="fold(false)">»</button>
            </div>
            <CompoundList
                v-show="!folded"
                ref="list"
                v-model:show-names="showNames"
                :foldable="Boolean(group)"
                @fold="fold(true)"
                class="border-b border-gray-200 lg:border-b-0 lg:border-r"
                :samples="samples"
                :groups="groups"
                :answers="shownAnswers"
                :selected="group?.id"
                :loading="loading"
                :review="review"
                @select="select"
                @around="around = $event"
            />
            <main class="min-w-0 pb-12 lg:overflow-y-auto">
                <CompoundPage
                    v-if="group"
                    :key="group.id"
                    :group="group"
                    :groups="groups"
                    :first="selected"
                    :answers="shownAnswers"
                    :show-names="showNames"
                    :naming="naming"
                    :may-leave="mayLeave"
                    :votes="votes"
                    :around="around"
                    :nutmeg="calculated[group.id] && showNames ? { url: settings.nutmeg, jobs: calculated[group.id] } : null"
                    @select="select"
                    @voted="onVoted"
                    @assigned="onAssigned"
                    @dirty="dirty = $event"
                    @saved="markDescribed"
                />
                <template v-else-if="!loading && !error">
                    <p v-if="emptyText" class="p-4 text-center text-sm text-gray-600" :class="{ 'border-b border-gray-200 bg-white': samples.length }">{{ emptyText }}</p>
                    <StartPage v-if="samples.length" :samples="samples" :groups="groups" :status="status" :statistics="settings.statistics ? '#statistics' : settings.statisticsLink" @narrow="(...choice) => list.narrow(...choice)" @search="list.search()" @draw="list.draw()" />
                </template>
                <PageOutline v-else-if="loading" :compound="Boolean(selected)" />
            </main>
        </div>
        <ReportIssue :page="selected ?? ''" :raised="Boolean(checking || challenge || matching)" @sent="reports?.refresh()" />
    </div>
</template>

<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue';
import AppLogo from '@viewer/components/AppLogo.vue';
import AccountMenu from './AccountMenu.vue';
import AilsaPage from './AilsaPage.vue';
import ArticlePage from './ArticlePage.vue';
import ChallengePage from './ChallengePage.vue';
import CheckPage from './CheckPage.vue';
import CompoundList from './CompoundList.vue';
import CompoundPage from './CompoundPage.vue';
import FramePage from './FramePage.vue';
import HeaderMenu from './HeaderMenu.vue';
import IssuesPage from './IssuesPage.vue';
import MatchPage from './MatchPage.vue';
import PageOutline from './PageOutline.vue';
import PredictionPage from './PredictionPage.vue';
import ReportIssue from './ReportIssue.vue';
import StartPage from './StartPage.vue';
import UploadPage from './UploadPage.vue';
import { account, loadAccount } from './account.js';
import { loadAnswers, loadGroups, loadNutmeg, loadSamples, loadSettings, loadStatus, loadVotes } from './api.js';
import { groupByCompound } from './filters.js';
import { ISSUES } from './issues.js';
import { PROPOSALS } from './reviewing.js';

const PREDICTION = 'prediction'; // its address, beside those of the compounds
const METHOD = 'prediction-method'; // how the prediction works
const CHECK = 'check'; // alone, or before the id of a compound: check/C2345678A
const CHALLENGE = 'challenge'; // alone, or before the id of a sample: challenge/N2345678A
const MATCHES = 'matches'; // alone, or before the id of a sample: matches/N2345678A
const UPLOAD = 'upload'; // alone, or before an upload and what is open of it: upload/<id>/S001
const AILSA = 'ailsa'; // alone, or before a run: ailsa/CASE001

const samples = ref([]);
const links = shallowRef([]);
const answers = shallowRef(null);
const settings = ref({}); // which pages to link
const asking = ref(true); // until the server has said which there are; the header shows all until then, so that it does not grow
const votes = shallowRef({ me: '', votes: {} });
const status = shallowRef({}); // for each compound, its verdict and who assigned its peaks
const review = computed(() => ({ votes: votes.value.votes, status: status.value, nutmeg: calculated.value })); // one object, not a new one for each drawing
const calculated = shallowRef({}); // the compounds that Nutmeg has calculated
const around = shallowRef({}); // the compounds before and after this one in the list
const showNames = ref(localStorage.getItem('hide-names') !== 'yes');
const naming = ref(showNames.value); // while names and structures are on their way
const MOVED = { lookup: METHOD }; // pages that are part of another one now
const idInAddress = () => {
    const id = decodeURIComponent(window.location.hash.slice(1));

    if (MOVED[id]) {
        window.history.replaceState(null, '', `#${MOVED[id]}`);
    }

    return MOVED[id] ?? (id || null);
};
const selected = ref(idInAddress()); // from the start, so that a page opens before the lists are there
const dirty = ref(false);
const loading = ref(true);
const error = ref(null);

const shownAnswers = computed(() => (showNames.value ? answers.value : null));
const groups = computed(() => groupByCompound(links.value, samples.value));
/** The address names a compound, or one of its samples. */
const group = computed(
    () => groups.value.find((g) => g.id === selected.value) ?? groups.value.find((g) => g.samples.some((s) => s.id === selected.value)),
);
const predicting = computed(() => selected.value === PREDICTION);
/** What follows the name of a page in the address; null on another page. */
const pageOf = (name) => (selected.value === name || selected.value?.startsWith(`${name}/`) ? { id: selected.value.slice(name.length + 1) } : null);
const explaining = computed(() => pageOf(METHOD));
const checking = computed(() => pageOf(CHECK));
const challenge = computed(() => pageOf(CHALLENGE));
const matching = computed(() => pageOf(MATCHES));
const ailsa = computed(() => pageOf(AILSA));
const uploading = computed(() => pageOf(UPLOAD));
const issues = computed(() => selected.value === ISSUES);
const reports = ref(null);
/** Pages about the whole dataset, which it holds itself. */
const FRAMES = [
    { id: 'statistics', icon: 'chart', name: 'Statistics', about: 'Compounds, samples and spectra in numbers' },
    { id: 'diversity', icon: 'several', name: 'Diversity', about: 'Which chemistry the dataset covers' },
];
const frames = computed(() => FRAMES.map((page) => ({ ...page, version: settings.value[page.id] })).filter(({ version }) => version));
const about = computed(() => {
    const pages = FRAMES.map((page) => (page.id === 'statistics' && settings.value.statisticsLink ? { ...page, link: settings.value.statisticsLink } : page)).filter(({ id, link }) => asking.value || link || settings.value[id]);
    const method = { id: METHOD, icon: 'spectrum', name: 'nmrXiv prediction', about: 'Article on the prediction engine: methods, experiments, benchmark and limits' };

    return asking.value || settings.value.prediction ? [...pages, method] : pages;
});
const CONTRIBUTE = computed(() => [
    ...(settings.value.uploads ? [{ id: UPLOAD, icon: 'upload', name: 'Upload', about: 'Check your own spectra and publish them in nmrXiv' }] : []),
    { id: CHECK, icon: 'check', name: 'Check', about: 'Confirm structures against their spectra' },
    { id: CHALLENGE, icon: 'structure', name: 'Solve', about: 'Propose structures for unidentified samples' },
    ...(settings.value.matches ? [{ id: MATCHES, icon: 'collection', name: 'Confirm matches', about: 'Review compounds found by comparing peak lists' }] : []),
    ...(settings.value.proposals ? [{ id: `${AILSA}/${PROPOSALS}`, icon: 'several', name: 'Confirm AILSA’s structures', about: 'Review the structures AILSA proposed' }] : []),
    { id: ISSUES, icon: 'flag', name: 'Reported issues', about: 'What people found wrong on these pages' },
]);
const seen = ref(new Set()); // these stay too: they are large
const framed = computed(() => (FRAMES.some(({ id }) => id === selected.value) && (asking.value || settings.value[selected.value]) ? selected.value : null));
watch(framed, (id) => id && seen.value.add(id), { immediate: true });
const elsewhere = computed(() => Boolean(predicting.value || explaining.value || checking.value || matching.value || ailsa.value || challenge.value || uploading.value || framed.value || issues.value));
const engine = computed(() => Boolean(predicting.value || explaining.value)); // these pages are about nmrXiv prediction, not the dataset
watch(engine, (on) => (document.title = on ? 'nmrXiv prediction' : 'NMR dataset browser'), { immediate: true });
const visited = ref(predicting.value); // then the page stays, with the structure drawn on it
const lastGroup = ref(null);
watch(predicting, (now) => (visited.value ||= now));
watch(group, (now) => (lastGroup.value = now?.id ?? lastGroup.value));
/** The list can be folded away beside a compound; without one it is needed to choose. */
const wantsFolded = ref(localStorage.getItem('fold-list') === 'yes');
const folded = computed(() => wantsFolded.value && Boolean(group.value || (loading.value && selected.value)));
const unfold = ref(null);
const list = ref(null);
async function fold(value) {
    wantsFolded.value = value;
    localStorage.setItem('fold-list', value ? 'yes' : 'no');
    await nextTick();
    (value ? unfold.value : list.value)?.focus(); // the button that was clicked is gone
}
const emptyText = computed(() => {
    if (!samples.value.length) {
        return 'There are no standardised samples yet. Build them first, then reload this page.';
    }

    return selected.value ? `There is no compound or sample ${selected.value}.` : '';
});

const mayLeave = () => !dirty.value || window.confirm('Discard the metadata you have not saved?');

async function load() {
    loading.value = true;
    error.value = null;
    void loadNames();
    try {
        [samples.value, links.value, votes.value, status.value] = await Promise.all([loadSamples(), loadGroups(), loadVotes(), loadStatus()]);
    } catch (e) {
        error.value = e.message;
    } finally {
        loading.value = false;
    }
}

function select(id) {
    if (id !== selected.value) {
        window.location.hash = id; // onAddress does the rest, also for the back button
    }
}

function onAddress() {
    const id = idInAddress();
    if (id === selected.value) {
        return;
    }
    if (!mayLeave()) {
        window.history.replaceState(null, '', `#${selected.value ?? ''}`);

        return;
    }
    dirty.value = false;
    selected.value = id;
}

watch(showNames, (shown) => {
    localStorage.setItem('hide-names', shown ? 'no' : 'yes');
    void loadNames();
});

let nutmegAsked = false;
// The compounds are told by their structure, so this waits until names are shown, and for the lists, which matter more.
watch(
    () => Boolean(settings.value.nutmeg && answers.value && showNames.value && !loading.value),
    async (ready) => {
        if (ready && !nutmegAsked) {
            nutmegAsked = true;
            calculated.value = await loadNutmeg().catch(() => ({})); // the page works without it
        }
    },
);

async function loadNames() {
    if (!showNames.value || answers.value) {
        return;
    }
    naming.value = true;
    try {
        answers.value = await loadAnswers();
    } catch (e) {
        error.value = e.message;
    } finally {
        naming.value = false;
    }
}

function onVoted({ id, me, vote }) {
    const { [me]: _, ...others } = votes.value.votes[id] ?? {};
    votes.value = { me, votes: { ...votes.value.votes, [id]: vote ? { ...others, [me]: vote } : others } };
}

function onAssigned({ id, users }) {
    status.value = { ...status.value, [id]: { ...status.value[id], users } };
}

function markDescribed(id) {
    samples.value = samples.value.map((s) => (s.id === id ? { ...s, described: true } : s));
}

function onUnload(event) {
    if (dirty.value) {
        event.preventDefault();
    }
}

/** Which pages there are, and in which version. */
const renew = () =>
    loadSettings().then(
        (found) => {
            if (found.signin && !settings.value.signin) {
                void loadAccount().catch(() => {}); // only for the header
            }
            settings.value = found;
            account.value = { ...account.value, newcomer: Boolean(found.newcomer) };
        },
        () => {}, // the page works without the links
    ).finally(() => (asking.value = false));
let timer = null;

onMounted(() => {
    window.addEventListener('hashchange', onAddress);
    window.addEventListener('beforeunload', onUnload);
    void load();
    void renew();
    timer = setInterval(() => document.hidden || renew(), 60_000);
});
onBeforeUnmount(() => {
    clearInterval(timer);
    window.removeEventListener('hashchange', onAddress);
    window.removeEventListener('beforeunload', onUnload);
});
</script>
