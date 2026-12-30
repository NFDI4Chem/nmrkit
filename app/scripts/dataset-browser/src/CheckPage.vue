<template>
    <main class="flex min-h-0 flex-1 flex-col">
        <div class="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-gray-200 bg-white px-3 py-2 lg:px-4">
            <h2 class="sr-only">Check compounds</h2>
            <GameBar v-if="checks" :checks="checks" />
            <div class="flex w-full min-w-0 items-center gap-2 sm:w-auto sm:flex-1 sm:justify-end">
                <select v-model="queue" class="field !mt-0 !w-auto min-w-0 flex-1 !py-1 sm:flex-none" aria-label="Which compounds">
                    <option v-for="[key, name] in QUEUES" :key="key" :value="key">{{ name }} ({{ queues[key].length.toLocaleString() }})</option>
                </select>
                <select v-model="view" class="field !mt-0 !w-auto min-w-0 flex-1 !py-1 sm:flex-none" aria-label="Verdict">
                    <option v-for="(name, key) in VIEWS" :key="key" :value="key">{{ name }} ({{ (counts[key] ?? 0).toLocaleString() }})</option>
                </select>
            </div>
            <div class="h-1.5 w-full overflow-hidden rounded-full bg-gray-200" role="progressbar" aria-label="Checked in this list" :aria-valuenow="checkedShare" aria-valuemin="0" aria-valuemax="100" :title="`${(queues[queue].length - (counts.open ?? 0)).toLocaleString()} of ${queues[queue].length.toLocaleString()} checked`">
                <div class="h-full rounded-full bg-teal-600 transition-all duration-500" :style="{ width: `${checkedShare}%` }"></div>
            </div>
        </div>

        <p v-if="failed" role="alert" class="p-6 text-sm text-red-700">{{ failed }}</p>
        <p v-else-if="loading || !checks" class="p-6 text-sm text-gray-500">Loading…</p>
        <p v-else-if="!answers" class="p-6 text-sm text-gray-700">Names and structures are hidden. <button type="button" class="font-semibold text-teal-700 underline" @click="$emit('show-names')">Show compound names</button></p>
        <p v-else-if="!group" class="p-10 text-center text-sm text-gray-600">{{ id ? `There is no compound ${id}.` : 'Nothing here.' }}</p>
        <div v-else class="flex min-h-0 flex-1">
            <ol v-show="!deciding" ref="rows" class="hidden w-44 shrink-0 overflow-y-auto border-r border-gray-200 bg-white xl:block" aria-label="Compounds in this list">
                <li v-for="each in nearby" :key="each">
                    <button type="button" class="flex w-full items-center gap-2 border-b border-gray-100 px-2 py-1.5 text-left" :class="each === group.id ? 'bg-teal-50' : 'hover:bg-gray-50'" :aria-current="each === group.id ? 'true' : undefined" :title="answers.compounds[each]?.name" @click="$emit('select', each)">
                        <span class="flex h-16 w-24 shrink-0 items-center justify-center rounded border border-gray-200 bg-white" v-html="thumbnail(answers.compounds[each]?.smiles)"></span>
                        <span class="text-lg font-bold" :class="LOOK[verdict(each)]?.text"><span aria-hidden="true">{{ LOOK[verdict(each)]?.sign }}</span><span class="sr-only">{{ VERDICTS[verdict(each)] ?? 'Not reviewed' }}</span></span>
                    </button>
                </li>
            </ol>
            <div class="flex min-w-0 flex-1 flex-col">
                <div ref="scroller" class="min-h-0 flex-1 lg:overflow-y-auto">
                    <CompoundPage :key="group.id" :group="group" :groups="groups" :answers="answers" :votes="votes" :may-leave="() => true" :checking="{ doubts: status[group.id]?.doubts }" @assigned="$emit('assigned', $event)" />
                </div>
                <div class="sticky bottom-0 z-20 border-t border-gray-200 bg-white px-3 py-2 shadow-[0_-2px_6px_rgb(0_0_0/0.06)] [padding-bottom:max(0.5rem,env(safe-area-inset-bottom))]" role="group" aria-label="Your verdict">
                    <div class="mx-auto flex max-w-3xl flex-wrap items-center gap-x-3 gap-y-0.5 pb-1.5 text-xs text-gray-600" role="status">
                        <span class="tabular-nums">{{ place }}</span>
                        <span v-if="mine">You: <b>{{ VERDICTS[mine.verdict] }}</b><template v-if="isOutdated(mine, inchikey)">, for an earlier structure</template><template v-if="mine.structure">, proposed {{ mine.structure.smiles }}</template></span>
                        <span v-for="other in others" :key="other.person">{{ other.person }}: <b>{{ VERDICTS[other.verdict] }}</b> {{ other.note }}</span>
                        <span v-if="error && !deciding" role="alert" class="text-red-700">{{ error }}</span>
                        <span v-else-if="last" class="ml-auto">Saved: {{ VERDICTS[last.verdict] }} <button type="button" class="font-semibold text-teal-700 underline" @click="$emit('select', last.id)">Change</button></span>
                    </div>
                    <div class="mx-auto grid max-w-3xl grid-cols-[2rem_repeat(3,minmax(0,auto))_2rem] gap-1 sm:grid-cols-[2.75rem_1fr_1fr_1fr_2.75rem] sm:gap-2">
                        <button type="button" class="big text-xl" aria-label="Previous compound" title="Previous (←)" :disabled="!previous" @click="$emit('select', previous)">‹</button>
                        <button v-for="(name, key) in VERDICTS" :key="key" type="button" class="big" :class="[LOOK[key].button, { [LOOK[key].on]: mine?.verdict === key || (key === 'wrong' && deciding) }]" :aria-pressed="mine?.verdict === key" :title="mine?.verdict === key && key !== 'wrong' ? 'Click again to withdraw it' : `${name} (${key[0].toUpperCase()})`" :disabled="saving" @click="choose(key)">
                            <span aria-hidden="true">{{ LOOK[key].sign }}</span> {{ name }}
                        </button>
                        <button type="button" class="big text-xl" aria-label="Next compound" title="Next (→)" :disabled="!next" @click="$emit('select', next)">›</button>
                    </div>
                </div>
            </div>
            <aside v-if="deciding" class="fixed inset-0 z-30 overflow-y-auto bg-white p-4 lg:static lg:w-96 lg:shrink-0 lg:border-l lg:border-gray-200" aria-label="Incorrect">
                <WrongForm :key="group.id" :smiles="answers.compounds[group.id]?.smiles" :samples="group.samples.map((s) => s.id)" :before="mine?.verdict === 'wrong' ? mine : null" :saving="saving" :error="error" @save="save" @close="deciding = false" />
                <button v-if="mine?.verdict === 'wrong'" type="button" class="mt-3 text-sm font-semibold text-gray-600 underline" :disabled="saving" @click="save({ verdict: '' })">Withdraw</button>
            </aside>
        </div>
        <div v-if="party" class="pointer-events-none fixed inset-x-0 top-24 z-40 flex justify-center" role="status">
            <div class="party relative rounded-xl bg-teal-700 px-6 py-3 text-center font-bold text-white shadow-lg">
                {{ party }}
                <i v-for="n in 18" :key="n" :style="{ '--turn': `${n * 20}deg`, background: ['#f59e0b', '#ec4899', '#22c55e', '#3b82f6'][n % 4] }" aria-hidden="true"></i>
            </div>
        </div>
    </main>
</template>

<script setup>
/** One compound after the other, to say whether it belongs to its spectra. */
import { computed, nextTick, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue';
import CompoundPage from './CompoundPage.vue';
import GameBar from './GameBar.vue';
import WrongForm from './WrongForm.vue';
import { openAhead } from './ahead.js';
import { loadChecks, saveCheck } from './api.js';
import { GOAL, QUEUES, VERDICTS, isOutdated, nextOpen, progressOf, queueOf, verdictOn } from './checking.js';
import { thumbnail } from './structure.js';

const props = defineProps({
    /** The compound in the address; empty for the first one of the list. */
    id: { type: String, default: '' },
    loading: { type: Boolean, default: false },
    groups: { type: Array, required: true },
    answers: { type: Object, default: null },
    /** From the server, by compound: { check, worst, doubts }. */
    status: { type: Object, required: true },
    votes: { type: Object, required: true },
});
const emit = defineEmits(['show-names', 'select', 'assigned']);

const VIEWS = { open: 'Not reviewed', ...VERDICTS };
const LOOK = {
    correct: { sign: '✓', text: 'text-green-700', button: 'text-green-800 border-green-600', on: '!bg-green-700 !text-white' },
    wrong: { sign: '✕', text: 'text-red-700', button: 'text-red-800 border-red-600', on: '!bg-red-700 !text-white' },
    unsure: { sign: '?', text: 'text-amber-700', button: 'text-amber-800 border-amber-500', on: '!bg-amber-600 !text-white' },
};
const NEARBY = 30; // rows of the list on each side

const checks = shallowRef(null);
const failed = ref(null);
const queue = ref('all');
const view = ref('open');
const deciding = ref(false); // whether the form for a wrong one is open
const saving = ref(false);
const error = ref(null);
const last = shallowRef(null); // the verdict just saved: { id, verdict }
const party = ref('');
const rows = ref(null);
const scroller = ref(null);

const queues = computed(() => Object.fromEntries(QUEUES.map(([name]) => [name, queueOf(props.groups, props.status, name)])));
const inchikeyOf = (id) => props.answers?.compounds[id]?.inchikey;
const verdict = (id) => (checks.value ? verdictOn(checks.value.checks, checks.value.me, id, inchikeyOf(id)) : 'open');
const counts = computed(() => {
    const found = {};
    for (const id of queues.value[queue.value]) {
        found[verdict(id)] = (found[verdict(id)] ?? 0) + 1;
    }

    return found;
});
const checkedShare = computed(() => {
    const all = queues.value[queue.value].length;

    return all ? Math.round((1 - (counts.value.open ?? 0) / all) * 1000) / 10 : 0;
});

/** The list stays as it was when it was chosen, so that a compound does not vanish while you go back and forth. */
const list = shallowRef([]);
const ready = computed(() => Boolean(!props.loading && checks.value && props.answers));
watch(
    [ready, queue, view],
    ([now], [before] = []) => {
        if (!now) {
            return;
        }
        list.value = queues.value[queue.value].filter((id) => verdict(id) === view.value);
        if (before && list.value.length && !list.value.includes(props.id)) {
            emit('select', list.value[0]); // another list was chosen
        }
    },
    { immediate: true },
);

const byId = computed(() => new Map(props.groups.map((g) => [g.id, g])));
const group = computed(() => byId.value.get(props.id || list.value[0]));
const at = computed(() => list.value.indexOf(group.value?.id));
const previous = computed(() => list.value[at.value - 1]);
const next = computed(() => list.value[at.value + 1]);
const place = computed(() => (at.value < 0 ? 'Not in this list' : `${(at.value + 1).toLocaleString()} of ${list.value.length.toLocaleString()}`));
const nearby = computed(() => list.value.slice(Math.max(0, at.value - NEARBY), Math.max(0, at.value) + NEARBY));
const inchikey = computed(() => inchikeyOf(group.value?.id) ?? '');
const mine = computed(() => checks.value?.checks[group.value?.id]?.[checks.value.me] ?? null);
const others = computed(() =>
    Object.entries(checks.value?.checks[group.value?.id] ?? {})
        .filter(([person]) => person !== checks.value.me)
        .map(([person, check]) => ({ person, ...check })),
);

function choose(key) {
    error.value = null;
    if (key === 'wrong') {
        deciding.value = !deciding.value;
    } else {
        void save({ verdict: mine.value?.verdict === key && !isOutdated(mine.value, inchikey.value) ? '' : key });
    }
}

async function save(check) {
    if (saving.value) {
        return;
    }
    const { id } = group.value;
    const wasOpen = verdict(id) === 'open';
    const before = progressOf(checks.value.checks, checks.value.me);
    saving.value = true;
    error.value = null;
    try {
        const { me, check: saved } = await saveCheck(id, { ...check, inchikey: inchikey.value });
        const { [me]: _, ...rest } = checks.value.checks[id] ?? {};
        checks.value = { me, checks: { ...checks.value.checks, [id]: saved ? { ...rest, [me]: saved } : rest } };
        last.value = saved && { id, verdict: saved.verdict };
        deciding.value = false;
        celebrate(before, progressOf(checks.value.checks, me));
        const following = saved && wasOpen && nextOpen(list.value, id, (each) => verdict(each) === 'open');
        if (following && group.value.id === id) {
            emit('select', following);
        }
    } catch (e) {
        error.value = `Not saved. ${e.message}`;
    } finally {
        saving.value = false;
    }
}

let ending = null;
function celebrate(before, now) {
    const level = now.total > before.total && now.level !== before.level;
    const goal = before.today < GOAL && now.today >= GOAL;
    if (level || goal) {
        party.value = level ? `New level: ${now.level}` : `${GOAL} compounds today. Goal reached!`;
        clearTimeout(ending);
        ending = setTimeout(() => (party.value = ''), 3000);
    }
}

// The next compound opens while the person looks at this one.
let opening = null;
watch(
    () => group.value?.id,
    async (id) => {
        clearTimeout(opening);
        deciding.value = false;
        error.value = null;
        if (!id) {
            return;
        }
        opening = setTimeout(() => {
            const after = byId.value.get(nextOpen(list.value, id, (each) => verdict(each) === 'open'));
            if (after) {
                void openAhead({ id: after.id, rows: after.samples.filter((s) => !s.missing), doubts: props.status[after.id]?.doubts });
            }
        }, 1500);
        await nextTick();
        rows.value?.querySelector('[aria-current]')?.scrollIntoView({ block: 'nearest' });
        scroller.value?.scrollTo(0, 0);
        window.scrollTo(0, 0); // on a phone the whole page scrolls
    },
    { immediate: true },
);

function onKey(event) {
    const typing = event.target.closest?.('input, textarea, select, dialog, [contenteditable]');
    if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey || typing || deciding.value || saving.value || !group.value || !ready.value) {
        return;
    }
    if (document.querySelector('.nmrium-host:hover, dialog[open]')) {
        return; // NMRium has keys of its own
    }
    const key = Object.keys(VERDICTS).find((name) => name[0] === event.key.toLowerCase());
    if (event.key === 'ArrowRight' && next.value) {
        emit('select', next.value);
    } else if (event.key === 'ArrowLeft' && previous.value) {
        emit('select', previous.value);
    } else if (key && !event.repeat) {
        choose(key);
    }
}

onMounted(async () => {
    window.addEventListener('keydown', onKey);
    try {
        checks.value = await loadChecks();
    } catch (e) {
        failed.value = e.message;
    }
});
onBeforeUnmount(() => {
    window.removeEventListener('keydown', onKey);
    clearTimeout(opening);
    clearTimeout(ending);
});
</script>
