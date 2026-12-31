<template>
    <main class="flex-1 overflow-y-auto p-4">
        <div class="mx-auto max-w-3xl space-y-3">
            <div class="flex flex-wrap items-center gap-2">
                <h2 class="mr-auto text-xl font-bold">Reported issues</h2>
                <div class="flex gap-1 rounded-lg bg-gray-100 p-1" role="group" aria-label="Show">
                    <button v-for="[key, name] in [['open', 'Open'], ['done', 'Resolved']]" :key="key" type="button" class="segment" :class="{ 'segment-on': show === key }" :aria-pressed="show === key" @click="show = key">{{ name }} <span class="text-xs font-normal tabular-nums">{{ issues.filter((i) => Boolean(i.done) === (key === 'done')).length }}</span></button>
                </div>
            </div>
            <p v-if="error" role="alert" class="text-sm text-red-700">{{ error }}</p>
            <p v-if="!found && !error" class="text-sm text-gray-600" role="status">Loading…</p>
            <p v-else-if="found && !rows.length" class="rounded-lg border border-dashed border-gray-300 p-8 text-center text-sm text-gray-600">{{ show === 'open' ? 'No open issues' : 'No resolved issues' }}</p>
            <article v-for="issue in rows" :key="issue.id" class="rounded-lg border border-gray-200 bg-white p-3 text-sm">
                <p class="whitespace-pre-wrap [overflow-wrap:anywhere]">{{ issue.text }}</p>
                <div class="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-gray-600">
                    <a :href="`#${issue.page}`" class="font-mono font-semibold text-teal-700 hover:underline">{{ issue.page || 'Start page' }}</a>
                    <span>{{ issue.person }}, {{ when(issue.at) }}</span>
                    <span v-if="issue.done">Resolved by {{ issue.done.by }}, {{ when(issue.done.at) }}</span>
                    <button v-if="!account.newcomer" type="button" class="chip ml-auto" :disabled="saving === issue.id" @click="settle(issue)">{{ issue.done ? 'Reopen' : 'Mark as resolved' }}</button>
                </div>
            </article>
        </div>
    </main>
</template>

<script setup>
/** What people reported with the button on every page. */
import { computed, onMounted, ref, shallowRef } from 'vue';
import { account } from './account.js';
import { loadIssues, settleIssue } from './api.js';
import { listed } from './issues.js';

const found = shallowRef(null);
const show = ref('open');
const saving = ref(null);
const error = ref(null);
const issues = computed(() => (found.value ? listed(found.value) : []));
const rows = computed(() => issues.value.filter((i) => Boolean(i.done) === (show.value === 'done')));
const when = (at) => new Date(at).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });

async function run(work) {
    error.value = null;
    try {
        found.value = await work();
    } catch (e) {
        error.value = e.message;
    }
}
async function settle({ id, person, done }) {
    saving.value = id;
    await run(() => settleIssue(person, id, !done));
    saving.value = null;
}
const refresh = () => run(loadIssues);
onMounted(refresh);
defineExpose({ refresh });
</script>
