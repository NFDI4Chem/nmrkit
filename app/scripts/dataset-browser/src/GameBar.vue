<template>
    <div class="flex items-center gap-3 text-sm" aria-label="Your progress" role="group">
        <span class="flex items-center gap-1.5" :title="`${done.today} of ${GOAL} compounds today`">
            <svg viewBox="0 0 36 36" class="h-8 w-8 -rotate-90" aria-hidden="true">
                <circle cx="18" cy="18" r="15" fill="none" stroke-width="5" class="stroke-gray-200" />
                <circle v-if="share" cx="18" cy="18" r="15" fill="none" stroke-width="5" stroke-linecap="round" pathLength="100" :stroke-dasharray="`${share} 100`" class="transition-all duration-500" :class="share === 100 ? 'stroke-green-600' : 'stroke-teal-600'" />
            </svg>
            <span class="leading-tight"><b class="tabular-nums">{{ done.today }}/{{ GOAL }}</b><span class="block text-xs text-gray-500">today</span></span>
        </span>
        <span class="leading-tight" title="Days in a row on which you checked something"><b class="tabular-nums"><span aria-hidden="true">🔥</span> {{ done.streak }}</b><span class="block text-xs text-gray-500">{{ done.streak === 1 ? 'day' : 'days' }}</span></span>
        <span class="leading-tight"><b>{{ done.level }}</b><span class="block text-xs tabular-nums text-gray-500">{{ done.next ? `${done.next[1] - done.total} to ${done.next[0]}` : `${done.total} checked` }}</span></span>
        <InfoTip about="your progress">
            <p>Every verdict counts the same, also <b>Uncertain</b>. There is no reward for speed.</p>
            <p>The goal is {{ GOAL }} compounds a day. Levels: {{ LEVELS.map(([name, from]) => `${name} ${from}`).join(', ') }}.</p>
            <p v-if="people.length">Checked so far: {{ people.map((p) => `${p.name} ${p.count}`).join(', ') }}.</p>
        </InfoTip>
    </div>
</template>

<script setup>
/** The daily goal, the days in a row and the level of the person. */
import { computed } from 'vue';
import InfoTip from './InfoTip.vue';
import { GOAL, LEVELS, peopleOf, progressOf } from './checking.js';

const props = defineProps({
    /** From the server: { me, checks }. */
    checks: { type: Object, required: true },
});
const done = computed(() => progressOf(props.checks.checks, props.checks.me));
const people = computed(() => peopleOf(props.checks.checks));
const share = computed(() => Math.min(100, Math.round((done.value.today / GOAL) * 100)));
</script>
