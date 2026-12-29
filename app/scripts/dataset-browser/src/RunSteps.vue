<template>
    <div>
        <div class="flex items-center gap-1 px-4 pt-4">
            <h3 class="text-base font-bold">Who said what to whom</h3>
            <InfoTip about="the messages">
                <p>One row for each message or event, in order. The columns are the agents. A filled column means that this agent was working then.</p>
                <p>An arrow runs from the sender to the receiver. A square is an event, such as a result of the structure generator, and a diamond is the proposed structure. The texts are shortened by AILSA.</p>
            </InfoTip>
        </div>
        <div class="flex flex-wrap items-center gap-1 px-4 py-2" role="group" aria-label="Whose messages">
            <button v-for="agent in ['', ...lanes]" :key="agent" type="button" class="chip h-7 !py-0" :class="{ 'chip-on': only === agent }" :aria-pressed="only === agent" @click="only = agent">{{ agent || 'Everyone' }}</button>
        </div>
        <div class="max-h-[36rem] overflow-auto text-sm">
            <div class="sticky top-0 z-10 grid grid-cols-[3rem_10rem_minmax(0,1fr)] gap-x-3 border-b border-gray-200 bg-white px-3 py-1.5" aria-hidden="true">
                <span></span>
                <span class="flex">
                    <span v-for="agent in lanes" :key="agent" class="flex w-8 justify-center text-gray-600" :title="agent"><AgentSign :agent="agent" /></span>
                </span>
                <span class="hidden flex-wrap gap-x-3 text-xs text-gray-600 sm:flex"><span v-for="agent in lanes" :key="agent" class="inline-flex items-center gap-1"><AgentSign :agent="agent" class="!h-3.5 !w-3.5" />{{ agent }}</span></span>
            </div>
            <ol>
                <template v-for="{ step, pause, key } in rows" :key="key">
                    <li v-if="pause" class="border-b border-gray-100 bg-gray-50 px-3 py-1 text-xs font-semibold text-gray-600 sm:pl-[13.75rem]">{{ pause }} without messages</li>
                    <li class="grid grid-cols-[3rem_minmax(0,1fr)] gap-x-3 border-b border-gray-100 px-3 sm:grid-cols-[3rem_10rem_minmax(0,1fr)]">
                        <span class="pt-2 text-right tabular-nums text-gray-500">{{ clock(step.at) }}</span>
                        <span class="relative flex min-h-9 w-40" aria-hidden="true">
                            <span v-for="agent in lanes" :key="agent" class="flex w-8 justify-center"><span v-if="isBusy(agent, step.at)" class="w-1.5 bg-teal-600/25"></span></span>
                            <svg class="absolute left-0 top-2 h-[18px] w-40 overflow-visible" viewBox="0 0 160 18" fill="none" stroke="#111827" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round">
                                <template v-if="arrow(step)">
                                    <path :d="arrow(step).line" />
                                    <circle :cx="x(step.from)" cy="9" r="2.6" fill="#111827" stroke="white" />
                                </template>
                                <path v-else-if="step.kind === 'declare'" :d="`M${x(step.from)},2.5l6.5,6.5l-6.5,6.5l-6.5,-6.5z`" fill="#0f766e" stroke="#0f766e" />
                                <rect v-else :x="x(step.from) - 4.5" y="4.5" width="9" height="9" fill="#111827" stroke="none" />
                            </svg>
                        </span>
                        <span class="col-span-2 pb-2 [overflow-wrap:anywhere] sm:col-span-1 sm:pt-1.5">
                            <b>{{ step.to ? `${step.from} → ${step.to}` : step.from }}</b>
                            <span v-if="!step.to && EVENTS[step.kind]" class="text-gray-600"> · {{ EVENTS[step.kind] }}</span>
                            <span class="block text-gray-700">{{ step.text }}</span>
                        </span>
                    </li>
                </template>
            </ol>
        </div>
    </div>
</template>

<script setup>
/** Who said what to whom in a run, drawn like the messages on AILSA's own page (MIT licence, © 2026 Christoph Steinbeck). */
import { computed, ref } from 'vue';
import AgentSign from './AgentSign.vue';
import InfoTip from './InfoTip.vue';
import { clock, duration, LANES } from './ailsa.js';

const props = defineProps({
    /** [{ at, kind, from, to, text }], from the first to the last. */
    story: { type: Array, required: true },
    /** [{ agent, from, to }], when the agents worked. */
    work: { type: Array, required: true },
    /** How long the run took. */
    seconds: { type: Number, required: true },
});

const PAUSE = 600;
const EVENTS = { start: 'new stage', end: 'end of the run', declare: 'structure proposed', solver: 'result', ranking: 'ranking', gate: 'check' };

const only = ref('');
const lanes = computed(() => LANES.filter((agent) => agent === 'Coordinator' || props.story.some((s) => s.from === agent || s.to === agent)));
const rows = computed(() => {
    const shown = props.story.filter((s) => !only.value || lane(s.from) === only.value || s.to === only.value);

    return shown.map((step, key) => {
        const quiet = key && !only.value ? step.at - shown[key - 1].at : 0;

        return { step, key, pause: quiet > PAUSE ? duration(quiet) : '' };
    });
});

// The LSD engineer runs the structure generator.
const lane = (name) => (lanes.value.includes(name) ? name : name === 'Solver' && lanes.value.includes('LSD engineer') ? 'LSD engineer' : 'Coordinator');
const x = (name) => 16 + 32 * lanes.value.indexOf(lane(name));
const isBusy = (agent, at) => (agent === 'Coordinator' ? at < props.seconds : props.work.some((w) => w.agent === agent && w.from <= at && at < w.to));

function arrow({ from, to }) {
    if (!to || x(from) === x(to)) {
        return null;
    }
    const way = Math.sign(x(to) - x(from));
    const tip = x(to) - way * 5;

    return { line: `M${x(from)},9H${tip}M${tip - way * 5},4.5L${tip},9L${tip - way * 5},13.5` };
}
</script>
