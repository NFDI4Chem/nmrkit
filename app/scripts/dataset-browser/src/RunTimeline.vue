<template>
    <div class="p-4 text-sm">
        <div class="overflow-x-auto">
            <div class="min-w-[34rem]">
                <div v-for="lane in lanes" :key="lane.name" class="grid grid-cols-[8.5rem_minmax(0,1fr)] items-center gap-2 py-1">
                    <span class="flex items-center gap-1.5"><AgentSign v-if="lane.agent" :agent="lane.name" class="!h-4 !w-4 text-gray-600" />{{ lane.name }}</span>
                    <span class="relative h-6 rounded-sm bg-gray-100">
                        <span v-for="(part, i) in lane.parts" :key="i" class="absolute inset-y-0 min-w-[3px]" :class="part.mark ? 'w-[3px] bg-gray-900' : 'rounded-sm'" :style="{ left: at(part.from), width: part.mark ? undefined : `calc(${at(part.to - part.from)} - 1px)`, background: part.color }" :title="part.title"></span>
                    </span>
                </div>
                <div class="grid grid-cols-[8.5rem_minmax(0,1fr)] gap-2" aria-hidden="true">
                    <span></span>
                    <span class="relative h-5 text-xs tabular-nums text-gray-600"><span v-for="minute in ticks" :key="minute" class="absolute whitespace-nowrap" :class="{ '-translate-x-1/2': minute }" :style="{ left: at(60 * minute) }">{{ minute }}{{ minute ? '' : ' min' }}</span></span>
                </div>
            </div>
        </div>
        <ul class="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-xs text-gray-600">
            <li v-for="stage in named" :key="stage" class="inline-flex items-center gap-1.5"><span class="h-2.5 w-2.5 rounded-sm" :style="{ background: STAGES[stage].color }"></span>{{ STAGES[stage].label }}</li>
        </ul>
        <div v-if="run.story.length" class="mt-6 grid gap-x-8 gap-y-5 xl:grid-cols-2">
            <section v-for="{ name, list } in [{ name: 'Key events', list: events }, { name: 'Phases', list: phases }]" :key="name" :aria-label="name">
                <h3 class="mb-1 text-base font-bold">{{ name }}</h3>
                <ol>
                    <li v-for="(each, i) in list" :key="i" class="grid grid-cols-[3rem_minmax(0,1fr)_auto] gap-3 border-t border-gray-100 py-1">
                        <span class="text-right tabular-nums text-gray-500">{{ clock(each.at) }}</span>
                        <span class="[overflow-wrap:anywhere]">{{ each.text }}</span>
                        <span class="whitespace-nowrap tabular-nums text-gray-600">{{ each.seconds === undefined ? '' : duration(each.seconds) }}</span>
                    </li>
                </ol>
            </section>
        </div>
    </div>
</template>

<script setup>
/** Who worked when in a run: the stages, each agent, and when the structure generator ran. */
import { computed } from 'vue';
import AgentSign from './AgentSign.vue';
import { clock, duration, foundBy, LANES, STAGES, stageName } from './ailsa.js';

const props = defineProps({
    /** The details of the run. */
    run: { type: Object, required: true },
});

const KEY = ['start', 'solver', 'ranking', 'declare', 'end'];

const at = (seconds) => `${(100 * seconds) / props.run.seconds}%`;
const named = computed(() => Object.keys(STAGES).filter((stage) => props.run.stages.some((s) => s.stage === stage)));
const stages = computed(() => {
    let from = 0;

    return props.run.stages.map((s) => {
        const part = { from, to: from + s.seconds, color: STAGES[s.stage].color, title: `${stageName(s)}: ${duration(s.seconds)}` };
        from = part.to;

        return part;
    });
});
const lanes = computed(() => [
    { name: 'Stage', parts: stages.value },
    ...LANES.filter((agent) => props.run.work.some((w) => w.agent === agent)).map((name) => ({
        name,
        agent: true,
        parts: props.run.work.filter((w) => w.agent === name).map(({ from, to }) => ({ from, to, color: '#64748b', title: `${name}: ${clock(from)} to ${clock(to)}, ${duration(to - from)}` })),
    })),
    { name: 'LSD', parts: props.run.searches.map((s, i) => ({ mark: true, from: s.at, title: `Run ${i + 1} of the structure generator at ${clock(s.at)}` })) },
]);
const ticks = computed(() => {
    const minutes = props.run.seconds / 60;
    const step = [1, 2, 5, 10, 20, 30].find((s) => minutes / s <= 10) ?? 60;

    return Array.from({ length: Math.floor(minutes / step) + 1 }, (_, i) => i * step);
});
/** AILSA's record calls the runs it01, it02 and so on. */
function withNumber(event) {
    const index = event.kind === 'solver' ? props.run.searches.findIndex((s) => event.text.startsWith(`${s.name}:`)) : -1;

    return index < 0 ? event : { ...event, text: `Solver run ${index + 1}: ${foundBy(props.run.searches[index])}` };
}
const events = computed(() => props.run.story.filter((s) => KEY.includes(s.kind) && !s.text.startsWith('Phase ')).map(withNumber));
const phases = computed(() => props.run.phases.map(({ at: from, name }, i, all) => ({ at: from, text: name, seconds: (all[i + 1]?.at ?? Math.round(props.run.seconds)) - from })));
</script>
