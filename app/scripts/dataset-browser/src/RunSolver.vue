<template>
    <div class="p-4 text-sm">
        <p v-if="!run.searches.length" class="text-gray-600">The structure generator did not run.</p>
        <template v-else>
            <section aria-label="Runs of the structure generator">
                <div class="mb-1 flex flex-wrap items-center gap-x-2">
                    <h3 class="text-base font-bold">Runs of the structure generator</h3>
                    <InfoTip about="the structure generator">
                        <p>LSD generates every structure consistent with its input. The bars on wide screens have a logarithmic scale. A structure can count more than once if equivalent atoms are permuted.</p>
                        <p>HMBC and COSY are the numbers of correlations in the input. Agents often run it several times in an iteration, to test the effect of one change.</p>
                    </InfoTip>
                    <span class="text-gray-600">{{ summary }}</span>
                </div>
                <div class="relative overflow-x-auto">
                    <table class="w-full tabular-nums">
                        <thead class="text-xs text-gray-600">
                            <tr>
                                <th scope="col" class="py-1 text-left font-semibold">Run</th>
                                <th scope="col" class="py-1 pl-3 text-right font-semibold">Iteration</th>
                                <th scope="col" class="py-1 pl-3 text-right font-semibold">Start</th>
                                <th scope="col" class="py-1 pl-3 text-right font-semibold">HMBC</th>
                                <th scope="col" class="py-1 pl-3 text-right font-semibold">COSY</th>
                                <th scope="col" class="py-1 lg:w-1/2 pl-6 text-left font-semibold">Structures</th>
                                <th scope="col" class="py-1 pl-3 text-right font-semibold">Time</th>
                                <th scope="col" class="py-1 pl-3"><span class="sr-only">Input</span></th>
                            </tr>
                        </thead>
                        <tbody>
                            <template v-for="(s, index) in run.searches" :key="index">
                                <tr class="border-t border-gray-100">
                                    <td class="py-1">{{ index + 1 }}<span v-if="s.name === answer" class="ml-2 whitespace-nowrap rounded bg-green-100 px-1.5 py-0.5 text-xs font-semibold text-green-900">Final result</span></td>
                                    <td class="py-1 pl-3 text-right">{{ s.round ?? '–' }}</td>
                                    <td class="py-1 pl-3 text-right">{{ clock(s.at) }}</td>
                                    <td class="py-1 pl-3 text-right">{{ s.hmbc ?? '–' }}</td>
                                    <td class="py-1 pl-3 text-right">{{ s.cosy ?? '–' }}</td>
                                    <td class="py-1 pl-6"><span class="flex items-center gap-2"><span v-if="s.count" class="hidden h-3.5 shrink-0 rounded-r-sm bg-[#f47230] lg:block" :style="{ width: `${50 * bar(s.count)}%` }"></span><span class="whitespace-nowrap">{{ foundBy(s) }}</span></span></td>
                                    <td class="whitespace-nowrap py-1 pl-3 text-right">{{ s.seconds === null ? '–' : duration(s.seconds) }}</td>
                                    <td class="py-1 pl-3 text-right"><button v-if="s.input.length" type="button" class="whitespace-nowrap font-semibold text-teal-700 hover:underline" :aria-expanded="open === index" @click="open = open === index ? null : index">{{ open === index ? 'Hide input' : 'Input' }}</button></td>
                                </tr>
                                <tr v-if="open === index">
                                    <td colspan="8" class="pb-3">
                                        <p v-if="index" class="py-1 text-xs text-gray-600">Compared with run {{ index }}: added lines are green, removed lines are crossed out.</p>
                                        <div class="max-h-96 overflow-auto rounded-md border border-gray-200 bg-gray-50 py-2 font-mono text-xs leading-5">
                                            <div v-for="(line, n) in inputOf(index)" :key="n" class="whitespace-pre-wrap px-3" :class="{ 'bg-green-100': line.change === '+', 'text-gray-500 line-through': line.change === '-' }">{{ line.text || ' ' }}</div>
                                        </div>
                                    </td>
                                </tr>
                            </template>
                        </tbody>
                    </table>
                </div>
            </section>
        </template>
    </div>
</template>

<script setup>
/** Each run of the structure generator LSD, with its input. */
import { computed, ref } from 'vue';
import InfoTip from './InfoTip.vue';
import { clock, compareInputs, duration, foundBy } from './ailsa.js';

const props = defineProps({
    /** The details of the run. */
    run: { type: Object, required: true },
});

const open = ref(null);
const total = computed(() => props.run.searches.reduce((sum, { seconds }) => sum + seconds, 0));
const most = computed(() => Math.max(...props.run.searches.map((r) => r.count), 10));
const bar = (count) => Math.log10(count + 1) / Math.log10(most.value + 1);
const summary = computed(() => {
    const [runs, rounds] = [props.run.searches.length, new Set(props.run.searches.map((s) => s.round)).size];

    return `${runs} ${runs === 1 ? 'run' : 'runs'}${props.run.searches[0].round ? ` in ${rounds} ${rounds === 1 ? 'iteration' : 'iterations'}` : ''}, ${duration(total.value)} in total`;
});
const answer = computed(() => props.run.answerFrom);
const inputOf = (index) => compareInputs(props.run.searches[index].input, index ? props.run.searches[index - 1].input : null);
</script>
