<template>
    <div class="space-y-6 p-4 text-sm">
        <section aria-label="Correlations">
            <div class="mb-2 flex flex-wrap items-center gap-2">
                <h3 class="text-base font-bold">Correlations</h3>
                <InfoTip about="the correlations given to the structure generator">
                    <p>Every HMBC and COSY correlation that the agents gave to LSD, the structure generator. HMBC lines name the carbon first, then the atom that bears the proton. Atoms in brackets are ambiguous: one of them is meant.</p>
                    <p>ⁿJ gives the number of bonds between the two atoms in the proposed structure and in the best alternative candidate. HMBC usually shows ²J and ³J, COSY ³J. The comments are the agents’ own.</p>
                </InfoTip>
                <div v-if="removed" class="ml-auto flex gap-1" role="group" aria-label="Which correlations">
                    <button v-for="(label, key) in { all: 'All', used: 'In the final input', removed: 'Removed' }" :key="key" type="button" class="chip h-7 !py-0" :class="{ 'chip-on': which === key }" :aria-pressed="which === key" @click="which = key">{{ label }}</button>
                </div>
            </div>
            <p v-if="!run.constraints.length" class="text-gray-600">No correlation was given to the structure generator in this run.</p>
            <div v-else class="max-h-96 overflow-auto">
                <table class="w-full tabular-nums">
                    <thead class="sticky top-0 bg-white text-xs text-gray-600">
                        <tr>
                            <th scope="col" class="whitespace-nowrap py-1 text-left font-semibold">LSD command</th>
                            <th scope="col" class="whitespace-nowrap py-1 pl-5 text-right font-semibold">Iteration</th>
                            <th v-if="counted" scope="col" class="whitespace-nowrap py-1 pl-5 text-right font-semibold">ⁿJ, proposed</th>
                            <th v-if="compared" scope="col" class="whitespace-nowrap py-1 pl-5 text-right font-semibold">ⁿJ, best alternative</th>
                            <th scope="col" class="w-full py-1 pl-6 text-left font-semibold">Comment</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr v-for="c in shown" :key="c.line" class="border-t border-gray-100" :class="{ 'text-gray-500': c.removed }">
                            <td class="whitespace-nowrap py-1 font-mono text-xs" :class="{ 'line-through': c.removed }">{{ c.line }}</td>
                            <td class="whitespace-nowrap py-1 pl-3 text-right">{{ c.added }}<template v-if="c.removed">, removed in {{ c.removed }}</template></td>
                            <td v-if="counted" class="py-1 pl-3 text-right" :class="{ 'font-bold': c.bonds > 3 }">{{ c.bonds ?? '–' }}</td>
                            <td v-if="compared" class="py-1 pl-3 text-right" :class="{ 'font-bold': c.other > 3 }">{{ c.other ?? '–' }}</td>
                            <td class="min-w-40 py-1 pl-6 [overflow-wrap:anywhere]">{{ c.note }}</td>
                        </tr>
                    </tbody>
                </table>
            </div>
        </section>

        <section aria-label="Other constraints">
            <h3 class="mb-2 text-base font-bold">Other constraints</h3>
            <table class="w-full">
                <tbody>
                    <tr v-for="rule in rules" :key="rule.line" class="border-t border-gray-100 align-top">
                        <td class="min-w-32 max-w-60 py-1 pr-4 font-mono text-xs leading-5 sm:min-w-60">{{ rule.line }}</td>
                        <td class="w-full py-1">{{ rule.means }}<span v-if="rule.basis" class="block text-gray-600 [overflow-wrap:anywhere]">{{ rule.basis }}</span></td>
                    </tr>
                    <tr v-for="a in assumed" :key="a.what" class="border-t border-gray-100 align-top">
                        <td class="py-1 pr-4 text-gray-600">Assumption</td>
                        <td class="py-1">{{ a.what }}<span v-if="a.basis" class="block text-gray-600 [overflow-wrap:anywhere]">{{ a.basis }}</span></td>
                    </tr>
                </tbody>
            </table>
        </section>
        <p class="text-gray-600">The input of each run is under Solver runs.</p>
    </div>
</template>

<script setup>
/** What AILSA gave to the structure generator LSD in a run. */
import { computed, ref } from 'vue';
import InfoTip from './InfoTip.vue';
import { rulesOf } from './ailsa.js';

const props = defineProps({
    /** The details of the run. */
    run: { type: Object, required: true },
});

const which = ref('all');
const removed = computed(() => props.run.constraints.some((c) => c.removed));
const counted = computed(() => props.run.constraints.some((c) => c.bonds !== null));
const compared = computed(() => props.run.constraints.some((c) => c.other !== null));
const shown = computed(() => props.run.constraints.filter((c) => which.value === 'all' || (which.value === 'removed') === Boolean(c.removed)));
const found = computed(() => rulesOf(props.run));
const rules = computed(() => found.value.rules);
const assumed = computed(() => found.value.assumed);
</script>
