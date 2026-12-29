<template>
    <div class="space-y-6 p-4 text-sm">
        <section aria-label="Correlations">
            <div class="mb-2 flex flex-wrap items-center gap-2">
                <h3 class="text-base font-bold">Correlations</h3>
                <InfoTip about="the correlations given to the structure generator">
                    <p>Every HMBC and COSY correlation that the agents gave to LSD, the structure generator. HMBC names the carbon first, then the atom that holds the hydrogen. Atoms in brackets mean one of them.</p>
                    <p>The bonds are counted in AILSA’s answer and in the closest other candidate. HMBC usually spans 2 or 3, COSY 3. The note is the agents’ own.</p>
                </InfoTip>
                <div v-if="removed" class="ml-auto flex gap-1" role="group" aria-label="Which correlations">
                    <button v-for="(label, key) in { all: 'All', used: 'Used in the end', removed: 'Taken out' }" :key="key" type="button" class="chip h-7 !py-0" :class="{ 'chip-on': which === key }" :aria-pressed="which === key" @click="which = key">{{ label }}</button>
                </div>
            </div>
            <p v-if="!run.constraints.length" class="text-gray-600">No correlation was given to the structure generator in this run.</p>
            <div v-else class="max-h-96 overflow-auto">
                <table class="w-full tabular-nums">
                    <thead class="sticky top-0 bg-white text-xs text-gray-600">
                        <tr>
                            <th scope="col" class="whitespace-nowrap py-1 text-left font-semibold">Line for LSD</th>
                            <th scope="col" class="whitespace-nowrap py-1 pl-5 text-right font-semibold">Round</th>
                            <th v-if="counted" scope="col" class="whitespace-nowrap py-1 pl-5 text-right font-semibold">Bonds in the answer</th>
                            <th v-if="compared" scope="col" class="whitespace-nowrap py-1 pl-5 text-right font-semibold">In the closest other</th>
                            <th scope="col" class="w-full py-1 pl-6 text-left font-semibold">Note</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr v-for="c in shown" :key="c.line" class="border-t border-gray-100" :class="{ 'text-gray-500': c.removed }">
                            <td class="whitespace-nowrap py-1 font-mono text-xs" :class="{ 'line-through': c.removed }">{{ c.line }}</td>
                            <td class="whitespace-nowrap py-1 pl-3 text-right">{{ c.added }}<template v-if="c.removed">, out in {{ c.removed }}</template></td>
                            <td v-if="counted" class="py-1 pl-3 text-right" :class="{ 'font-bold': c.bonds > 3 }">{{ c.bonds ?? '–' }}</td>
                            <td v-if="compared" class="py-1 pl-3 text-right" :class="{ 'font-bold': c.other > 3 }">{{ c.other ?? '–' }}</td>
                            <td class="min-w-40 py-1 pl-6 [overflow-wrap:anywhere]">{{ c.note }}</td>
                        </tr>
                    </tbody>
                </table>
            </div>
        </section>

        <section aria-label="Other rules">
            <h3 class="mb-2 text-base font-bold">Other rules</h3>
            <table class="w-full">
                <tbody>
                    <tr v-for="rule in rules" :key="rule.line" class="border-t border-gray-100 align-top">
                        <td class="min-w-32 max-w-60 py-1 pr-4 font-mono text-xs leading-5 sm:min-w-60">{{ rule.line }}</td>
                        <td class="w-full py-1">{{ rule.means }}<span v-if="rule.basis" class="block text-gray-600 [overflow-wrap:anywhere]">{{ rule.basis }}</span></td>
                    </tr>
                    <tr v-for="a in assumed" :key="a.what" class="border-t border-gray-100 align-top">
                        <td class="py-1 pr-4 text-gray-600">Assumed</td>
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
