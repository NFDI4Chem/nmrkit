<template>
    <section class="overflow-auto p-3 text-sm" aria-label="Quick check">
        <div class="mb-3 flex flex-wrap items-center gap-x-3 gap-y-2">
            <p class="text-base font-semibold">{{ SUMMARY[check.verdict] }}</p>
            <InfoTip about="the quick check">
                <p>A program compares the observed 1D signals with predicted shifts. It flags possible errors. It does not prove a structure.</p>
                <p>In each plot, the upper lines are the observed peaks and the lower lines the predicted shifts. A line between them joins a peak to its signal: the more it slants, the larger the deviation.</p>
                <p v-if="check.method">The shifts are predicted by our HOSE code table and CSP5<template v-if="check.method.table">, without the measured shifts of this compound</template>. The score runs from 1 to 10. An atom matches when its deviation is usual for such a prediction.</p>
                <p v-if="check.method">The score starts at 10. It loses 0.5 per ppm of mean deviation (¹H: 5 per ppm), and up to 10 for the share of atoms without a signal, or up to 5 for borderline ones. It counts less where the prediction is uncertain. The verdict goes by the share of signals found and of peaks unexplained. The scores are not those of nmrXiv.</p>
            </InfoTip>
            <ul class="flex flex-wrap gap-x-3 gap-y-1 text-xs text-gray-700" aria-label="Colours">
                <li v-for="{ name, color, dashed } in KEY" :key="name" class="flex items-center gap-1"><svg class="h-3 w-1" aria-hidden="true"><line x1="2" x2="2" y1="0" y2="12" stroke-width="2.5" :stroke="color" :stroke-dasharray="dashed ? '3 2' : undefined" /></svg>{{ name }}</li>
            </ul>
            <a v-if="id" :href="`/api/compounds/${id}/quickcheck.html`" class="ml-auto text-xs font-semibold text-teal-700 hover:underline" target="_blank" rel="noopener">Full report ↗</a>
        </div>
        <div class="space-y-2">
            <div v-for="sample in samples" :key="sample.sample" :class="{ 'rounded-lg border border-gray-200': samples.length > 1 }">
                <button v-if="samples.length > 1" type="button" class="flex w-full flex-wrap items-center gap-x-3 gap-y-1 rounded-lg px-3 py-2 text-left hover:bg-gray-50" :aria-expanded="isOpen(sample)" @click="toggle(sample)">
                    <AppIcon name="down" class="text-gray-500 transition-transform" :class="{ '-rotate-90': !isOpen(sample) }" />
                    <span class="font-mono text-xs font-semibold">{{ sample.sample }}</span>
                    <Verdict :verdict="sample.verdict" />
                    <span class="flex flex-wrap gap-x-4 text-xs tabular-nums text-gray-600">
                        <span v-for="r in sample.results.filter((r) => r.expected)" :key="r.nucleus"><b>{{ isotopes(r.nucleus) }}</b> {{ r.found }} of {{ r.expected }} signals<template v-if="r.mean_deviation !== null">, {{ r.mean_deviation }} ppm</template></span>
                        <span v-if="!sample.results.length">No comparable data</span>
                        <span v-if="isDoubtful(sample)" class="font-semibold text-amber-800">Authors' assignments: check</span>
                    </span>
                </button>
                <div v-if="samples.length === 1 || isOpen(sample)" :class="{ 'px-3 pb-3': samples.length > 1 }">
                    <p v-for="note in sample.notes" :key="note" class="mb-2 text-xs text-gray-600">{{ note }}</p>
                    <p v-if="!sample.results.length && !sample.notes.length" class="text-xs text-gray-600">No comparable data</p>
                    <div class="grid gap-3 [grid-template-columns:repeat(auto-fit,minmax(min(100%,20rem),1fr))]">
                        <CheckResult v-for="result in sample.results" :key="result.nucleus" :sample="sample.sample" :result="result" :signals="signalsOf(sample, result)" @point="$emit('point', $event)" @keep="$emit('keep', $event)" />
                    </div>
                    <CheckAtoms v-if="matchesOf(sample).length" class="mt-3" :structure="structure" :signals="matchesOf(sample)" :focus="focus" @point="$emit('point', $event)" @keep="$emit('keep', $event)" />
                    <AuthorCheck v-if="sample.authors" class="mt-3" :check="sample.authors" :sample="sample.sample" @point="$emit('point', $event)" @keep="$emit('keep', $event)" />
                </div>
            </div>
        </div>
    </section>
</template>

<script setup>
import { computed, ref } from 'vue';
import AppIcon from './AppIcon.vue';
import AuthorCheck from './AuthorCheck.vue';
import CheckAtoms from './CheckAtoms.vue';
import CheckResult from './CheckResult.vue';
import InfoTip from './InfoTip.vue';
import Verdict from './Verdict.vue';
import { isDoubtful, worstFirst } from './checkPlot.js';
import { COLORS } from './origins.js';
import { isotopes } from './spectra.js';

const props = defineProps({
    /** Of the compound, whose full report is linked. */
    id: { type: String, default: '' },
    /** From the server: { verdict, samples }. */
    check: { type: Object, required: true },
    /** The molfile whose atoms the signals count. */
    structure: { type: String, required: true },
    /** What is lit up: { key, atoms, signals }. */
    focus: { type: Object, default: null },
    /** From the server, of all origins. */
    signals: { type: Array, required: true },
});
defineEmits(['point', 'keep']);

const SUMMARY = {
    fits: 'The spectra agree with the structure',
    'look at it': 'Some signals do not agree with the structure',
    'does not fit': 'The spectra do not agree with the structure',
    'cannot tell': 'The data do not allow a conclusion',
};
const KEY = [
    { name: 'Observed', color: COLORS['quick check'] },
    { name: 'Observed, unexplained', color: COLORS.unexplained },
    { name: 'Predicted', color: COLORS.predicted },
    { name: 'Predicted, not found', color: COLORS.predicted, dashed: true },
];

const samples = computed(() => worstFirst(props.check.samples));
const open = ref(new Set([samples.value[0]?.sample]));
const isOpen = ({ sample }) => open.value.has(sample);
const toggle = ({ sample }) => open.value.delete(sample) || open.value.add(sample);
const signalsOf = ({ sample }, { nucleus }) => props.signals.filter((s) => s.origin === 'quick check' && s.sample === sample && (!nucleus || s.nucleus === nucleus));
/** With a prediction to compare with. Older results do not say how well each signal matches. */
const matchesOf = ({ sample, results }) =>
    signalsOf({ sample }, {})
        .filter((s) => s.match)
        .map((s) => ({ ...s, moved: results.find((r) => r.nucleus === s.nucleus)?.moved ?? 0 }));
</script>
