<template>
    <InfoTip about="the calculated spectra" :width="300">
        <template #label><span class="rounded-full bg-violet-100 px-2 text-xs font-semibold leading-5 text-violet-900">Calculated in Nutmeg</span></template>
        <p>Nutmeg calculated the ¹H and ¹³C spectra of this molecule with density functional theory. They are not measured and not part of the dataset.</p>
        <div class="max-h-60 overflow-y-auto">
            <table class="w-full">
                <tbody>
                    <tr v-for="{ solvent, here, jobs: found } in rows" :key="solvent" class="border-t border-gray-100">
                        <th scope="row" class="py-1 pr-2 text-left font-normal" :class="{ 'font-semibold': here }">{{ written(solvent) }}<span v-if="here" class="block font-normal text-gray-500">measured here too</span></th>
                        <td class="space-x-3 whitespace-nowrap py-1 text-right">
                            <a v-for="{ job, method } in found" :key="job" :href="`${url}/results/${job}`" target="_blank" rel="noopener noreferrer" class="font-semibold text-teal-700 hover:underline" :aria-label="`${method} in ${solvent}, opens in Nutmeg`">{{ method }} ↗</a>
                        </td>
                    </tr>
                </tbody>
            </table>
        </div>
        <p>PBE0 and B3LYP are the functionals of the calculation.</p>
    </InfoTip>
</template>

<script setup>
/** Links from a compound to its calculated spectra in Nutmeg. */
import { computed } from 'vue';
import InfoTip from './InfoTip.vue';
import { bySolvent, written } from './solvents.js';

const props = defineProps({
    /** The address of Nutmeg. */
    url: { type: String, required: true },
    /** [{ job, solvent, method }] */
    jobs: { type: Array, required: true },
    /** The solvents in which the compound was measured. */
    measured: { type: Set, required: true },
});
const rows = computed(() => bySolvent(props.jobs, props.measured));
</script>
