<template>
    <section class="rounded-lg border border-gray-200 bg-white p-4 text-sm">
        <h3 class="text-base font-bold">Licence</h3>
        <dl class="mt-2 max-h-60 space-y-2 overflow-y-auto">
            <div v-for="licence in licences" :key="licence.samples[0]">
                <dt class="font-medium">
                    <a v-if="licence.url" :href="licence.url" class="text-teal-700 underline" target="_blank" rel="noopener noreferrer">{{ licence.name }}</a>
                    <template v-else>{{ licence.name }}</template>
                </dt>
                <dd v-if="licence.sharing" class="text-amber-800 first-letter:uppercase">{{ licence.sharing }}</dd>
                <dd class="font-mono text-xs text-gray-600">{{ licence.samples.join(', ') }}</dd>
            </div>
        </dl>
    </section>
</template>

<script setup>
import { computed } from 'vue';
import { licencesOf } from './spectra.js';

/** Samples of one compound can have different licences, so each licence names its samples. */
const props = defineProps({ samples: { type: Array, required: true } });
const licences = computed(() => licencesOf(props.samples));
</script>
