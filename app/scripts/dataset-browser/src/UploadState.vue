<template>
    <span v-if="sample.left_out" class="text-xs text-gray-500">Left out</span>
    <a v-else-if="submission?.state === 'published' && webLink(submission.url)" :href="webLink(submission.url)" target="_blank" rel="noopener noreferrer" class="text-xs font-semibold text-teal-700 hover:underline" @click.stop>{{ submission.doi || submission.identifier || 'In nmrXiv' }} ↗</a>
    <span v-else-if="submission?.state === 'published'" class="text-xs font-semibold text-teal-700">{{ submission.doi || 'Published in nmrXiv' }}</span>
    <component :is="project ? 'a' : 'span'" v-else-if="submission?.state === 'embargo'" v-bind="project ? { href: project, target: '_blank', rel: 'noopener noreferrer' } : {}" class="text-xs font-semibold text-teal-700" @click.stop>Embargo until {{ submission.details.release_date }}<template v-if="project"> ↗</template></component>
    <span v-else-if="isSubmitted(sample)" class="text-xs font-semibold text-gray-700">{{ submission.state === 'queued' ? 'Waiting to be sent' : 'Being published…' }}</span>
    <span v-else-if="!sample.experiments.length" class="text-xs text-gray-500">Empty</span>
    <span v-else-if="working(sample)" class="animate-pulse text-xs text-gray-600">{{ working(sample) }}</span>
    <span v-else-if="submission?.state === 'failed'" class="text-xs font-semibold text-red-700">Not published</span>
    <span v-else-if="sample.error" class="text-xs font-semibold text-red-700">Not readable</span>
    <Verdict v-else-if="sample.verdict" :verdict="sample.verdict" />
    <span v-else class="text-xs font-semibold text-amber-800">{{ sample.structures.length ? 'Choose the structure' : 'Structure missing' }}</span>
</template>

<script setup>
/** How far an uploaded sample is, in a word. */
import { computed } from 'vue';
import Verdict from './Verdict.vue';
import { webLink } from './bag.js';
import { isSubmitted, working } from './uploads.js';

const props = defineProps({ sample: { type: Object, required: true } });
const submission = computed(() => props.sample.submission);
const project = computed(() => webLink(submission.value?.project?.url ?? ''));
</script>
