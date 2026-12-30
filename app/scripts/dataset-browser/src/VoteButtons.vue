<template>
    <div class="flex shrink-0 items-center gap-1.5" role="group" aria-label="Your vote">
        <p v-if="error" role="alert" class="text-xs text-red-700">{{ error }}</p>
        <button
            v-for="(label, vote) in { up: 'Thumbs up', down: 'Thumbs down' }"
            :key="vote"
            type="button"
            class="chip flex h-7 items-center gap-1 !py-0 tabular-nums"
            :class="mine === vote && LOOK[vote]"
            :aria-label="label"
            :aria-pressed="mine === vote"
            :title="[label, people[vote].join(', ')].filter(Boolean).join(': ')"
            :disabled="saving"
            @click="give(mine === vote ? '' : vote)"
        >
            <ThumbIcon :down="vote === 'down'" />
            <span v-if="people[vote].length" class="text-xs">{{ people[vote].length }}</span>
        </button>
    </div>
</template>

<script setup>
/** Thumbs up or down for a compound. A second click takes the vote back. */
import { computed, ref } from 'vue';
import ThumbIcon from './ThumbIcon.vue';
import { saveVote } from './api.js';
import { voters } from './filters.js';

const props = defineProps({
    id: { type: String, required: true },
    /** From the server: { me, votes }. */
    votes: { type: Object, required: true },
});
const emit = defineEmits(['voted']);

const LOOK = { up: '!border-green-700 !bg-green-700 !text-white', down: '!border-red-700 !bg-red-700 !text-white' };
const saving = ref(false);
const error = ref(null);
const mine = computed(() => props.votes.votes[props.id]?.[props.votes.me]?.vote ?? '');
const people = computed(() => ({ up: voters(props.votes.votes, props.id, 'up'), down: voters(props.votes.votes, props.id, 'down') }));

async function give(vote) {
    saving.value = true;
    error.value = null;
    try {
        emit('voted', { id: props.id, ...(await saveVote(props.id, vote)) });
    } catch (e) {
        error.value = e.message;
    } finally {
        saving.value = false;
    }
}
</script>
