<template>
    <span class="inline-flex font-normal">
        <button
            ref="button"
            type="button"
            class="inline-flex h-5 w-5 items-center justify-center rounded-full text-gray-400 hover:text-teal-700 aria-expanded:text-teal-700"
            :aria-label="`About ${about}`"
            :aria-expanded="open"
            @click="bubble.togglePopover()"
        >
            <svg viewBox="0 0 16 16" class="h-4 w-4" fill="none" stroke="currentColor" stroke-width="1.3" aria-hidden="true">
                <circle cx="8" cy="8" r="6.5" />
                <path d="M8 7.3v4M8 4.7v.1" stroke-width="1.6" stroke-linecap="round" />
            </svg>
        </button>
        <div
            ref="bubble"
            popover
            class="fixed inset-auto m-0 w-72 space-y-1.5 rounded-md border border-gray-300 bg-white p-3 text-left text-xs leading-normal text-gray-700 shadow-lg [overflow-wrap:anywhere]"
            @toggle="open = $event.newState === 'open'"
            @beforetoggle="$event.newState === 'open' && place()"
        >
            <slot></slot>
        </div>
    </span>
</template>

<script setup>
/** An explanation that is only sometimes needed. A click opens it; Escape or a click elsewhere closes it. */
import { ref } from 'vue';

defineProps({ about: { type: String, required: true } });

const WIDTH = 288; // w-72
const button = ref(null);
const bubble = ref(null);
const open = ref(false);

/** Below the button, or above it in the lower half of the window. */
function place() {
    const at = button.value.getBoundingClientRect();
    const { style } = bubble.value;
    const low = at.top > window.innerHeight / 2;
    style.left = `${Math.max(8, Math.min(at.left, window.innerWidth - WIDTH - 8))}px`;
    style.top = low ? 'auto' : `${at.bottom + 4}px`;
    style.bottom = low ? `${window.innerHeight - at.top + 4}px` : 'auto';
}
</script>
