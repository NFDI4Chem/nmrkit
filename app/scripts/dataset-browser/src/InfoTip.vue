<template>
    <span class="inline-flex font-normal" @pointerenter="hover" @pointerleave="leave">
        <button
            ref="button"
            type="button"
            class="inline-flex min-h-5 min-w-5 items-center gap-1 text-left text-gray-400 hover:text-teal-700 aria-expanded:text-teal-700"
            :class="$slots.label ? '' : 'justify-center'"
            :aria-label="$slots.label ? undefined : `About ${about}`"
            :aria-expanded="open"
            @click="click"
        >
            <slot name="label"></slot>
            <svg viewBox="0 0 16 16" class="h-4 w-4 shrink-0" fill="none" stroke="currentColor" stroke-width="1.3" aria-hidden="true">
                <circle cx="8" cy="8" r="6.5" />
                <path d="M8 7.3v4M8 4.7v.1" stroke-width="1.6" stroke-linecap="round" />
            </svg>
        </button>
        <div
            ref="bubble"
            popover="manual"
            class="fixed inset-auto m-0 max-w-[calc(100vw-1rem)] space-y-1.5 rounded-md border border-gray-300 bg-white p-3 text-left text-xs leading-normal text-gray-700 shadow-lg [overflow-wrap:anywhere]"
            :style="{ width: `min(${width}px, 100vw - 1rem)` }"
        >
            <slot></slot>
        </div>
    </span>
</template>

<script setup>
/** An explanation that is only sometimes needed. It opens under the mouse, and a click or tap keeps it open; Escape or a click elsewhere closes it. */
import { onBeforeUnmount, ref } from 'vue';

const props = defineProps({
    about: { type: String, required: true },
    /** In pixels. */
    width: { type: Number, default: 288 },
});

const button = ref(null);
const bubble = ref(null);
const open = ref(false);
let kept = false; // by a click
let timer = null;

/** Below the button, or above it in the lower half of the window. */
function place() {
    const at = button.value.getBoundingClientRect();
    const { style } = bubble.value;
    const low = at.top > window.innerHeight / 2;
    style.left = `${Math.max(8, Math.min(at.left, window.innerWidth - props.width - 8))}px`;
    style.top = low ? 'auto' : `${at.bottom + 4}px`;
    style.bottom = low ? `${window.innerHeight - at.top + 4}px` : 'auto';
}

function show() {
    if (!open.value) {
        place();
        bubble.value.showPopover();
        open.value = true;
        document.addEventListener('pointerdown', elsewhere, true);
        document.addEventListener('keydown', escape, true);
    }
}

function hide() {
    clearTimeout(timer);
    document.removeEventListener('pointerdown', elsewhere, true);
    document.removeEventListener('keydown', escape, true);
    kept = false;
    open.value = false;
    if (bubble.value?.isConnected) {
        bubble.value.hidePopover();
    }
}

function hover({ pointerType }) {
    clearTimeout(timer);
    if (pointerType === 'mouse' && !open.value) {
        timer = setTimeout(show, 150);
    }
}

/** Not at once, so that the mouse can cross the gap to the explanation. */
function leave({ pointerType }) {
    clearTimeout(timer);
    if (pointerType === 'mouse' && open.value && !kept) {
        timer = setTimeout(hide, 200);
    }
}

function click() {
    clearTimeout(timer);
    if (kept) {
        hide();
    } else {
        show();
        kept = true;
    }
}

function elsewhere({ target }) {
    if (!button.value.contains(target) && !bubble.value.contains(target)) {
        hide();
    }
}

function escape(event) {
    if (event.key === 'Escape') {
        event.stopPropagation();
        hide();
    }
}

onBeforeUnmount(hide);
</script>
