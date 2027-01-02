<template>
    <dialog ref="dialog" class="m-0 h-screen max-h-none w-screen max-w-none overflow-hidden bg-transparent p-0 backdrop:bg-transparent" aria-labelledby="tour-title" @cancel.prevent="$emit('end')" @keydown.right="next" @keydown.left="back">
        <div v-if="hole" class="pointer-events-none fixed rounded-lg ring-2 ring-teal-400 transition-all duration-200" :style="{ left: `${hole.left}px`, top: `${hole.top}px`, width: `${hole.width}px`, height: `${hole.height}px`, boxShadow: '0 0 0 200vmax rgb(17 24 39 / 0.55)' }"></div>
        <div v-else class="fixed inset-0 bg-gray-900/55"></div>
        <div ref="card" class="fixed w-[22rem] max-w-[calc(100vw-1.5rem)] space-y-2 rounded-lg bg-white p-4 text-sm shadow-xl" :style="spot">
            <div class="flex items-start gap-2">
                <h3 id="tour-title" class="flex-1 text-base font-bold">{{ step.title }}</h3>
                <button type="button" class="act" aria-label="Close the tour" title="Close" @click="$emit('end')"><AppIcon name="close" /></button>
            </div>
            <p aria-live="polite">{{ step.text }}</p>
            <div class="flex items-center gap-2 pt-1">
                <span class="text-xs tabular-nums text-gray-600">{{ at + 1 }} of {{ steps.length }}</span>
                <button type="button" class="mr-auto text-xs text-gray-600 underline" @click="$emit('never')">Don't show tours</button>
                <button v-if="at" type="button" class="chip" @click="back">Back</button>
                <button ref="forward" type="button" class="rounded-md bg-teal-700 px-3 py-1 font-semibold text-white" @click="next">{{ at === steps.length - 1 ? 'Done' : 'Next' }}</button>
            </div>
        </div>
    </dialog>
</template>

<script setup>
/** A walk-through: it lights up one part of the page after the other, and says what it is for. */
import { computed, nextTick, onBeforeUnmount, onMounted, ref, shallowRef } from 'vue';
import AppIcon from './AppIcon.vue';

const props = defineProps({
    /** { target, title, text }. Without a target a step stands in the middle. */
    steps: { type: Array, required: true },
});
const emit = defineEmits(['end', 'never']);

const GAP = 12;
const dialog = ref(null);
const card = ref(null);
const forward = ref(null);
const at = ref(0);
const step = computed(() => props.steps[at.value]);
const hole = shallowRef(null);
const spot = shallowRef({ visibility: 'hidden' });

/** The card stands below what is lit up, or above it, or over its lower end if neither has room. */
function place() {
    const box = step.value.target && document.querySelector(`[data-tour="${step.value.target}"]`)?.getBoundingClientRect();
    const { offsetWidth: width, offsetHeight: height } = card.value;
    const { innerWidth, innerHeight } = window;
    if (!box) {
        hole.value = null;
        spot.value = { left: `${(innerWidth - width) / 2}px`, top: `${(innerHeight - height) / 2}px` };

        return;
    }
    const top = Math.max(4, box.top - 4);
    const bottom = Math.min(innerHeight - 4, box.bottom + 4);
    const left = Math.max(4, box.left - 4);
    hole.value = { left, top, width: Math.min(innerWidth - 4, box.right + 4) - left, height: Math.max(0, bottom - top) };
    const y = bottom + GAP + height <= innerHeight ? bottom + GAP : top - GAP - height >= 0 ? top - GAP - height : innerHeight - height - GAP;
    spot.value = { left: `${Math.max(GAP, Math.min(box.left, innerWidth - width - GAP))}px`, top: `${y}px` };
}
async function show() {
    document.querySelector(`[data-tour="${step.value.target}"]`)?.scrollIntoView({ block: 'center' });
    await nextTick();
    place();
    forward.value?.focus();
}
function next() {
    if (at.value === props.steps.length - 1) {
        emit('end');
    } else {
        at.value += 1;
        void show();
    }
}
function back() {
    if (at.value) {
        at.value -= 1;
        void show();
    }
}

const watcher = new ResizeObserver(() => card.value && place()); // the page can still grow under it
onMounted(() => {
    dialog.value.showModal();
    void show();
    watcher.observe(document.body);
    document.querySelectorAll('[data-tour]').forEach((element) => watcher.observe(element));
    window.addEventListener('resize', place);
    window.addEventListener('scroll', place, true);
});
onBeforeUnmount(() => {
    watcher.disconnect();
    window.removeEventListener('resize', place);
    window.removeEventListener('scroll', place, true);
});
</script>
