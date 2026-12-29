<template>
    <div ref="root" class="relative" @keydown.esc="close(true)" @focusout="$event.relatedTarget && !root.contains($event.relatedTarget) && close()">
        <button ref="button" type="button" class="flex items-center gap-0.5 font-semibold hover:text-teal-700" :class="{ 'text-teal-700 underline underline-offset-4': current }" :aria-expanded="open" aria-controls="contribute" @click="open = !open">
            Contribute<AppIcon name="down" class="!h-3.5 !w-3.5 transition-transform" :class="{ 'rotate-180': open }" />
        </button>
        <ul v-if="open" id="contribute" class="absolute left-0 top-full z-30 mt-2 w-72 rounded-lg border border-gray-200 bg-white p-1.5 text-sm shadow-lg">
            <li v-for="{ id, icon, name, about } in PAGES" :key="id">
                <a :href="`#${id}`" class="flex items-start gap-3 rounded-md p-2 hover:bg-teal-50" :class="{ 'bg-teal-50': current === id }" :aria-current="current === id ? 'page' : undefined" @click="close()">
                    <AppIcon :name="icon" class="mt-0.5 !h-5 !w-5 text-teal-700" />
                    <span>{{ name }}<span class="block text-xs font-normal text-gray-600">{{ about }}</span></span>
                </a>
            </li>
        </ul>
    </div>
</template>

<script setup>
/** The pages on which people help to improve the dataset. */
import { onBeforeUnmount, onMounted, ref } from 'vue';
import AppIcon from './AppIcon.vue';

defineProps({
    /** The address of the open page, if it is one of these. */
    current: { type: String, default: null },
});

const PAGES = [
    { id: 'check', icon: 'check', name: 'Check', about: 'Confirm structures against their spectra' },
    { id: 'challenge', icon: 'structure', name: 'Solve', about: 'Propose structures for unidentified samples' },
];
const root = ref(null);
const button = ref(null);
const open = ref(false);
function close(back = false) {
    open.value = false;
    if (back) {
        button.value.focus();
    }
}
const outside = (event) => root.value.contains(event.target) || close();
onMounted(() => document.addEventListener('pointerdown', outside));
onBeforeUnmount(() => document.removeEventListener('pointerdown', outside));
</script>
