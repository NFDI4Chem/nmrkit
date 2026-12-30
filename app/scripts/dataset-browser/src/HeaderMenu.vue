<template>
    <div ref="root" class="relative" @keydown.esc="close(true)" @focusout="$event.relatedTarget && !root.contains($event.relatedTarget) && close()">
        <button ref="button" type="button" class="flex items-center gap-0.5 font-semibold hover:text-teal-700" :class="{ 'text-teal-700 underline underline-offset-4': current }" :aria-expanded="open" :aria-controls="id" @click="open = !open">
            {{ title }}<AppIcon name="down" class="!h-3.5 !w-3.5 transition-transform" :class="{ 'rotate-180': open }" />
        </button>
        <ul v-if="open" :id="id" class="absolute left-0 top-full z-30 mt-2 w-72 rounded-lg border border-gray-200 bg-white p-1.5 text-sm shadow-lg" :class="{ 'sm:left-auto sm:right-0': atEnd }">
            <li v-for="page in pages" :key="page.id">
                <a :href="page.link ?? `#${page.id}`" class="flex items-start gap-3 rounded-md p-2 hover:bg-teal-50" :class="{ 'bg-teal-50': current === page.id }" :aria-current="current === page.id ? 'page' : undefined" v-bind="page.link ? { target: '_blank', rel: 'noopener noreferrer' } : {}" @click="close()">
                    <AppIcon :name="page.icon" class="mt-0.5 !h-5 !w-5 text-teal-700" />
                    <span>{{ page.name }}{{ page.link ? ' ↗' : '' }}<span class="block text-xs font-normal text-gray-600">{{ page.about }}</span></span>
                </a>
            </li>
        </ul>
    </div>
</template>

<script setup>
/** Several pages under one word of the header. */
import { onBeforeUnmount, onMounted, ref } from 'vue';
import AppIcon from './AppIcon.vue';

defineProps({
    id: { type: String, required: true },
    title: { type: String, required: true },
    /** Each { id, icon, name, about }, with `link` if it is elsewhere. */
    pages: { type: Array, required: true },
    /** Whether the menu is the last one, so that it must open to the left. */
    atEnd: { type: Boolean, default: false },
    /** The address of the open page, if it is one of these. */
    current: { type: String, default: null },
});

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
const away = () => close(); // a click into a framed page is only seen as this
onMounted(() => {
    document.addEventListener('pointerdown', outside);
    window.addEventListener('blur', away);
});
onBeforeUnmount(() => {
    document.removeEventListener('pointerdown', outside);
    window.removeEventListener('blur', away);
});
</script>
