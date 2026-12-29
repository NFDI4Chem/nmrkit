<template>
    <div class="space-y-3 rounded-lg bg-gray-50 p-2.5" role="group" aria-label="Filters">
        <section v-for="{ title, fields } in groups" :key="title" :aria-label="title">
            <h3 class="mb-1 px-1 text-xs font-semibold text-gray-500">{{ title }}</h3>
            <div class="divide-y divide-gray-100 overflow-hidden rounded-md border border-gray-200 bg-white">
                <label v-for="{ key, icon, label, choices } in fields" :key="key" class="relative flex h-9 cursor-pointer items-center gap-2 pl-2.5 pr-2 text-sm focus-within:ring-2 focus-within:ring-inset focus-within:ring-teal-600 hover:bg-gray-50" :class="{ '!bg-teal-50': filter[key] }">
                    <AppIcon :name="icon" :class="filter[key] ? 'text-teal-700' : 'text-gray-400'" />
                    <span class="shrink-0 text-gray-700">{{ label }}</span>
                    <select v-model="filter[key]" class="min-w-0 flex-1 cursor-pointer appearance-none truncate bg-transparent py-1.5 text-right text-sm outline-none [text-align-last:right]" :class="filter[key] ? 'font-semibold text-teal-800' : 'text-gray-500'">
                        <option value="">Any</option>
                        <option v-for="c in choices" :key="c.value" :value="c.value">{{ c.label }}{{ c.count === undefined ? '' : ` (${c.count.toLocaleString('en')})` }}</option>
                    </select>
                    <button v-if="filter[key]" type="button" class="-mr-0.5 rounded p-0.5 text-teal-700 hover:bg-teal-100" :aria-label="`Clear ${label}`" @click.prevent="filter[key] = ''"><AppIcon name="close" class="!h-3.5 !w-3.5" /></button>
                    <AppIcon v-else name="down" class="pointer-events-none !h-3.5 !w-3.5 text-gray-400" />
                </label>
            </div>
        </section>
        <section aria-label="Display">
            <h3 class="mb-1 px-1 text-xs font-semibold text-gray-500">Display</h3>
            <label class="flex h-9 cursor-pointer items-center gap-2 rounded-md border border-gray-200 bg-white pl-2.5 pr-2 text-sm text-gray-700 hover:bg-gray-50" title="Untick it to look at spectra without knowing the compound">
                <AppIcon name="names" :class="showNames ? 'text-teal-700' : 'text-gray-400'" />
                <span class="flex-1">Compound names</span>
                <input v-model="showNames" type="checkbox" class="h-4 w-4 accent-teal-600" />
            </label>
        </section>
    </div>
</template>

<script setup>
import AppIcon from './AppIcon.vue';

defineProps({
    /** [{ title, fields: [{ key, icon, label, choices: [{ value, label, count }] }] }] */
    groups: { type: Array, required: true },
});
/** The reactive object of the list: a choice changes it at once. */
const filter = defineModel({ type: Object, required: true });
/** Whether names and structures are shown. */
const showNames = defineModel('showNames', { type: Boolean, required: true });
</script>
