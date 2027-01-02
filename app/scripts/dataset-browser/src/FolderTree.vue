<template>
    <ul :class="{ 'ml-3 border-l border-gray-200 pl-3': deep }">
        <li v-for="node in nodes" :key="node.name">
            <button type="button" class="flex items-center gap-1.5 rounded px-1 py-0.5 text-left" :class="[LOOK[node.role], pointed === node.role ? 'bg-teal-50 ring-1 ring-teal-500' : 'hover:bg-gray-100']" @pointerenter="$emit('point', node.role)" @focus="$emit('point', node.role)" @click="$emit('point', node.role)">
                <AppIcon :name="node.children ? (node.role === 'experiment' ? 'spectrum' : 'folder') : node.role === 'structure' ? 'structure' : node.role === 'experiment' ? 'spectrum' : 'file'" />
                <span class="font-mono text-xs">{{ node.name }}</span><span v-if="node.kind" class="text-xs">{{ node.kind }}</span>
            </button>
            <FolderTree v-if="node.children" :nodes="node.children" :pointed="pointed" deep @point="$emit('point', $event)" />
        </li>
    </ul>
</template>

<script setup>
import AppIcon from './AppIcon.vue';

/** An example of folders, in which the parts that play the same role light up together. */
defineProps({
    nodes: { type: Array, required: true },
    pointed: { type: String, default: '' },
    deep: { type: Boolean, default: false },
});
defineEmits(['point']);
const LOOK = { group: 'text-gray-700', sample: 'font-bold text-sky-700', experiment: 'font-semibold text-teal-700', file: 'text-gray-600', structure: 'text-purple-700' };
</script>
