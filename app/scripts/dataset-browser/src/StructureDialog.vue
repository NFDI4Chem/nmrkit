<template>
    <dialog ref="dialog" class="w-[95vw] max-w-7xl rounded-lg p-4 backdrop:bg-gray-900/40" aria-label="Structure" @close="$emit('close')" @click.self="dialog.close()">
        <div class="mb-2 flex justify-end">
            <button type="button" class="rounded-md border border-gray-300 px-3 py-1.5 text-sm hover:border-teal-600" @click="dialog.close()">Close</button>
        </div>
        <div class="structure-large" v-html="svg"></div>
    </dialog>
</template>

<script setup>
import { onMounted, ref } from 'vue';

defineProps({ svg: { type: String, required: true } });
defineEmits(['close']);

const dialog = ref(null);
onMounted(() => dialog.value.showModal());
</script>
