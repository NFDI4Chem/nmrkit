<template>
    <section class="space-y-2 text-sm">
        <div class="flex items-center justify-between gap-2">
            <div>
                <h4 class="font-bold">Bag check</h4>
                <p class="text-xs text-gray-500">Compares every file with its checksum.</p>
            </div>
            <button
                type="button"
                class="shrink-0 rounded-md border border-gray-300 bg-white px-3 py-1.5 text-sm hover:border-teal-600 disabled:opacity-50"
                :disabled="running"
                @click="validate"
            >
                Check all files ({{ size }})
            </button>
        </div>
        <p v-if="error" role="alert" class="text-sm text-red-700">{{ error }}</p>
        <ValidationPanel v-if="running || result" :running="running" :progress="progress" :result="result" :algorithm="result?.algorithm" />
    </section>
</template>

<script setup>
import { ref } from 'vue';
import ValidationPanel from '@viewer/components/ValidationPanel.vue';
import { validateBag } from '@viewer/bag/validate.js';

const props = defineProps({
    bag: { type: Object, required: true },
    size: { type: String, required: true },
});

const running = ref(false);
const result = ref(null);
const error = ref(null);
const progress = ref({ current: 0, total: 0, path: '' });

async function validate() {
    running.value = true;
    result.value = null;
    error.value = null;
    try {
        result.value = await validateBag(props.bag, { onProgress: (p) => (progress.value = p) });
    } catch (e) {
        error.value = e.message;
    } finally {
        running.value = false;
    }
}
</script>
