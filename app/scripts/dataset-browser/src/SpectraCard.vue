<template>
    <section class="spectra-card rounded-lg border border-gray-200 bg-white" :class="$attrs.class" aria-label="Spectra viewer">
        <div class="bar flex-wrap">
            <div class="flex min-w-0 flex-1 items-center max-sm:basis-full">
                <!-- SpectrumViewer puts its buttons here, so that this bar stays in place while other spectra load. -->
                <div ref="kinds" @pointerdown="$emit('touch')" class="flex min-w-0 gap-0.5 overflow-x-auto rounded-lg bg-gray-100 p-0.5 empty:hidden" role="group" aria-label="Spectrum"></div>
                <span v-if="!prepared" class="text-sm font-semibold text-gray-700">Spectra</span>
            </div>
            <slot name="tools"></slot>
        </div>
        <div class="relative" @pointerdown.capture="$emit('touch')" @wheel.capture.passive="$emit('touch')">
            <SpectrumViewer v-if="prepared && kinds" :key="viewer" :prepared="prepared" :bar="kinds" v-bind="{ ...$attrs, class: undefined }" />
            <div v-else class="nmrium-host flex items-center justify-center p-6 text-center text-sm text-gray-600">{{ message }}</div>
            <slot></slot>
        </div>
    </section>
</template>

<script setup>
/** The spectra in a box, with a bar for the kinds of spectra and the solvent on top. Other attributes go to SpectrumViewer. */
import { ref } from 'vue';
import SpectrumViewer from './SpectrumViewer.vue';

defineOptions({ inheritAttrs: false });
defineProps({
    /** From combine; null while there is nothing to show. */
    prepared: { type: Object, default: null },
    /** New for each new `prepared`. */
    viewer: { type: String, default: '' },
    /** What to say without spectra. */
    message: { type: String, default: '' },
});

/** The person has begun to look around in the spectra, also with the buttons. */
defineEmits(['touch']);

const kinds = ref(null);
</script>
