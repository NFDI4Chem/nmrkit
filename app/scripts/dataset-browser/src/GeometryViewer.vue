<template>
    <div class="relative">
        <div ref="host" class="absolute inset-0" role="img" aria-label="Calculated geometry in 3D"></div>
        <p v-if="error" class="absolute inset-0 flex items-center justify-center p-4 text-center text-sm text-gray-600">{{ error }}</p>
    </div>
</template>

<script setup>
/** The optimised geometry. Drag to turn it; the atoms of the lit up signal have a ball around them. */
import { onBeforeUnmount, onMounted, ref, watch } from 'vue';
import { COLORS } from './origins.js';

const props = defineProps({
    molfile: { type: String, required: true },
    /** Atoms to light up, counted from 0 in the molfile. */
    lit: { type: Array, default: () => [] },
});

const emit = defineEmits(['point']);
const host = ref(null);
const error = ref('');
let viewer = null;
let resized = null;
let gone = false;

function light() {
    viewer.removeAllShapes();
    for (const atom of viewer.selectedAtoms({ index: props.lit })) {
        viewer.addSphere({ center: { x: atom.x, y: atom.y, z: atom.z }, radius: 0.55, color: COLORS.calculated, opacity: 0.45 });
    }
    viewer.render();
}

function show() {
    viewer.removeAllModels();
    viewer.addModel(props.molfile, 'sdf', { keepH: true });
    viewer.setStyle({}, { stick: { radius: 0.12 }, sphere: { scale: 0.22 } });
    viewer.setHoverable({}, true, (atom) => emit('point', atom.index), () => emit('point', null));
    viewer.zoomTo();
    viewer.zoom(0.85); // it fits the centres of the atoms, not the atoms
    light();
}

onMounted(async () => {
    try {
        const { createViewer } = await import('3dmol'); // large, so only when it is needed
        if (gone) {
            return;
        }
        viewer = createViewer(host.value, { backgroundColor: 'white' });
        show();
        resized = new ResizeObserver(() => viewer.resize());
        resized.observe(host.value);
    } catch {
        viewer = null;
        error.value = 'This browser cannot show the geometry in 3D. You can still download it.';
    }
});
onBeforeUnmount(() => {
    gone = true;
    resized?.disconnect();
    viewer?.removeAllModels();
});
watch(() => props.molfile, () => viewer && show());
watch(() => props.lit, () => viewer && light());
</script>
