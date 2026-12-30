<template>
    <div class="space-y-3">
        <div ref="canvas" class="h-96 overflow-hidden rounded-md border border-gray-300"></div>
        <label class="label">
            {{ label }}
            <input v-model="text" class="field font-mono" spellcheck="false" maxlength="5000" @input="draw" />
        </label>
    </div>
</template>

<script setup>
/** A structure to draw or to type. The model is its SMILES, or whatever was typed. */
import { nextTick, onBeforeUnmount, onMounted, ref } from 'vue';
import { CanvasEditor, Molecule } from 'openchemlib';

defineProps({ label: { type: String, required: true } });
const text = defineModel({ type: String, required: true });

const canvas = ref(null);
let editor = null;
let watcher = null;

/** Show the typed structure in the editor, once it can be read. */
function draw() {
    try {
        editor.setMolecule(Molecule.fromSmiles(text.value.trim()));
    } catch {
        // Half-typed, or a SMARTS: the text counts, whatever the editor shows.
    }
}

/** Show a structure that was put into the model. */
defineExpose({ draw: () => nextTick(draw) });

onMounted(async () => {
    await nextTick(); // a dialog around it opens first, and the editor needs its size
    editor = new CanvasEditor(canvas.value, { initialMode: 'molecule' });
    if (text.value) {
        draw();
    }
    // Otherwise the structure stays where it was, and can lie outside of a smaller editor.
    let width = canvas.value.clientWidth;
    watcher = new ResizeObserver(([{ target }]) => {
        if (target.clientWidth && target.clientWidth !== width) {
            width = target.clientWidth;
            requestAnimationFrame(() => editor?.setMolecule(editor.getMolecule().getCompactCopy())); // after the editor has taken the new size
        }
    });
    watcher.observe(canvas.value);
    editor.setOnChangeListener(({ type, isUserEvent }) => {
        if (type === 'molecule' && isUserEvent) {
            text.value = editor.getMolecule().toIsomericSmiles();
        }
    });
});
onBeforeUnmount(() => {
    watcher?.disconnect();
    editor?.destroy();
    editor = null;
});
</script>
