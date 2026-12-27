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

/** Show the typed structure in the editor, once it can be read. */
function draw() {
    try {
        editor.setMolecule(Molecule.fromSmiles(text.value.trim()));
    } catch {
        // Half-typed, or a SMARTS: the text counts, whatever the editor shows.
    }
}

onMounted(async () => {
    await nextTick(); // a dialog around it opens first, and the editor needs its size
    editor = new CanvasEditor(canvas.value, { initialMode: 'molecule' });
    if (text.value) {
        draw();
    }
    editor.setOnChangeListener(({ type, isUserEvent }) => {
        if (type === 'molecule' && isUserEvent) {
            text.value = editor.getMolecule().toIsomericSmiles();
        }
    });
});
onBeforeUnmount(() => editor?.destroy());
</script>
