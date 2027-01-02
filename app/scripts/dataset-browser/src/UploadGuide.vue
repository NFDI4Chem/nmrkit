<template>
    <div class="flex items-center gap-2">
        <button type="button" class="chip" @click="$emit('back')">‹ Upload</button>
        <h2 class="text-xl font-bold">Guide</h2>
    </div>
    <div class="grid items-start gap-3 lg:grid-cols-[13rem_minmax(0,1fr)]">
        <nav class="flex gap-1 overflow-x-auto rounded-lg border border-gray-200 bg-white p-1.5 text-sm lg:sticky lg:top-0 lg:flex-col" aria-label="Chapters">
            <button v-for="([key, name], index) in CHAPTERS" :key="key" type="button" class="flex shrink-0 items-center gap-2 rounded-md px-2 py-1.5 text-left" :class="chapter === key ? 'bg-teal-50 font-semibold text-teal-800' : 'text-gray-700 hover:bg-gray-100'" :aria-current="chapter === key ? 'step' : undefined" @click="chapter = key">
                <span class="flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-xs" :class="chapter === key ? 'bg-teal-700 text-white' : 'bg-gray-200'">{{ index + 1 }}</span>{{ name }}
            </button>
        </nav>

        <article class="min-w-0 space-y-4 rounded-lg border border-gray-200 bg-white p-4 text-sm leading-relaxed">
            <h3 ref="heading" tabindex="-1" class="text-lg font-bold outline-none">{{ CHAPTERS[at][1] }}</h3>

            <template v-if="chapter === 'steps'">
                <p>You bring raw spectra and structures. This site checks them and sends them to nmrXiv, the open repository for NMR data, where they get a DOI.</p>
                <ol class="grid gap-2 sm:grid-cols-2">
                    <li v-for="[key, icon, name, text] in STEPS" :key="name">
                        <button type="button" class="flex h-full w-full items-start gap-3 rounded-md border border-gray-200 p-3 text-left hover:border-teal-600" @click="chapter = key"><AppIcon :name="icon" class="!h-6 !w-6 text-teal-700" /><span><b>{{ name }}</b><span class="block text-gray-600">{{ text }}</span></span></button>
                    </li>
                </ol>
                <p class="text-gray-600">Uploads are visible only to you and deleted after {{ limits.days }} days. What is published stays in nmrXiv.</p>
            </template>

            <template v-else-if="chapter === 'folders'">
                <p>One sample is one folder with all its experiments. Choose your format, and point at the parts.</p>
                <div class="flex flex-wrap gap-1 rounded-lg bg-gray-100 p-1 sm:w-fit" role="group" aria-label="Format">
                    <button v-for="f in FORMATS" :key="f.name" type="button" class="segment" :class="{ 'segment-on': format === f }" :aria-pressed="format === f" @click="format = f">{{ f.name }}</button>
                </div>
                <div class="grid gap-4 sm:grid-cols-2">
                    <FolderTree :nodes="[format.tree]" :pointed="role" @point="role = $event" />
                    <div class="space-y-2">
                        <p><b>{{ format.one }}.</b> {{ format.needs }}</p>
                        <p class="rounded-md bg-teal-50 p-2.5 text-teal-950" role="status">{{ ROLES[role] }}</p>
                    </div>
                </div>
                <section class="space-y-2 rounded-md border border-gray-200 p-3">
                    <h4 class="font-bold">Try it: put each spectrum where it belongs</h4>
                    <p class="text-gray-600">Two compounds were measured, each with ¹H and ¹³C. Click a spectrum to move it.</p>
                    <div class="grid gap-2 sm:grid-cols-3">
                        <div v-for="folder in ['compound-7', 'compound-8', 'new folder']" :key="folder" class="min-h-[6rem] rounded-md border border-dashed border-gray-300 p-2">
                            <p class="mb-1 flex items-center gap-1.5 font-semibold text-sky-700"><AppIcon name="folder" />{{ folder }}</p>
                            <button v-for="item in puzzle.filter((p) => p.at === folder)" :key="item.id" type="button" class="mb-1 flex w-full items-center gap-1.5 rounded border px-1.5 py-1 text-left font-mono text-xs" :class="item.at === item.goes ? 'border-green-300 bg-green-50' : 'border-amber-300 bg-amber-50'" @click="item.at = after(folder)"><AppIcon name="spectrum" />{{ item.name }}</button>
                        </div>
                    </div>
                    <p role="status" :class="solved ? 'font-semibold text-green-800' : 'text-amber-800'">{{ solved ? 'Right: two samples with two experiments each. The empty folder can go.' : said }}</p>
                </section>
                <p class="text-gray-600">Nothing has to be perfect before you upload: you can move, rename and merge everything afterwards. <a :href="`${GUIDES}folder-structure`" target="_blank" rel="noopener noreferrer" class="text-teal-700 underline">More in nmrXiv's guide ↗</a></p>
            </template>

            <template v-else-if="chapter === 'data'">
                <p>Upload the raw data as it comes from the spectrometer. Folders and zip archives both work.</p>
                <div class="overflow-x-auto">
                    <table class="w-full text-left">
                        <thead class="text-xs text-gray-600"><tr class="border-b border-gray-200"><th class="py-1 pr-3">Spectra</th><th class="pr-3">One experiment is</th><th>What it needs</th></tr></thead>
                        <tbody class="divide-y divide-gray-100"><tr v-for="f in FORMATS.slice(0, 4)" :key="f.name"><td class="py-1.5 pr-3 font-semibold">{{ f.name }}</td><td class="pr-3">{{ f.one.replace('One ', 'a ').replace(' per experiment', '') }}</td><td>{{ f.needs }}</td></tr></tbody>
                    </table>
                </div>
                <dl class="grid gap-x-6 gap-y-2 sm:grid-cols-2">
                    <div v-for="[name, text] in data" :key="name"><dt class="font-semibold">{{ name }}</dt><dd class="text-gray-700">{{ text }}</dd></div>
                </dl>
            </template>

            <template v-else-if="chapter === 'check'">
                <p>The shifts that the structure should have are predicted and compared with the peaks in your 1D spectra. Four examples:</p>
                <div class="grid grid-cols-2 gap-2 sm:grid-cols-4" role="group" aria-label="Examples">
                    <button v-for="c in CASES" :key="c.title" type="button" class="flex flex-col items-start gap-1.5 rounded-md border p-2 text-left" :class="example === c ? 'border-teal-600 ring-1 ring-teal-600' : 'border-gray-300 hover:border-teal-600'" :aria-pressed="example === c" @click="example = c"><Verdict :verdict="c.verdict" /><span>{{ c.title }}</span></button>
                </div>
                <figure>
                    <svg viewBox="0 0 640 190" class="w-full" role="img" :aria-label="`${match.found.size} of ${example.expected.length} expected signals have a peak, ${match.left} peaks are left over`">
                        <text x="8" y="16" font-size="12" fill="#374151">Measured ¹³C peaks</text>
                        <text x="8" y="182" font-size="12" fill="#374151">Expected from the structure</text>
                        <line x1="0" x2="640" y1="95" y2="95" stroke="#9ca3af" />
                        <g v-for="(p, j) in example.peaks" :key="`p${p}`"><line :x1="x(p)" :x2="x(p)" y1="95" y2="36" :stroke="match.used.has(j) ? '#0f766e' : '#b45309'" stroke-width="3" /><text :x="x(p)" y="31" font-size="10" text-anchor="middle" :fill="match.used.has(j) ? '#0f766e' : '#b45309'">{{ p.toFixed(0) }}</text></g>
                        <g v-for="(s, i) in example.expected" :key="`s${i}`"><line :x1="x(s)" :x2="x(s)" y1="95" y2="150" :stroke="match.found.has(i) ? '#0f766e' : '#b91c1c'" stroke-width="3" :stroke-dasharray="match.found.has(i) ? undefined : '4 3'" /><text v-if="example.expected.every((o, n) => n >= i || Math.abs(o - s) > 4)" :x="x(s)" y="163" font-size="10" text-anchor="middle" :fill="match.found.has(i) ? '#0f766e' : '#b91c1c'">{{ s.toFixed(0) }}</text></g>
                    </svg>
                    <figcaption class="flex flex-wrap gap-x-4 text-xs text-gray-600"><span class="text-teal-700">agree</span><span class="text-red-700">expected, but no peak</span><span class="text-amber-700">peak without an atom</span><span>in ppm, simplified</span></figcaption>
                </figure>
                <p role="status"><b>{{ match.found.size }} of {{ example.expected.length }} signals found, {{ match.left }} of {{ example.peaks.length }} peaks unexplained.</b> {{ example.why }} {{ example.then }}</p>
                <p class="text-gray-600">Consistent means: at least 70% of the signals found, 85% of the peaks explained, and a mean deviation of at most 2 ppm for ¹³C or 0.2 ppm for ¹H. The check finds mix-ups. It does not prove a structure.</p>
            </template>

            <template v-else-if="chapter === 'assign'">
                <p>An assignment says which peak belongs to which atom. It makes your data far more useful to others. It is optional. Try it with anisole: choose a peak, then click its carbon.</p>
                <div class="grid items-center gap-4 sm:grid-cols-2">
                    <ul class="space-y-1">
                        <li v-for="(peak, index) in PEAKS" :key="peak.shift"><button type="button" class="flex w-full items-center gap-2 rounded-md border px-2.5 py-1.5 text-left" :class="chosenPeak === index ? 'border-teal-600 bg-teal-50' : 'border-gray-200 hover:border-teal-600'" :aria-pressed="chosenPeak === index" @click="choosePeak(index)"><b class="w-20 tabular-nums">{{ peak.shift.toFixed(1) }} ppm</b><span v-if="done.has(index)" class="text-green-800">✓ C{{ peak.atoms.map((n) => n + 1).join(', C') }}</span></button></li>
                    </ul>
                    <AtomDrawing class="mx-auto w-full max-w-xs" :structure="ANISOLE" :signals="[]" :assignable="CARBONS" :focus="done.has(chosenPeak) ? { atoms: PEAKS[chosenPeak].atoms } : null" :width="320" :height="220" @keep="answer" />
                </div>
                <p role="status" class="min-h-[1.5rem]" :class="tone">{{ reply }}</p>
                <ul class="list-disc space-y-1 pl-5 text-gray-700">
                    <li>In <b>Assign peaks</b> the program suggests assignments. If they are right, you confirm all of a spectrum with one click.</li>
                    <li>Assignments in NMReDATA, MestReNova or its SDF files in the folder of the sample are read automatically.</li>
                    <li>They are published in nmrXiv together with the sample.</li>
                </ul>
            </template>

            <template v-else>
                <p v-if="limits.can.publications">You choose between two ways:</p>
                <div v-if="limits.can.publications" class="grid gap-2 sm:grid-cols-2">
                    <div class="rounded-md border border-gray-200 p-3"><b>Each sample on its own</b><p class="text-gray-700">Every sample gets a DOI and is public at once.</p></div>
                    <div class="rounded-md border border-gray-200 p-3"><b>As one publication</b><p class="text-gray-700">The samples stand together with title, description, keywords and citation. An embargo is possible: you get the DOIs now, and the data become public on the day you choose.</p></div>
                </div>
                <p v-else>Every sample gets a DOI and is public at once.</p>
                <template v-if="limits.licences.length">
                    <h4 class="font-bold">What may others do with your data?</h4>
                    <div class="flex flex-wrap gap-x-5 gap-y-1">
                        <label v-for="[key, name] in WISHES" :key="key" class="flex items-center gap-2"><input v-model="wishes" type="checkbox" :value="key" class="h-4 w-4 accent-teal-600" /> {{ name }}</label>
                    </div>
                    <p class="rounded-md bg-teal-50 p-2.5 text-teal-950" role="status"><b>{{ shortLicence(advised) }}</b>: {{ advised.about }}</p>
                </template>
                <p><b>After publishing, the data cannot be changed or taken back.</b> You are asked once more before it happens.</p>
                <p class="flex flex-wrap gap-x-4"><a v-for="[page, name] in MORE" :key="page" :href="GUIDES + page" target="_blank" rel="noopener noreferrer" class="text-teal-700 underline">{{ name }} ↗</a></p>
            </template>

            <div class="flex gap-2 border-t border-gray-200 pt-3">
                <button v-if="at" type="button" class="chip" @click="chapter = CHAPTERS[at - 1][0]">‹ {{ CHAPTERS[at - 1][1] }}</button>
                <button v-if="at < CHAPTERS.length - 1" type="button" class="ml-auto rounded-md bg-teal-700 px-3 py-1.5 font-semibold text-white" @click="chapter = CHAPTERS[at + 1][0]">{{ CHAPTERS[at + 1][1] }} ›</button>
                <button v-else type="button" class="ml-auto rounded-md bg-teal-700 px-3 py-1.5 font-semibold text-white" @click="$emit('back')">Upload your spectra</button>
            </div>
        </article>
    </div>
</template>

<script setup>
/** How to get from a folder with spectra to a DOI, with examples to try. Follows nmrXiv's submission guides. */
import { computed, nextTick, reactive, ref, shallowRef, watch } from 'vue';
import AppIcon from './AppIcon.vue';
import AtomDrawing from './AtomDrawing.vue';
import FolderTree from './FolderTree.vue';
import Verdict from './Verdict.vue';
import { ANISOLE, CASES, FORMATS, PEAKS, PUZZLE, ROLES, matched } from './guide.js';
import { GUIDES, shortLicence } from './uploads.js';

const props = defineProps({ limits: { type: Object, required: true } });
defineEmits(['back']);

const CHAPTERS = [['steps', 'How it works'], ['folders', 'Folder structure'], ['data', 'Accepted data'], ['check', 'Quick check'], ['assign', 'Assign peaks'], ['publish', 'Publish']];
const STEPS = [
    ['folders', 'folder', '1. Upload folders', 'One folder per sample, many samples at once'],
    ['check', 'check', '2. Quick check', 'Do spectra and structure agree?'],
    ['assign', 'assigned', '3. Assign peaks', 'Confirm the suggestions or click peak and atom'],
    ['publish', 'upload', '4. Publish', 'Authors, citation and licence, then you get the DOI'],
];
const MORE = [['submission-process', 'Submission process'], ['licenses', 'Licences'], ['embargo', 'Embargo'], ['data-lifecycle', 'Life of the data']];

const chapter = ref('steps');
const at = computed(() => CHAPTERS.findIndex(([key]) => key === chapter.value));
const heading = ref(null);
watch(chapter, async () => {
    await nextTick();
    heading.value.focus({ preventScroll: true });
    heading.value.scrollIntoView({ block: 'nearest' });
});

// Folders
const format = shallowRef(FORMATS[0]);
const role = ref('sample');
const puzzle = reactive(PUZZLE.map((item, id) => ({ ...item, id, at: item.from })));
const solved = computed(() => puzzle.every((p) => p.at === p.goes));
const after = (folder) => ({ 'compound-7': 'compound-8', 'compound-8': 'new folder', 'new folder': 'compound-7' })[folder];
const said = computed(() => (puzzle.some((p) => p.at === 'new folder') ? 'The spectrum in a folder of its own would count as a third sample.' : 'One spectrum lies with the wrong compound. The quick check would warn you.'));

// Data
const data = computed(() => [
    ['Structures', 'A .mol or .sdf file in the folder of the sample, or a .csv table with the name of the folder and SMILES or InChI. You can also draw them here.'],
    ['Assignments', 'NMReDATA (.sdf), MestReNova (.mnova) or its SDF export. Optional.'],
    ['Other files', 'Reports or pictures stay with the sample. They are published only if you say so.'],
    ['Limits', `${props.limits.mostSamples} samples and ${props.limits.mostBatch / 2 ** 30} GB per upload, ${props.limits.mostSample / 2 ** 20} MB per sample.`],
]);

// Check
const example = shallowRef(CASES[0]);
const match = computed(() => matched(example.value));
const x = (shift) => 620 - (shift / 170) * 600;

// Assign
const CARBONS = new Set(PEAKS.flatMap((p) => p.atoms));
const chosenPeak = ref(0);
const done = ref(new Set());
const reply = ref(PEAKS[0].hint);
const tone = ref('text-gray-700');
function choosePeak(index) {
    chosenPeak.value = index;
    reply.value = PEAKS[index].hint;
    tone.value = 'text-gray-700';
}
function answer(choice) {
    const atom = choice?.key.startsWith('atom') ? Number(choice.key.slice(5)) : NaN;
    const peak = PEAKS[chosenPeak.value];
    if (!CARBONS.has(atom)) {
        return;
    }
    if (!peak.atoms.includes(atom)) {
        reply.value = `Not this one. ${peak.hint}`;
        tone.value = 'text-amber-800';

        return;
    }
    done.value.add(chosenPeak.value);
    tone.value = 'text-green-800';
    const next = PEAKS.findIndex((_, n) => !done.value.has(n));
    if (next < 0) {
        reply.value = 'All five peaks are assigned. Equivalent carbons share one peak.';
    } else {
        reply.value = `Right. Next: ${PEAKS[next].shift.toFixed(1)} ppm. ${PEAKS[next].hint}`;
        chosenPeak.value = next;
    }
}

// Publish
const WISHES = [['free', 'Use them without naming me'], ['same', 'Share changes only under the same licence'], ['nc', 'No commercial use']];
const wishes = ref([]);
const advised = computed(() => {
    const has = (wish) => wishes.value.includes(wish);
    const id = has('nc') ? (has('same') ? 'CC-BY-NC-SA-4.0' : 'CC-BY-NC-4.0') : has('same') ? 'CC-BY-SA-4.0' : has('free') ? 'CC0-1.0' : 'CC-BY-4.0';

    return props.limits.licences.find((l) => l.id === id) ?? props.limits.licences[0];
});
watch(wishes, (now, before) => {
    if (now.length > 1 && now.includes('free')) { // both other wishes need a licence that names the author
        wishes.value = before.includes('free') ? now.filter((w) => w !== 'free') : ['free'];
    }
});
</script>
