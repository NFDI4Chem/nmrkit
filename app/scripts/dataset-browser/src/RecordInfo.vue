<template>
    <section class="space-y-4 text-sm">
        <template v-if="showNames && (unknown || metadata.molecules.length > 1)">
            <div v-for="molecule in metadata.molecules" :key="molecule.id" class="space-y-1 border-b border-gray-100 pb-4">
                <div v-if="molecule.smiles" class="flex justify-center" v-html="structureSvg(molecule.smiles, 240, 140)"></div>
                <p v-if="molecule.name" class="font-semibold [overflow-wrap:anywhere]">{{ molecule.name }}</p>
                <p v-if="molecule.molecularFormula" class="text-gray-700">
                    {{ formatFormula(molecule.molecularFormula) }}{{ molecule.molecularWeight ? ` · ${Math.round(molecule.molecularWeight * 100) / 100} g/mol` : '' }}
                </p>
                <p v-if="molecule.inChIKey" class="break-all font-mono text-xs text-gray-600">{{ molecule.inChIKey }}</p>
                <p v-if="molecule.description" class="text-xs text-gray-600">{{ molecule.description }}</p>
            </div>
        </template>

        <p v-if="showNames && metadata.description" class="max-h-60 overflow-y-auto whitespace-pre-wrap text-gray-700">{{ metadata.description }}</p>

        <div>
            <h4 class="font-bold">Authors</h4>
            <ul v-if="metadata.authors.length" class="mt-1 space-y-1.5">
                <li v-for="author in metadata.authors" :key="author.name">
                    {{ author.name }}
                    <a v-if="webLink(author.orcid)" :href="webLink(author.orcid)" class="text-xs text-teal-700 underline" v-bind="external">ORCID</a>
                    <span v-if="author.role || author.affiliation" class="block text-xs text-gray-500">
                        {{ [author.role, affiliation(author)].filter(Boolean).join(', ') }}
                    </span>
                </li>
            </ul>
            <p v-else class="mt-1" :class="{ 'text-gray-500': !known.credit }">{{ known.credit || 'Not recorded' }}</p>
        </div>

        <template v-if="showNames">
            <div v-if="doi || webLink(metadata.url)">
                <h4 class="font-bold">Published record</h4>
                <a v-if="doi" :href="`https://doi.org/${doi}`" class="mt-1 block break-all text-teal-700 underline" v-bind="external">{{ doi }}</a>
                <a v-if="webLink(metadata.url)" :href="webLink(metadata.url)" class="mt-1 block break-all text-teal-700 underline" v-bind="external">{{ metadata.url }}</a>
            </div>
            <div v-if="metadata.citations.length">
                <h4 class="font-bold">Publications</h4>
                <p v-for="citation in metadata.citations" :key="citation.title" class="mt-1">
                    <a v-if="webLink(citation.url)" :href="webLink(citation.url)" class="text-teal-700 underline" v-bind="external">{{ citation.title }}</a>
                    <template v-else>{{ citation.title }}</template>
                    <span v-if="citation.authors" class="block text-xs text-gray-500">{{ citation.authors }}</span>
                </p>
            </div>
            <p v-if="metadata.keywords.length" class="text-gray-700"><span class="font-bold">Keywords</span> {{ metadata.keywords.join(', ') }}</p>
            <!-- The viewer's citation styles write "nmrXiv" as the publisher. -->
            <CitationCard
                v-if="metadata.publisher === 'nmrXiv'"
                :title="metadata.sampleName"
                :authors="metadata.authors"
                :doi="doi"
                :url="webLink(metadata.url)"
                :date="metadata.releaseDate"
                :publisher="metadata.publisher"
            />
        </template>

        <div>
            <h4 class="font-bold">Licence</h4>
            <p class="mt-1">
                <a v-if="webLink(metadata.license)" :href="webLink(metadata.license)" class="text-teal-700 underline" v-bind="external">{{ metadata.licenseName || metadata.license }}</a>
                <span v-else :class="{ 'text-gray-500': !licence }">{{ licence || 'Not recorded' }}</span>
            </p>
            <p v-if="known.sharing" class="text-xs text-amber-800 first-letter:uppercase">{{ known.sharing }}</p>
        </div>
    </section>
</template>

<script setup>
import { computed } from 'vue';
import CitationCard from '@viewer/components/CitationCard.vue';
import { formatFormula } from '@viewer/bag/chem.js';
import { normalizeDoi } from '@viewer/bag/citation.js';
import { webLink } from './bag.js';
import { structureSvg } from './structure.js';

const props = defineProps({
    /** From the viewer's loadBagMetadata. */
    metadata: { type: Object, required: true },
    /** The sample in the tables, which know the licence and authors also where an older bag does not. */
    known: { type: Object, default: () => ({}) },
    /** Whether the compound is not known, so that the page does not name what the bag says. */
    unknown: { type: Boolean, default: false },
    /** Whether the person wants to see what the compound is. */
    showNames: { type: Boolean, default: true },
});

const external = { target: '_blank', rel: 'noopener noreferrer' };
const doi = computed(() => normalizeDoi(props.metadata.doi || props.known.doi));
const licence = computed(() => props.metadata.licenseName || props.known.licence);
const affiliation = ({ affiliation: value }) => (typeof value === 'object' ? value?.name : value);
</script>
