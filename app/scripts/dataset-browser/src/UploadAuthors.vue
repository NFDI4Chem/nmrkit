<template>
    <section class="space-y-2 rounded-lg border border-gray-200 bg-white p-3 text-sm" data-tour="authors">
        <div class="flex flex-wrap items-center gap-2">
            <h3 class="mr-auto font-bold">Authors</h3>
            <span class="text-xs text-gray-600" role="status">{{ note }}</span>
        </div>
        <ol class="space-y-2">
            <li v-for="(author, index) in authors" :key="index" class="rounded-md border border-gray-200 p-2.5">
                <div class="flex items-center gap-1 text-xs font-semibold text-gray-600">
                    <span class="mr-auto">Author {{ index + 1 }}</span>
                    <template v-if="authors.length > 1">
                        <button type="button" class="act" :disabled="!index" :class="{ 'opacity-30': !index }" :aria-label="`Move author ${index + 1} up`" title="Move up" @click="authors.splice(index - 1, 0, ...authors.splice(index, 1))"><AppIcon name="up" /></button>
                        <button type="button" class="act" :aria-label="`Remove author ${index + 1}`" title="Remove" @click="authors.splice(index, 1)"><AppIcon name="close" /></button>
                    </template>
                </div>
                <div class="grid grid-cols-2 gap-2 sm:grid-cols-12">
                    <label class="label col-span-2 sm:col-span-4">ORCID iD <input v-model="author.orcid" class="field" :class="{ '!border-red-500': orcidOf(author.orcid) === null }" placeholder="0000-0000-0000-0000" :aria-invalid="orcidOf(author.orcid) === null" @change="fill(author)" /></label>
                    <label class="label sm:col-span-4">Given name * <input v-model="author.given" class="field" maxlength="100" required /></label>
                    <label class="label sm:col-span-4">Family name * <input v-model="author.family" class="field" maxlength="100" required /></label>
                    <label class="label sm:col-span-2">Title <input v-model="author.title" class="field" maxlength="32" placeholder="Dr." /></label>
                    <label class="label sm:col-span-3">Role
                        <select v-model="author.role" class="field"><option v-for="role in roles" :key="role" :value="role">{{ spaced(role) }}</option></select>
                    </label>
                    <label class="label col-span-2 sm:col-span-3">Email <input v-model="author.email" type="email" class="field" placeholder="Becomes public" maxlength="320" /></label>
                    <label class="label col-span-2 sm:col-span-4">Affiliation <input :value="author.affiliation" class="field" :list="`places-${index}`" maxlength="300" placeholder="Type to search" autocomplete="off" @input="search(author, $event.target.value)" />
                        <datalist :id="`places-${index}`"><option v-for="place in places" :key="place.ror" :value="longName(place)"></option></datalist>
                        <a v-if="author.ror" :href="author.ror" target="_blank" rel="noopener noreferrer" class="font-normal text-teal-700 hover:underline">{{ author.ror.replace('https://', '') }} ↗</a>
                    </label>
                </div>
            </li>
        </ol>
        <button type="button" class="chip flex items-center gap-1" :disabled="authors.length >= 50" @click="authors.push(blankAuthor())"><AppIcon name="plus" />Add author</button>
    </section>
</template>

<script setup>
/** The authors, with the fields that nmrXiv has for them. An ORCID iD fills in the rest, and affiliations come from ROR. */
import { ref } from 'vue';
import AppIcon from './AppIcon.vue';
import { findOrganisations, findPerson } from './api.js';
import { blankAuthor, orcidOf } from './uploads.js';

defineProps({ roles: { type: Array, required: true } });
const authors = defineModel({ type: Array, required: true });

const note = ref('');
const places = ref([]);
const spaced = (role) => role.replace(/(?<=[a-z])(?=[A-Z])/g, ' ');
const longName = ({ name, place }) => (place ? `${name}, ${place}` : name);

async function fill(author) {
    const orcid = orcidOf(author.orcid);
    if (!orcid) {
        return;
    }
    author.orcid = orcid;
    if (author.given && author.family && author.affiliation) {
        return;
    }
    note.value = 'Asking ORCID…';
    try {
        const found = await findPerson(orcid);
        note.value = found ? '' : 'ORCID does not know this iD';
        for (const key of ['given', 'family']) {
            author[key] ||= found?.[key] ?? '';
        }
        if (!author.affiliation && found?.affiliation) {
            Object.assign(author, { affiliation: found.affiliation, ror: found.ror });
        }
    } catch (e) {
        note.value = e.message;
    }
}

let waiting = null;
function search(author, text) {
    const chosen = places.value.find((place) => longName(place) === text);
    if (chosen) {
        Object.assign(author, { affiliation: chosen.name, ror: chosen.ror });
        places.value = [];

        return;
    }
    Object.assign(author, { affiliation: text, ror: '' });
    clearTimeout(waiting);
    if (text.trim().length >= 3) {
        waiting = setTimeout(async () => {
            const found = await findOrganisations(text.trim()).catch(() => []); // it can be typed in
            if (author.affiliation === text) {
                places.value = found;
            }
        }, 300);
    }
}
defineExpose({ fill });
</script>
