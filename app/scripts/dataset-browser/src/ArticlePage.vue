<template>
    <main ref="page" class="min-w-0 flex-1 bg-white px-4 pb-20 pt-6 lg:overflow-y-auto">
        <div class="mx-auto grid max-w-6xl gap-x-12 lg:grid-cols-[15rem_minmax(0,48rem)]">
            <nav class="hidden self-start text-sm lg:sticky lg:top-0 lg:block" aria-label="Contents">
                <p class="mb-2 font-bold">Contents</p>
                <ol class="space-y-1 border-l border-gray-200">
                    <li v-for="s in chapters" :key="s.id"><a :href="`#${address}/${s.id}`" class="-ml-px block border-l-2 py-0.5 pl-3 hover:text-teal-700" :class="here === s.id ? 'border-teal-600 font-semibold text-teal-700' : 'border-transparent text-gray-600'" :aria-current="here === s.id ? 'location' : undefined" @click.prevent="jump(s.id)">{{ s.number }} {{ s.name }}</a></li>
                </ol>
                <a href="#prediction" class="mt-5 inline-block rounded-md bg-teal-600 px-3 py-1.5 font-semibold text-white hover:bg-teal-700">Predict a structure</a>
            </nav>

            <article class="min-w-0 text-[0.9375rem] leading-relaxed text-gray-800">
                <header>
                    <h2 class="text-2xl font-bold leading-tight text-gray-900 sm:text-3xl">{{ article.title }}</h2>
                    <p class="mt-3 text-sm text-gray-600">State of 2 January 2027. Not peer reviewed.</p>
                    <a href="#prediction" class="mt-3 inline-block rounded-md bg-teal-600 px-3 py-1.5 text-sm font-semibold text-white hover:bg-teal-700 lg:hidden">Predict a structure</a>
                </header>

                <section id="abstract" class="mt-6 rounded-lg border border-gray-200 bg-gray-50 p-4 sm:p-5" aria-labelledby="h-abstract">
                    <h3 id="h-abstract" class="mb-1.5 font-bold text-gray-900">Abstract</h3>
                    <p v-for="(block, i) in article.abstract" :key="i"><InlineText :parts="block.parts" @jump="jump" /></p>
                </section>

                <details class="mt-4 rounded-lg border border-gray-200 px-4 py-2 text-sm lg:hidden">
                    <summary class="cursor-pointer font-bold">Contents</summary>
                    <ol class="mt-2 space-y-1.5"><li v-for="s in chapters" :key="s.id"><a :href="`#${address}/${s.id}`" class="text-teal-700" @click.prevent="jump(s.id)">{{ s.number }} {{ s.name }}</a></li></ol>
                </details>

                <section v-for="s in article.sections" :key="s.id" :aria-labelledby="`h-${s.id}`">
                    <component :is="s.level > 2 ? 'h4' : 'h3'" :id="s.id" class="scroll-mt-4 text-gray-900" :class="s.level > 2 ? 'mb-2 mt-7 text-base font-bold' : 'mb-3 mt-10 border-b border-gray-200 pb-1.5 text-xl font-bold'"><span :id="`h-${s.id}`">{{ s.number }} {{ s.name }}</span></component>
                    <template v-for="(block, i) in s.blocks" :key="i">
                        <p v-if="block.type === 'p'" class="my-3"><InlineText :parts="block.parts" @jump="jump" /></p>
                        <component :is="block.type" v-else-if="block.items" class="my-3 space-y-1.5 pl-6" :class="block.type === 'ol' ? 'list-decimal' : 'list-disc'">
                            <li v-for="(item, n) in block.items" :key="n"><InlineText :parts="item" @jump="jump" /></li>
                        </component>
                        <figure v-else-if="block.type === 'figure'" :id="`figure-${block.name}`" class="my-6 scroll-mt-4 rounded-lg border border-gray-200">
                            <div class="p-4 leading-normal"><ArticleFigure :name="block.name" :table="table" :waiting="waiting" /></div>
                            <figcaption class="border-t border-gray-200 bg-gray-50 px-4 py-2.5 text-sm leading-normal text-gray-700"><b class="text-gray-900">Figure {{ block.number }}.</b> <InlineText :parts="block.parts" @jump="jump" /></figcaption>
                        </figure>
                        <figure v-else :id="`table-${block.number}`" class="my-6 scroll-mt-4">
                            <figcaption class="mb-2 text-sm leading-normal text-gray-700"><b class="text-gray-900">Table {{ block.number }}.</b> <InlineText :parts="block.parts" @jump="jump" /></figcaption>
                            <div class="overflow-x-auto border-y-2 border-gray-700">
                                <table class="w-full text-left text-[0.8125rem] leading-snug tabular-nums" :class="block.head.length > 3 ? 'stacked block sm:table' : ''">
                                    <thead class="border-b border-gray-400 align-bottom text-gray-900"><tr><th v-for="(cell, n) in block.head" :key="n" scope="col" class="py-1.5 pr-3 font-semibold last:pr-0"><InlineText :parts="cell" @jump="jump" /></th></tr></thead>
                                    <tbody class="align-top"><tr v-for="(row, r) in block.rows" :key="r" class="border-t border-gray-100 first:border-0"><td v-for="(cell, n) in row" :key="n" class="py-1.5 pr-3 last:pr-0" :class="{ 'font-medium text-gray-900': !n }"><span v-if="n && block.head.length > 3" class="text-gray-500 sm:hidden" aria-hidden="true"><InlineText :parts="block.head[n]" @jump="jump" />: </span><InlineText :parts="cell" @jump="jump" /></td></tr></tbody>
                                </table>
                            </div>
                        </figure>
                    </template>
                    <ol v-if="s.id === 'references'" class="space-y-1.5 text-sm leading-normal">
                        <li v-for="r in article.references" :id="`reference-${r.number}`" :key="r.number" class="grid scroll-mt-4 grid-cols-[2rem_minmax(0,1fr)]"><span class="tabular-nums text-gray-600">[{{ r.number }}]</span><span><InlineText :parts="r.parts" /></span></li>
                    </ol>
                </section>
            </article>
        </div>
    </main>
</template>

<script setup>
/** The article on how shifts are predicted. Its text is in article/prediction.md. */
import { computed, nextTick, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue';
import ArticleFigure from './ArticleFigure.vue';
import InlineText from './InlineText.js';
import { loadAboutPrediction } from './api.js';
import { readArticle } from './article.js';
import source from './article/prediction.md?raw';

const props = defineProps({
    /** The address of this page. */
    address: { type: String, required: true },
    /** The part to show, such as section-5. */
    part: { type: String, default: '' },
});

const article = readArticle(source);
const chapters = article.sections.filter(({ level }) => level === 2);

const page = ref(null);
const table = shallowRef(null);
const waiting = ref(true);
const here = ref('');
const wanted = computed(() => props.part);
let watcher = null;

const show = (id) => page.value?.querySelector(`#${CSS.escape(id)}`)?.scrollIntoView();

/** Jumps keep their own address, so that the back button returns to where the reader was. */
function jump(id) {
    if (id === props.part) {
        show(id);
    } else {
        window.location.hash = `${props.address}/${id}`;
    }
}

watch(wanted, async (id) => {
    await nextTick();
    if (id) {
        show(id);
    }
});

onMounted(async () => {
    watcher = new IntersectionObserver((seen) => (here.value = seen.find((e) => e.isIntersecting)?.target.id ?? here.value), { rootMargin: '0px 0px -75% 0px' });
    chapters.forEach(({ id }) => watcher.observe(page.value.querySelector(`#${CSS.escape(id)}`)));
    try {
        const about = await loadAboutPrediction();
        table.value = about.table?.tests ? about.table : null;
    } catch {
        table.value = null; // the article can be read without
    } finally {
        waiting.value = false;
    }
    await nextTick();
    if (props.part) {
        show(props.part);
    }
});
onBeforeUnmount(() => watcher?.disconnect());
</script>

<style scoped>
/* On a phone each row of a wide table stands as a block, with the names of the columns in it. */
@media (max-width: 639px) {
    .stacked thead {
        @apply sr-only;
    }
    .stacked tbody,
    .stacked tr {
        @apply block;
    }
    .stacked tr {
        @apply border-gray-300 py-2;
    }
    .stacked td {
        @apply block py-0.5 pr-0;
    }
}
</style>
