<template>
    <section class="rounded-lg border border-gray-200 bg-white p-3 text-sm" data-tour="account" aria-label="nmrXiv account">
        <div v-if="account" class="flex flex-wrap items-center gap-x-3 gap-y-1">
            <AppIcon name="check" class="text-teal-700" />
            <span class="min-w-0 flex-1">nmrXiv account: <b>{{ account }}</b></span>
            <button type="button" class="font-semibold text-gray-600 underline" :disabled="busy" @click="disconnect">Disconnect</button>
        </div>
        <template v-else>
            <div class="flex flex-wrap items-center gap-x-3 gap-y-2">
                <div class="min-w-0 flex-1 basis-60">
                    <h3 class="font-bold">Connect your nmrXiv account</h3>
                    <p class="text-gray-600">{{ limits.can.connect ? 'You do this once. Sign in to nmrXiv with ORCID or your password, and agree.' : 'You do this once. Samples are published under this account.' }}</p>
                </div>
                <button v-if="limits.can.connect" type="button" class="rounded-md bg-teal-700 px-4 py-2 font-semibold text-white disabled:opacity-50" :disabled="busy" @click="leave">Connect nmrXiv account</button>
            </div>
            <component :is="limits.can.connect ? 'details' : 'div'" class="mt-2">
                <summary v-if="limits.can.connect" class="cursor-pointer text-xs text-gray-600">Use an API token instead</summary>
                <div class="mt-1 flex flex-wrap items-end gap-2">
                    <label class="label min-w-0 flex-1 basis-60">
                        API token
                        <input v-model="token" type="password" autocomplete="off" class="field" spellcheck="false" @keydown.enter.prevent="connect" />
                    </label>
                    <button type="button" class="chip !py-1.5 font-semibold" :disabled="busy || !token.trim()" @click="connect">Connect</button>
                    <InfoTip about="the token" class="mb-1.5">
                        <p>Create one in nmrXiv under <a :href="`${limits.nmrxiv}/user/api-tokens`" target="_blank" rel="noopener noreferrer" class="text-teal-700 underline">API tokens</a>.</p>
                        <p>The server stores it encrypted until you disconnect. It is not shown again.</p>
                    </InfoTip>
                </div>
            </component>
        </template>
        <p v-if="error || limits.trouble" role="alert" class="mt-2 text-red-700">{{ error || limits.trouble }}</p>
    </section>
</template>

<script setup>
/** The nmrXiv account that samples are published under. It is connected once and stays so. */
import { ref } from 'vue';
import AppIcon from './AppIcon.vue';
import InfoTip from './InfoTip.vue';
import { connectNmrXiv, disconnectNmrXiv, leaveForNmrXiv } from './api.js';

const props = defineProps({
    account: { type: String, required: true },
    limits: { type: Object, required: true },
    /** The page of the uploads to come back to. */
    back: { type: String, default: '' },
});
const emit = defineEmits(['account']);

const token = ref('');
const busy = ref(false);
const error = ref('');
async function run(work) {
    busy.value = true;
    error.value = '';
    try {
        await work();
    } catch (e) {
        error.value = e.message;
    } finally {
        busy.value = false;
    }
}
const leave = () => run(async () => window.location.assign((await leaveForNmrXiv(props.back)).url));
const connect = () => run(async () => {
    const { account } = await connectNmrXiv(token.value.trim());
    token.value = '';
    emit('account', account);
});
const disconnect = () => run(async () => {
    await disconnectNmrXiv();
    emit('account', '');
});
</script>
