<template>
    <div v-if="account.shown" class="flex items-center gap-2 text-xs sm:text-sm">
        <span class="max-w-[12rem] truncate text-gray-600" :title="account.orcid ? `ORCID iD ${account.orcid}` : undefined">{{ account.shown }}</span>
        <button type="button" class="font-semibold text-gray-700 hover:text-teal-700" @click="signOut">Sign out</button>
    </div>
</template>

<script setup>
/** Who is signed in, and the way out. */
import { account, signOut } from './account.js';
</script>
