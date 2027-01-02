/** Who is signed in, where the browser has a login. */
import { ref } from 'vue';

export const NEWCOMER = /^\d{4}-\d{4}-\d{4}-\d{3}[\dX]$/; // an ORCID iD; the same as in the server, app/modules/people.py
export const isNewcomer = (name) => NEWCOMER.test(name);

/** `newcomer`: anybody with an ORCID iD, whose verdicts do not count and who cannot change metadata. */
export const account = ref({ newcomer: false, shown: '', orcid: '' });

export async function loadAccount() {
    const response = await fetch('/auth/me');
    const { shown = '', orcid = '' } = response.ok ? await response.json() : {};
    account.value = { ...account.value, shown, orcid };
}

export async function signOut() {
    await fetch('/auth/logout', { method: 'POST' });
    window.location.reload();
}
