/** The work of assigning the peaks of one 1D spectrum to atoms. Every change is saved at once. */
import { computed, ref, shallowRef, watch } from 'vue';
import { assignableSpectra } from './ahead.js';
import { loadAssignments, saveAssignments } from './api.js';
import { SAME_PEAK, assignable as assignableIn, peaksToAssign, pickPeaks, toggled, topBetween } from './users.js';

const FIELDS = ['spectrum', 'nucleus', 'shift', 'atoms', 'confirms'];

const rounded = (shift) => Number(shift.toFixed(4)); // as it is saved, so that a row keeps its shift

/**
 * @param {object} page
 * @param {string} page.compound its id
 * @param {() => string} page.me the name under which the server saves
 * @param {import('vue').Ref} page.assigned from the server; what is saved is put in here
 * @param {import('vue').Ref} page.samples the samples to choose spectra from
 * @param {import('vue').Ref} page.spectrum the one on the screen, if it is alone
 * @param {import('vue').Ref} page.prepared what NMRium shows of it
 * @param {(users: boolean) => void} page.onSaved whether anybody has assigned something now
 * @param {(compound: string) => Promise} [page.load] and page.storeIn: where the assignments are kept, if not with the compounds of the dataset
 */
export function useAssigning({ compound, me, assigned, samples, spectrum, prepared, onSaved, load = loadAssignments, storeIn = saveAssignments }) {
    const error = ref(null);
    const saving = ref(0);
    const activeShift = ref(null); // the peak whose atoms are being chosen
    const pointedAt = shallowRef([]); // peaks that the program did not find
    let last = Promise.resolve();

    const spectra = computed(() => (assigned.value?.molfile ? assignableSpectra(samples.value) : []));
    const current = computed(() => (spectra.value.includes(spectrum.value) ? spectrum.value : null));
    const onScreen = computed(() => (current.value && prepared.value?.state.data.spectra.find((s) => s.info.dimension === 1)) || null);
    const picked = computed(() => (onScreen.value ? pickPeaks(onScreen.value).map(rounded) : []));
    const fileOf = (sample) => assigned.value.users.find((u) => u.sample === sample && u.person === me());
    const mine = computed(() => (current.value && fileOf(current.value.sample)?.assignments) || []);
    const others = computed(() => assigned.value.users.filter((u) => u.sample === current.value?.sample && u.person !== me()));
    const lost = computed(() => (current.value && fileOf(current.value.sample)?.lost) || 0);
    const rows = computed(() => (onScreen.value ? peaksToAssign(current.value, [...picked.value, ...pointedAt.value], mine.value, assigned.value.signals) : []));
    const unconfirmed = computed(() => rows.value.filter((row) => !row.mine && row.automatic.length));
    const active = computed(() => rows.value.find((row) => row.shift === activeShift.value) ?? null);
    const assignable = computed(() => (current.value && assigned.value?.molfile ? assignableIn(assigned.value.molfile, current.value.nuclei) : null));
    /** What a row lights up in the structure and in the spectrum. */
    const focusOf = (row) => {
        const atoms = row.mine?.atoms ?? row.automatic;
        const origin = row.mine || !row.automatic.length ? 'user' : 'quick check';

        return { key: `peak ${row.shift}`, atoms, signals: [{ sample: current.value.sample, nucleus: current.value.nuclei, shift: row.shift, atoms, origin, status: 'good' }] };
    };
    const focus = computed(() => (active.value ? focusOf(active.value) : null));

    watch(current, () => {
        activeShift.value = null;
        pointedAt.value = [];
        error.value = null;
    });

    function put(sample, change) {
        const file = { sample, person: me(), updated: '', lost: 0, assignments: [], ...fileOf(sample), ...change };
        assigned.value = { ...assigned.value, users: [...assigned.value.users.filter((u) => u.sample !== sample || u.person !== me()), file] };
    }

    /** Saved one after the other, because each save names the one before it. */
    function save(assignments) {
        const { sample } = current.value;
        put(sample, { assignments });
        error.value = null;
        saving.value += 1;
        last = last.then(async () => {
            try {
                if (error.value) {
                    return; // the save before this one failed, and the page shows what is stored
                }
                const { updated, assignments: now } = fileOf(sample);
                const saved = await storeIn(compound, sample, {
                    updated,
                    molfile: assigned.value.molfile,
                    assignments: now.map((a) => Object.fromEntries(FIELDS.map((name) => [name, a[name]]))),
                });
                put(sample, { updated: saved.updated });
                onSaved(assigned.value.users.some((u) => u.assignments.length));
            } catch (e) {
                error.value = `Not saved. ${e.message}`;
                assigned.value = await load(compound).catch(() => assigned.value);
            } finally {
                saving.value -= 1;
            }
        });
    }

    function set(row, atoms, confirms = '') {
        const { path, nuclei: nucleus } = current.value;
        const rest = mine.value.filter((a) => a !== row.mine);
        save(atoms ? [...rest, { spectrum: path, nucleus, shift: row.shift, atoms, confirms }] : rest);
    }

    return {
        spectra,
        spectrum: current,
        rows,
        others,
        lost,
        active,
        assignable,
        focus,
        focusOf,
        error,
        saving,
        activate: (row) => (activeShift.value = row.shift === activeShift.value ? null : row.shift),
        /** A click on the spectrum: the peak there is next. */
        pick([a, b]) {
            if (!onScreen.value) {
                return;
            }
            const top = rounded(topBetween(onScreen.value, a, b));
            const [low, high] = [Math.min(a, b), Math.max(a, b)];
            const known = rows.value.filter((r) => r.shift >= low && r.shift <= high).sort((r, s) => Math.abs(r.shift - top) - Math.abs(s.shift - top))[0];
            if (!known) {
                pointedAt.value = [...pointedAt.value, top];
            }
            activeShift.value = known?.shift ?? top;
        },
        clickAtom(atom, alone) {
            if (!active.value || !assignable.value.has(atom)) {
                return;
            }
            const atoms = toggled(active.value.mine?.atoms ?? [], atom, assigned.value.groups, alone).filter((n) => assignable.value.has(n));
            set(active.value, atoms.length ? atoms : null);
        },
        confirm: (row) => set(row, row.automatic, 'automatic'),
        /** All that the program found and the person has said nothing about. */
        confirmAll() {
            const { path, nuclei: nucleus } = current.value;
            save([...mine.value, ...unconfirmed.value.map((row) => ({ spectrum: path, nucleus, shift: row.shift, atoms: row.automatic, confirms: 'automatic' }))]);
        },
        unconfirmed,
        /** Nobody's atoms: says that the automatic assignment is wrong. */
        reject: (row) => set(row, []),
        remove: (row) => set(row, null),
    };
}
