import { describe, expect, it, vi } from 'vitest';
import { comparisonOf, doiOf, exportsIn, isBusy, isComparing, isReady, isSubmitted, kindsOf, lackingOf, nameParts, orcidOf, partsOf, sendPart, siteName, submissionOf, tomorrow, wordsOf, working } from '../src/uploads.js';

const file = (text) => new Blob([text]);
const failure = (status, body = {}) => Object.assign(new Error('no'), { status, body });

describe('partsOf', () => {
    it('puts folders into one bundle and leaves zip files as they are', async () => {
        const parts = partsOf([
            { path: 'ä/1/fid', file: file('abc') },
            { path: 'ä/1/acqus', file: file('de') },
            { path: 'more.zip', file: file('zip') },
        ]);
        expect(parts.map((p) => p.name)).toEqual(['more.zip', 'ä']);
        const bytes = new Uint8Array(await parts[1].body.arrayBuffer());
        const text = (from, to) => new TextDecoder().decode(bytes.slice(from, to));
        const length = Number(text(0, 16));
        expect(JSON.parse(text(16, 16 + length))).toEqual([['ä/1/fid', 3], ['ä/1/acqus', 2]]);
        expect(text(16 + length)).toBe('abcde');
    });

    it('leaves out zip files among the spectra of a sample, but not those beside samples', () => {
        const names = (...paths) => partsOf(paths.map((path) => ({ path, file: file('x') }))).map((p) => p.name);
        expect(names('A/1/fid', 'A/1/pdata/1/1r', 'A/export.zip')).toEqual(['A']);
        expect(names('all/A/1/fid', 'all/A/x.nmredata.zip', 'all/B.zip')).toEqual(['B.zip', 'all']);
        expect(names('all/A.zip', 'all/B.zip', 'all/structures.csv')).toEqual(['A.zip', 'B.zip', 'all']);
        expect(names('all/A/1.jdx', 'all/B.zip')).toEqual(['B.zip', 'all']);
        expect(exportsIn(['x.nmredata.zip', 'B.zip'].map((path) => ({ path }))).map((f) => f.path)).toEqual(['x.nmredata.zip']);
        expect(names('x.nmredata.zip')).toEqual([]);
        expect(names('A.zip', '1.jdx')).toEqual(['A.zip', '1.jdx']);
    });
});

describe('sendPart', () => {
    /** A server that keeps what arrives. `troubles` are thrown one after the other, before or after a piece is kept. */
    function server(troubles = [], most = Infinity) {
        let kept = '';
        const calls = { sizes: [], finished: 0 };
        const api = {
            beginPart: vi.fn(async () => ({ part: 1 })),
            sendPiece: vi.fn(async (_batch, _part, at, piece) => {
                calls.sizes.push(piece.size);
                const trouble = troubles.shift();
                if (trouble && !trouble.after) {
                    throw trouble.error;
                }
                if (piece.size > most) {
                    throw failure(413);
                }
                if (at > kept.length) {
                    throw failure(409, { have: kept.length });
                }
                kept = kept.slice(0, at) + (await piece.text());
                if (trouble) {
                    throw trouble.error;
                }

                return { have: kept.length };
            }),
            finishPart: vi.fn(async () => {
                calls.finished += 1;
            }),
        };

        return { api, calls, kept: () => kept };
    }
    const options = (api, more = {}) => ({ piece: 4, api, wait: vi.fn(async () => {}), ...more });

    it('sends all pieces and finishes', async () => {
        const { api, calls, kept } = server();
        const onSent = vi.fn();
        await sendPart('b', { name: 'x', body: file('0123456789') }, options(api, { onSent }));
        expect(kept()).toBe('0123456789');
        expect(calls.finished).toBe(1);
        expect(onSent.mock.calls.flat()).toEqual([4, 8, 10]);
    });

    it('sends a piece again when the server is away or the answer is lost', async () => {
        const { api, kept } = server([{ error: failure(502) }, { error: failure(undefined), after: true }]);
        const onWait = vi.fn();
        await sendPart('b', { name: 'x', body: file('0123456789') }, options(api, { onWait }));
        expect(kept()).toBe('0123456789');
        expect(onWait.mock.calls.flat()).toContain(true);
        expect(onWait.mock.calls.flat().at(-1)).toBe(false);
    });

    it('takes smaller pieces when they are too large, and gives up when that does not help', async () => {
        const body = file('x'.repeat(2_000_000));
        const some = server([], 1_000_000);
        await sendPart('b', { name: 'x', body }, options(some.api, { piece: 2_000_000 }));
        expect(some.calls.sizes).toEqual([2_000_000, 900_000, 900_000, 200_000]);
        const none = server([], 10);
        await expect(sendPart('b', { name: 'x', body }, options(none.api, { piece: 2_000_000 }))).rejects.toThrow();
        expect(none.calls.finished).toBe(0);
    });

    it('goes back to what the server has', async () => {
        const { api, kept } = server();
        let lost = false;
        const { sendPiece } = api;
        api.sendPiece = async (...given) => {
            if (given[2] === 8 && !lost) {
                lost = true;
                throw failure(409, { have: 4 });
            }

            return sendPiece(...given);
        };
        await sendPart('b', { name: 'x', body: file('0123456789') }, options(api));
        expect(kept()).toBe('0123456789');
    });

    it('takes a lost answer to the last step for a yes, but not a first refusal', async () => {
        const { api } = server();
        api.finishPart = vi.fn().mockRejectedValueOnce(failure(502)).mockRejectedValueOnce(failure(404));
        await sendPart('b', { name: 'x', body: file('0') }, options(api));
        api.finishPart = vi.fn().mockRejectedValueOnce(failure(404));
        await expect(sendPart('b', { name: 'x', body: file('0') }, options(api))).rejects.toThrow();
    });

    it('stops when the person stops it', async () => {
        const { api, calls } = server();
        const stopper = new AbortController();
        await expect(sendPart('b', { name: 'x', body: file('0123456789') }, options(api, { signal: stopper.signal, onSent: () => stopper.abort() }))).rejects.toThrow();
        expect(calls).toEqual({ sizes: [4], finished: 0 });
    });
});

describe('the state of a sample', () => {
    const sample = { left_out: false, error: '', has_peaks: true, structure: {}, verdict: 'fits', submission: null, obstacle: '', experiments: [{}] };

    it('says what we are doing', () => {
        expect(working(sample)).toBeNull();
        expect(working({ ...sample, has_peaks: false })).toBe('Reading…');
        expect(working({ ...sample, verdict: '' })).toBe('Checking…');
        expect(working({ ...sample, verdict: '', structure: null })).toBeNull(); // waits for the person
        expect(working({ ...sample, has_peaks: false, error: 'x' })).toBeNull();
        expect(working({ ...sample, has_peaks: false, experiments: [] })).toBeNull(); // a new folder
    });

    it('asks the server again only while something is going on', () => {
        expect(isBusy({ parts: [], samples: [sample] })).toBe(false);
        expect(isBusy({ parts: [{ state: 'waiting' }], samples: [] })).toBe(true);
        expect(isBusy({ parts: [], samples: [{ ...sample, submission: { state: 'sent' } }] })).toBe(true);
        expect(isBusy({ parts: [], samples: [{ ...sample, submission: { state: 'published' } }] })).toBe(false);
    });

    it('takes a failed submission as not submitted', () => {
        expect(isSubmitted({ submission: { state: 'failed' } })).toBe(false);
        expect(isSubmitted({ submission: { state: 'queued' } })).toBe(true);
        expect(isReady({ obstacle: 'Structure missing' })).toBe(false);
    });
});

it('names each kind of spectrum once', () => {
    const of = (nuclei, kind, pulse = '', name = '') => ({ nuclei, kind, pulse, name, dimension: nuclei.length });
    expect(kindsOf({ experiments: [of(['1H'], '1h', 'noesypr1d'), of(['1H'], '1h'), of(['13C'], 'dept', 'dept'), of(['1H', '13C'], 'hsqc', 'hsqcedetgpsisp2.3')] })).toEqual(['¹H ×2', '¹³C DEPT', 'HSQC']);
    expect(kindsOf({ experiments: [of(['1H'], '1h', '', '1h.dx'), of(['1H'], '1h', '', '1h.fid.dx'), of(['13C'], '13c', '', '13c.fid.dx')] })).toEqual(['¹H', '¹³C']);
});

it('reads names, ORCID iDs and DOIs', () => {
    expect(nameParts('Erika Maria Mustermann')).toEqual({ given: 'Erika Maria', family: 'Mustermann' });
    expect(nameParts('')).toEqual({ given: '', family: '' });
    expect(orcidOf('https://orcid.org/0000-0002-1825-0097')).toBe('0000-0002-1825-0097');
    expect(orcidOf('0000-0002-1694-233x')).toBe('0000-0002-1694-233X');
    expect(orcidOf('0000-0002-1825-0098')).toBeNull();
    expect(orcidOf(' ')).toBe('');
    expect(doiOf('https://doi.org/10.1021/acs.joc.1c00001')).toBe('10.1021/acs.joc.1c00001');
    expect(doiOf('joc 1')).toBeNull();
});

it('says when samples go to a test site', () => {
    expect(siteName('https://nmrxiv.org')).toBe('nmrXiv');
    expect(siteName('https://dev.nmrxiv.org/')).toBe('the nmrXiv test site dev.nmrxiv.org');
});

it('compares the samples once all are checked', () => {
    const batch = (ours, doi = '', sample = { has_peaks: true, structure: {}, verdict: 'fits', experiments: [{}] }) => ({ ours, doi, parts: [], samples: [sample] });
    expect([batch(null), batch(null, '', { has_peaks: false, experiments: [{}] }), batch(0), { ...batch(null), samples: [] }].map(isComparing)).toEqual([true, false, false, false]);
    expect([batch(null), batch(0), batch(0, '10.1/x'), batch(1, '10.1/x')].map(comparisonOf)).toEqual([
        'Comparing the samples…', '', 'The dataset has no checked samples from this article', 'Compared with 1 sample of the dataset',
    ]);
    const failed = { ...batch(null), not_compared: true };
    expect([isComparing(failed), comparisonOf(failed)]).toEqual([false, 'The samples could not be compared with each other. This is tried again.']);
});

describe('a submission', () => {
    const now = new Date('2027-01-02T12:00:00Z');
    const ada = { title: '', given: 'Ada', family: 'Lovelace', email: '', orcid: '', role: 'Researcher', affiliation: '', ror: '' };
    const paper = { title: 'On anisole', authors: 'Lovelace A', text: '', doi: '' };
    const form = (more = {}) => ({ publish_as: 'samples', name: '', description: '', keywords: '', authors: [ada], citations: [], licence: 'CC-BY-4.0', embargo: false, release_date: '', extras: false, ...more });
    const whole = { publish_as: 'project', name: 'Ethers', description: 'Two samples of anisole', keywords: 'ethers, Ethers; NMR', citations: [paper] };
    const lacks = (more) => lackingOf(form(more), { account: 'Ada', now });

    it('asks for what nmrXiv needs', () => {
        expect(lacks()).toEqual([]);
        expect(lackingOf(form(), { account: '', terms: false, now })).toHaveLength(2);
        expect(lacks({ licence: '', authors: [{ ...ada, given: ' ' }] })).toEqual(['the names of the authors', 'a licence']);
        expect(lacks({ publish_as: 'project' })).toHaveLength(4);
        expect(lacks(whole)).toEqual(['the DOI of each citation, or an embargo']);
        expect(lacks({ ...whole, citations: [{ ...paper, doi: 'https://doi.org/10.1021/x' }] })).toEqual([]);
        expect(lacks({ ...whole, embargo: true, release_date: '2027-01-02' })).toEqual(['a release date in the future']);
        expect(lacks({ ...whole, embargo: true, release_date: tomorrow(now) })).toEqual([]);
    });
    it('is sent without what belongs to the other way of publishing', () => {
        expect(wordsOf('a, b;A\n ,c')).toEqual(['A', 'b', 'c']);
        expect(submissionOf(form({ ...whole, publish_as: 'samples', embargo: true, release_date: '2027-02-01' }), ['S001'])).toMatchObject({ name: '', release_date: null, samples: ['S001'] });
        expect(submissionOf(form({ ...whole, embargo: true, release_date: '2027-02-01' }), ['S001'])).toMatchObject({ name: 'Ethers', release_date: '2027-02-01', keywords: ['Ethers', 'NMR'] });
    });
});
