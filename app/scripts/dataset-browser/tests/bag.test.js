import { describe, expect, it, vi } from 'vitest';
import { loadBagMetadata } from '@viewer/bag/metadata.js';
import { validateBag } from '@viewer/bag/validate.js';
import { prepareLocalNmriumFiles } from '@viewer/nmrium/loadLocal.js';
import { loadSeveral } from '../src/api.js';
import { descriptionOf, experimentPath, experimentsOf, fetchTogether, hasBoth, onlyExperiment, onlyStored, remoteBag, webLink, withoutPictures, withoutRaw, withoutTuning, withoutUnread, isNeutral, kindOfInfo } from '../src/bag.js';

const id = 'N2345678A';
const bagWith = (contents, fetched = []) =>
    remoteBag(
        id,
        Object.entries(contents).map(([path, text]) => ({ path, size: text.length })),
        async (path) => {
            fetched.push(path);

            return new Blob([contents[path]]);
        },
    );
const paths = (bag) => bag.entries.map((e) => e.path);
const variable = (name, value) => ({ name, value });

const files = {
    'bagit.txt': 'BagIt-Version: 1.0\n',
    [`data/${id}/1/fid`]: 'a',
    [`data/${id}/1/pdata/1/1r`]: 'b',
    [`data/${id}/2/pdata/1/1r`]: 'c',
    [`data/${id}/10/fid`]: 'd',
    [`data/${id}/jcamp/1.jdx`]: 'e',
    [`data/${id}/nmrxiv-meta/bio-schema.json`]: JSON.stringify({
        name: id,
        hasPart: [
            {
                name: 'first',
                description: `${id}/1`,
                variableMeasured: [
                    variable('acquisition nucleus', ['1H', '13C']),
                    variable('NMR spectrum by dimensionality', 2),
                    variable('nuclear magnetic resonance pulse sequence', 'hsqcedetgpsisp2.3'),
                ],
            },
            { name: 'as in nmrXiv', description: '2', variableMeasured: [variable('acquisition nucleus', ['13C'])] },
            { name: 'export', description: `${id}/jcamp/1.jdx`, variableMeasured: [] },
            { name: 'gone', description: `${id}/99`, variableMeasured: [] },
        ],
    }),
};

describe('experiments', () => {
    it('selects the files of one experiment and not those of another pdata/1', () => {
        const bag = bagWith(files);
        expect(paths(onlyExperiment(bag, `${id}/1`))).toEqual([`data/${id}/1/fid`, `data/${id}/1/pdata/1/1r`]);
        expect(paths(onlyExperiment(bag, `${id}/jcamp/1.jdx`))).toEqual([`data/${id}/jcamp/1.jdx`]);
    });

    it('finds an experiment given with or without its sample folder', () => {
        const bag = bagWith(files);
        expect(experimentPath(bag, `${id}/1`)).toBe(`${id}/1`);
        expect(experimentPath(bag, '2')).toBe(`${id}/2`);
        expect(experimentPath(bag, '99')).toBeNull();
    });

    it('names spectra from bio-schema.json', async () => {
        const bag = bagWith(files);
        const { datasets } = await loadBagMetadata(bag);
        expect(experimentsOf(bag, datasets).map((e) => [e.title, e.path, e.place])).toEqual([
            ['1H-13C HSQC', `${id}/1`, '1'],
            ['13C', `${id}/2`, '2'],
            ['Spectrum', `${id}/jcamp/1.jdx`, 'jcamp/1.jdx'],
            ['Spectrum', null, `${id}/99`],
        ]);
    });

    it('marks the spectra that NMRium cannot open', async () => {
        const bag = bagWith(files);
        const { datasets } = await loadBagMetadata(bag);
        const closed = (list) => experimentsOf(bag, datasets, list).filter((e) => e.closed).map((e) => e.place);
        expect(closed('2;jcamp/1.jdx')).toEqual(['2', 'jcamp/1.jdx']);
        expect(closed('10')).toEqual([]);
        expect(closed(undefined)).toEqual([]);
    });

    it('marks a combined measurement that was not separated', () => {
        const bag = bagWith(files);
        const dataset = (folder) => ({ folder, variables: [variable('nuclear magnetic resonance pulse sequence', 'noah3_BSD++.nus'), variable('nmr spectrum by dimensionality', '2')] });
        const found = experimentsOf(bag, [dataset(`${id}/1`), dataset(`${id}/10`)]);
        expect(found.map((e) => [e.technique, e.unsplit])).toEqual([['NOAH', false], ['NOAH', true]]);
    });

    it('leaves out the raw signal only if there is a processed spectrum', () => {
        const bag = bagWith(files);
        const both = onlyExperiment(bag, `${id}/1`);
        const raw = onlyExperiment(bag, `${id}/10`);
        expect([hasBoth(both), hasBoth(raw)]).toEqual([true, false]);
        expect(paths(withoutRaw(both))).toEqual([`data/${id}/1/pdata/1/1r`]);
        expect(paths(withoutRaw(raw))).toEqual([`data/${id}/10/fid`]);
    });

    it('takes peaks only from the same experiment', () => {
        const stored = (folder, count) => ({ selector: { files: [`/x.zip/${folder}/pdata/1/1r`] }, peaks: { values: Array(count).fill({}) } });
        const nmrium = { nmriumState: { data: { spectra: [stored(`${id}/1`, 1), stored(`${id}/2`, 2), stored(`${id}/10`, 0)] } } };
        expect(onlyStored(nmrium, `${id}/1`).nmriumState.data.spectra).toHaveLength(1);
        expect(onlyStored(nmrium, `${id}/1`).nmriumState.data.spectra[0].peaks.values).toHaveLength(1);
        expect(onlyStored(nmrium, `${id}/10`)).toBeNull();
        expect(onlyStored(null, `${id}/1`)).toBeNull();
    });
});

describe('remote files', () => {
    it('are fetched once, when first read, and again after a failure', async () => {
        const fetched = [];
        const bag = bagWith(files, fetched);
        expect(fetched).toEqual([]);
        await bag.byPath.get('bagit.txt').getBlob();
        await bag.byPath.get('bagit.txt').getBlob();
        expect(fetched).toEqual(['bagit.txt']);

        let calls = 0;
        const flaky = remoteBag(id, [{ path: 'a', size: 1 }], async () => {
            calls += 1;
            if (calls === 1) {
                throw new Error('offline');
            }

            return new Blob(['a']);
        });
        await expect(flaky.entries[0].getBlob()).rejects.toThrow('offline');
        expect(await (await flaky.entries[0].getBlob()).text()).toBe('a');
    });

    it('can be checked by the BagIt viewer', async () => {
        const good = {
            'bagit.txt': 'BagIt-Version: 1.0\n',
            // printf a | sha256sum
            'manifest-sha256.txt': 'ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb  data/a\n',
            'data/a': 'a',
        };
        expect((await validateBag(bagWith(good))).valid).toBe(true);
        expect((await validateBag(bagWith({ ...good, 'data/a': 'b' }))).valid).toBe(false);
    });

    it('open in NMRium', async () => {
        const jdx = [
            '##TITLE=x', '##JCAMP-DX=5.00', '##DATA TYPE=NMR SPECTRUM', '##DATA CLASS=XYDATA', '##ORIGIN=x', '##OWNER=x',
            '##.OBSERVE FREQUENCY=600', '##.OBSERVE NUCLEUS=^1H', '##XUNITS=HZ', '##YUNITS=ARBITRARY UNITS', '##XFACTOR=1',
            '##YFACTOR=1', '##FIRSTX=600', '##LASTX=0', '##DELTAX=-200', '##NPOINTS=4', '##FIRSTY=1',
            '##XYDATA=(X++(Y..Y))', '600 1 5 9 2', '##END=', '',
        ].join('\n');
        const bag = bagWith({ [`data/${id}/jcamp/1.jdx`]: jdx });
        const { state, warnings } = await prepareLocalNmriumFiles(onlyExperiment(bag, `${id}/jcamp/1.jdx`), null);
        expect(warnings).toEqual([]);
        expect(state.data.spectra).toHaveLength(1);
        expect(state.data.spectra[0].info.nucleus).toBe('1H');
    });
});

it('follows only links to web pages', () => {
    expect(webLink('https://nmrxiv.org/S1')).toBe('https://nmrxiv.org/S1');
    expect(webLink('javascript:alert(1)')).toBeNull();
    expect(webLink(undefined)).toBeNull();
});

it('leaves out preview pictures', () => {
    const bag = bagWith({ [`data/${id}/nmrxiv-meta/images/1.png`]: 'a', [`data/${id}/nmrxiv-meta/bio-schema.json`]: '{}' });
    expect(paths(withoutPictures(bag))).toEqual([`data/${id}/nmrxiv-meta/bio-schema.json`]);
});

it('does not call a 1D spectrum with solvent suppression a NOESY', () => {
    const title = (pulse, dimension) =>
        experimentsOf(bagWith({}), [
            {
                folder: '1',
                variables: [
                    variable('acquisition nucleus', ['1H']),
                    variable('nmr spectrum by dimensionality', dimension),
                    variable('nuclear magnetic resonance pulse sequence', pulse),
                ],
            },
        ])[0].title;
    expect(title('noesypr1d', 1)).toBe('1H');
    expect(title('noesygpph', 2)).toBe('1H NOESY');
    expect(title('dept135', 1)).toBe('1H DEPT');
});

it('marks spectra with a doubtful phase', async () => {
    const bag = bagWith(files);
    const { datasets } = await loadBagMetadata(bag);
    expect(experimentsOf(bag, datasets, '', '2').filter((e) => e.doubtful).map((e) => e.place)).toEqual(['2']);
});

it('knows folder names that could tell the compound', () => {
    expect(['1', '10_1h', '12_dept135', '3_hsqc_2', 'jcamp/2.jdx', 'jeol/1.jdf'].every(isNeutral)).toBe(true);
    expect(['anethol_104_46_1', '1_menthol', 'anethol/1', '1/ethanol.jdx'].some(isNeutral)).toBe(false);
});

describe('fetching the files of a bag', () => {
    const list = ['a/1/fid', 'a/1/acqus'].map((path) => ({ path, size: 1 }));

    it('asks once for several files, and not again for those it has', async () => {
        const single = vi.fn(async (path) => new Blob([path]));
        const several = vi.fn(async (wanted) => wanted.map((path) => new Blob([path])));
        const bag = remoteBag(id, list, single);
        await bag.entries[0].getBlob();
        await fetchTogether(bag.entries, several);
        await fetchTogether(bag.entries, several);
        expect(several.mock.calls).toEqual([[[`${id}/a/1/acqus`]]]);
        expect(await (await bag.entries[1].getBlob()).text()).toBe(`${id}/a/1/acqus`);
        expect(single).toHaveBeenCalledTimes(1);
    });

    it('asks again after a failure', async () => {
        const several = vi.fn().mockRejectedValueOnce(new Error('no answer')).mockResolvedValueOnce([new Blob(['x']), new Blob(['y'])]);
        const bag = remoteBag(id, list, null);
        await expect(fetchTogether(bag.entries, several)).rejects.toThrow('no answer');
        await fetchTogether(bag.entries, several);
        expect(await (await bag.entries[1].getBlob()).text()).toBe('y');
    });

    it('takes the answer apart, and notices when a part of it is missing', async () => {
        const size = (n) => String(n).padStart(16, '0');
        const answer = `${size(2)}${size(0)}${size(3)}abcde`;
        vi.stubGlobal('fetch', async () => new Response(answer));
        const blobs = await loadSeveral(['1', '2', '3']);
        expect(await Promise.all(blobs.map((b) => b.text()))).toEqual(['ab', '', 'cde']);
        vi.stubGlobal('fetch', async () => new Response(answer.slice(0, -1)));
        await expect(loadSeveral(['1', '2', '3'])).rejects.toThrow('completely');
        vi.unstubAllGlobals();
    });

    it('leaves out what NMRium does not read, but only in Bruker experiments', () => {
        const bruker = ['s/1/acqus', 's/1/fid', 's/1/pulseprogram', 's/1/uxnmr.par', 's/1/pdata/1/1r', 's/1/pdata/1/title', 's/1/pdata/1/outd', 's/1/own.jdx'];
        const others = ['s/10/fid', 's/10/procpar', 's/10/text', 's/x.jdf'];
        const bag = remoteBag(id, [...bruker, ...others].map((path) => ({ path, size: 1 })));
        expect(paths(withoutUnread(bag))).toEqual(['s/1/acqus', 's/1/fid', 's/1/pdata/1/1r', 's/1/pdata/1/title', 's/1/own.jdx', ...others]);
    });

    it('leaves out what is left of a processed spectrum without its data, so that the raw signal is read', () => {
        const bag = remoteBag(id, ['s/1/acqus', 's/1/fid', 's/1/pdata/1/procs', 's/1/pdata/2/procs', 's/1/pdata/2/1r', 's/3/acqus', 's/3/ser', 's/3/pdata/1/title'].map((path) => ({ path, size: 1 })));
        expect(paths(withoutUnread(bag))).toEqual(['s/1/acqus', 's/1/fid', 's/1/pdata/2/procs', 's/1/pdata/2/1r', 's/3/acqus', 's/3/ser']);
    });

    it('takes no tuning curve for a spectrum', () => {
        const of = (names) => paths(withoutTuning(remoteBag(id, names.map((path) => ({ path, size: 1 })))));
        expect(of(['s/3/fid', 's/3/pdata/700/1r', 's/3/pdata/701/1r'])).toEqual(['s/3/fid']);
        expect(of(['s/3/pdata/700/1r'])).toEqual(['s/3/pdata/700/1r']);
    });

    it('knows the files that describe the sample', () => {
        const meta = `data/${id}/nmrxiv-meta`;
        const all = ['bag-info.txt', 'manifest-md5.txt', `${meta}/bio-schema.json`, `${meta}/${id}.nmrium`, `${meta}/CITATION.cff`, `${meta}/images/1.png`, `data/${id}/1/fid`];
        expect(paths(descriptionOf(remoteBag(id, all.map((path) => ({ path, size: 1 })))))).toEqual([all[0], all[2], all[3], all[4]]);
    });
});

it('tells the kind of a spectrum from the spectrum itself', () => {
    const titles = [
        { nucleus: '1H', dimension: 1, pulseSequence: 'noesypr1d' },
        { nucleus: '13C', dimension: 1, pulseSequence: 'deptsp135' },
        { nucleus: ['1H', '13C'], dimension: 2, pulseSequence: 'hsqcedetgpsisp2.3' },
        {},
    ].map((info) => kindOfInfo(info).title);
    expect(titles).toEqual(['1H', '13C DEPT', '1H-13C HSQC', 'Spectrum']);
});
