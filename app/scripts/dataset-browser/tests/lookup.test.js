import { afterEach, expect, it, vi } from 'vitest';
import { findArticle } from '../src/api.js';

const answer = (status, body) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
afterEach(() => vi.unstubAllGlobals());
/** `replies` in the order of the questions. Gives the addresses that were asked. */
function stub(...replies) {
    const asked = [];
    vi.stubGlobal('fetch', vi.fn(async (address, options) => (asked.push([String(address), options?.body && JSON.parse(options.body)]), replies.shift())));

    return asked;
}

it('asks Crossref itself only where the server cannot', async () => {
    let asked = stub(answer(200, { found: { a: 1 } }));
    expect(await findArticle('10.1/x')).toEqual({ a: 1 });
    expect(asked).toHaveLength(1);

    asked = stub(answer(503, { detail: 'no' }), answer(200, { message: { title: ['T'], reference: [1] } }), answer(200, { found: { b: 2 } }));
    expect(await findArticle('10.1/x')).toEqual({ b: 2 });
    expect(asked[1][0]).toBe('https://api.crossref.org/works/10.1%2Fx');
    expect(asked[2][1]).toEqual({ doi: '10.1/x', message: { title: ['T'] } });

    asked = stub(answer(503, { detail: 'no' }), answer(404, {}), answer(200, { found: null }));
    expect(await findArticle('10.1/x')).toBeNull();
    expect(asked[2][0]).toContain('crossref=false');

    stub(answer(503, { detail: 'Type it in' }), answer(500, {}));
    await expect(findArticle('10.1/x')).rejects.toThrow('Type it in');
});
