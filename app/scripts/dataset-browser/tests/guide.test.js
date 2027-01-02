import { describe, expect, it } from 'vitest';
import { CASES, FORMATS, PUZZLE, ROLES, matched } from '../src/guide.js';
import { TOURS } from '../src/tour.js';

describe('the guide', () => {
    it('gives the verdict that the limits of the quick check give', () => {
        const verdicts = CASES.map((example) => {
            const { found, left } = matched(example);
            const share = found.size / example.expected.length;
            const explained = 1 - left / example.peaks.length;

            return example.peaks.length < 0.3 * example.expected.length ? 'cannot tell' : share >= 0.7 && explained >= 0.85 ? 'fits' : share < 0.7 && explained < 0.7 ? 'does not fit' : 'look at it';
        });
        expect(verdicts).toEqual(CASES.map((c) => c.verdict));
    });
    it('explains every part of the folders, and its exercise has an answer', () => {
        const roles = (node) => [node.role, ...(node.children ?? []).flatMap(roles)];
        expect(new Set(FORMATS.flatMap((f) => roles(f.tree)))).toEqual(new Set(Object.keys(ROLES)));
        expect(PUZZLE.some((p) => p.from !== p.goes)).toBe(true);
    });
    it('has steps for every tour', () => expect(Object.values(TOURS).every((steps) => steps.length && steps.every((s) => s.title && s.text))).toBe(true));
});
