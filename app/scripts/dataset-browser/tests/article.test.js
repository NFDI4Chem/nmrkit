import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { inline, readArticle } from '../src/article.js';

const SOURCE = `# A title

## Abstract

Short.

## 1 Start

See Figure {{ref:b}} and **bold *both***[@y; @x], section 1.1, section 9.

{{FIG:a}}
Caption: First.

### 1.1 More

{{FIG:b}}
Caption: Second [@z].

Table: With numbers.
| A | B |
|---|---|
| 1 | [text](https://example.org/a_(b)) |

1. one
2. two

## References

- [@x] X. https://example.org/x.
- [@y] Y.
- [@z] Z.
`;

describe('an article', () => {
    const article = readArticle(SOURCE);
    const [start, more] = article.sections;

    it('numbers figures, tables and references', () => {
        const parts = start.blocks[0].parts;
        expect(parts.find(({ type }) => type === 'jump')).toEqual({ type: 'jump', text: '2', to: 'figure-b' });
        expect(parts.find(({ type }) => type === 'cite').numbers).toEqual([1, 2]);
        expect(more.blocks.map(({ type, number }) => [type, number])).toEqual([['figure', 2], ['table', '1'], ['ol', undefined]]);
        expect(article.references.map(({ number, parts: [{ text }] }) => [number, text[0]])).toEqual([[1, 'Y'], [2, 'X'], [3, 'Z']]);
    });

    it('links only to sections that are there', () => {
        const jumps = start.blocks[0].parts.filter(({ type }) => type === 'jump').map(({ to }) => to);
        expect(jumps).toEqual(['figure-b', 'section-1.1']);
    });

    it('refuses what is not there', () => {
        expect(() => readArticle(SOURCE.replace('{{ref:b}}', '{{ref:c}}'))).toThrow('no figure c');
        expect(() => readArticle(SOURCE.replace('[@z].', '[@q].'))).toThrow('no reference q');
    });

    it('leaves the full stop out of an address', () => {
        expect(inline('At https://example.org/x.', { known: new Set() }).at(-1)).toEqual({ type: 'text', text: '.' });
    });
});

describe('the article on the prediction', () => {
    const folder = new URL('../src/', import.meta.url);
    const article = readArticle(readFileSync(new URL('article/prediction.md', folder), 'utf8'));
    const blocks = article.sections.flatMap((section) => section.blocks);

    it('has a drawing for every figure, and uses every reference', () => {
        const drawn = readFileSync(new URL('ArticleFigure.vue', folder), 'utf8');
        for (const { name } of blocks.filter(({ type }) => type === 'figure')) {
            expect(drawn).toContain(`name === '${name}'`);
        }
        expect(article.unused).toEqual([]);
    });

    it('leaves no marks of its format in the text', () => {
        const texts = [];
        JSON.stringify([article.abstract, blocks, article.references], (key, value) => (key === 'text' && texts.push(value), value));
        expect(texts.length).toBeGreaterThan(100);
        expect(texts.filter((text) => /\{\{|\[@|\*\*|\]\(/.test(text))).toEqual([]);
    });
});
