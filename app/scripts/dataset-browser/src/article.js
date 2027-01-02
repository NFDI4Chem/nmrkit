/** Reads an article written in Markdown, as far as this site needs it, and numbers its figures, tables and references. */

const INLINE = /\*\*(.+?)\*\*|\*(.+?)\*|`(.+?)`|\[([^\]@]+)\]\((https?:[^)]+)\)|\[(@[^\]]+)\]|\{\{ref:(\w+)\}\}|(https?:\/\/[^\s]*[^\s.,;)])|([Ss]ections?|Tables?) (S?\d(?:\.\d)?)(?![\d%])/g;

/** Splits a text into parts: { type, text, … }, where `parts` holds what stands inside. */
export function inline(text, labels) {
    const parts = [];
    let end = 0;
    for (const m of text.matchAll(INLINE)) {
        if (m.index > end) {
            parts.push({ type: 'text', text: text.slice(end, m.index) });
        }
        end = m.index + m[0].length;
        const [, bold, italic, code, name, href, cited, figure, address, word, number] = m;
        if (bold || italic) {
            parts.push({ type: bold ? 'strong' : 'em', parts: inline(bold ?? italic, labels) });
        } else if (code) {
            parts.push({ type: 'code', text: code });
        } else if (href || address) {
            parts.push({ type: 'link', text: name ?? address, href: href ?? address });
        } else if (cited) {
            parts.push({ type: 'cite', numbers: cited.split(';').map((key) => labels.cite(key.trim().slice(1))).sort((a, b) => a - b) });
        } else if (figure) {
            parts.push({ type: 'jump', text: String(labels.figure(figure)), to: `figure-${figure}` });
        } else {
            const to = word.startsWith('Table') ? `table-${number}` : `section-${number}`;
            parts.push(labels.known.has(to) ? { type: 'jump', text: m[0], to } : { type: 'text', text: m[0] });
        }
    }
    if (end < text.length) {
        parts.push({ type: 'text', text: text.slice(end) });
    }

    return parts;
}

const cells = (line) => line.trim().replace(/^\||\|$/g, '').split('|').map((cell) => cell.trim());

/** The lines of an article as blocks with raw text. */
function blocksOf(source) {
    const blocks = [];
    let caption = null; // of the table that follows
    const lines = source.split('\n');
    for (let i = 0; i < lines.length; i += 1) {
        const line = lines[i].trim();
        const last = blocks.at(-1);
        let m;
        if (!line) {
            blocks.push({ type: 'gap' });
        } else if ((m = /^(#+) (.+)$/.exec(line))) {
            blocks.push({ type: 'heading', level: m[1].length, text: m[2] });
        } else if ((m = /^\{\{FIG:(\w+)\}\}$/.exec(line))) {
            blocks.push({ type: 'figure', name: m[1], text: '' });
        } else if (line.startsWith('Caption: ')) {
            last.text = line.slice(9);
        } else if (line.startsWith('Table: ')) {
            caption = line.slice(7);
        } else if (line.startsWith('|')) {
            const rows = [];
            for (; lines[i]?.trim().startsWith('|'); i += 1) {
                rows.push(cells(lines[i]));
            }
            i -= 1;
            blocks.push({ type: 'table', text: caption ?? '', head: rows[0], rows: rows.slice(2) });
            caption = null;
        } else if ((m = /^(-|\d+\.) (.+)$/.exec(line))) {
            const type = m[1] === '-' ? 'ul' : 'ol';
            if (last?.type === type) {
                last.items.push(m[2]);
            } else {
                blocks.push({ type, items: [m[2]] });
            }
        } else {
            blocks.push({ type: 'p', text: line });
        }
    }

    return blocks.filter(({ type }) => type !== 'gap');
}

/**
 * @param {string} source Markdown with `{{FIG:name}}`, `{{ref:name}}`, `[@key]`, and a list of references `- [@key] …`
 * @returns {{title: string, abstract: object[], sections: object[], references: object[]}}
 */
export function readArticle(source) {
    const blocks = blocksOf(source);
    const named = new Map();
    const figures = [];
    const cited = [];
    const known = new Set();
    const labels = {
        known,
        figure: (name) => {
            if (!figures.includes(name)) {
                throw new Error(`There is no figure ${name}`);
            }

            return figures.indexOf(name) + 1;
        },
        cite: (key) => {
            if (!named.has(key)) {
                throw new Error(`There is no reference ${key}`);
            }
            if (!cited.includes(key)) {
                cited.push(key);
            }

            return cited.indexOf(key) + 1;
        },
    };

    // First what the text points to, then the text
    let tables = 0;
    for (const block of blocks) {
        if (block.type === 'figure') {
            figures.push(block.name);
            block.number = figures.length;
        } else if (block.type === 'table') {
            const own = /^(S\d)\. /.exec(block.text);
            block.number = own ? own[1] : String((tables += 1));
            block.text = own ? block.text.slice(own[0].length) : block.text;
            known.add(`table-${block.number}`);
        } else if (block.type === 'heading') {
            const [, number, name] = /^([\d.]*) ?(.+)$/.exec(block.text);
            Object.assign(block, { number, name, id: number ? `section-${number}` : name.toLowerCase().replace(/\W+/g, '-') });
            known.add(block.id);
        } else if (block.type === 'ul') {
            block.items = block.items.filter((item) => {
                const reference = /^\[@(\w+)\] (.+)$/.exec(item);
                if (reference) {
                    named.set(reference[1], reference[2]);
                }

                return !reference;
            });
        }
    }

    const sections = [];
    for (const block of blocks) {
        const read = (text) => inline(text, labels);
        if (block.type === 'heading') {
            if (block.level > 1) {
                sections.push({ ...block, blocks: [] });
            }
            continue;
        }
        if (block.type === 'ul' && !block.items.length) {
            continue;
        }
        sections.at(-1).blocks.push({
            ...block,
            text: undefined, // now in parts
            ...(block.text !== undefined && { parts: read(block.text) }),
            ...(block.items && { items: block.items.map(read) }),
            ...(block.head && { head: block.head.map(read), rows: block.rows.map((row) => row.map(read)) }),
        });
    }

    return {
        title: blocks.find(({ type, level }) => type === 'heading' && level === 1).text,
        abstract: sections.find(({ id }) => id === 'abstract').blocks,
        sections: sections.filter(({ id }) => id !== 'abstract'),
        references: cited.map((key, i) => ({ number: i + 1, parts: inline(named.get(key), labels) })),
        unused: [...named.keys()].filter((key) => !cited.includes(key)),
    };
}
