/** A text of an article, from `inline` in article.js. */
import { h } from 'vue';

const LINK = 'text-teal-700 hover:underline';

const drawn = (part, jump) => {
    const to = (id, text) => h('a', { href: `#${id}`, class: LINK, onClick: (event) => (event.preventDefault(), jump(id)) }, text);
    switch (part.type) {
        case 'strong':
        case 'em':
            return h(part.type, part.parts.map((each) => drawn(each, jump)));
        case 'code':
            return h('code', { class: 'text-[0.9em] [overflow-wrap:anywhere]' }, part.text);
        case 'link':
            return h('a', { href: part.href, class: `${LINK} [overflow-wrap:anywhere]`, ...(part.href.includes('nmr-data.nmrxiv.org/#') ? { href: part.href.slice(part.href.indexOf('#')) } : { target: '_blank', rel: 'noopener noreferrer' }) }, part.text);
        case 'cite':
            return h('span', { class: 'whitespace-nowrap' }, ['[', ...part.numbers.flatMap((n, i) => [i ? ', ' : '', to(`reference-${n}`, String(n))]), ']']);
        case 'jump':
            return to(part.to, part.text);
        default:
            return part.text;
    }
};

const InlineText = ({ parts }, { emit }) => parts.map((part) => drawn(part, (id) => emit('jump', id)));
InlineText.props = { parts: { type: Array, required: true } };
InlineText.emits = ['jump'];

export default InlineText;
