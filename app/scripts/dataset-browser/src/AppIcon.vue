<template>
    <svg viewBox="0 0 24 24" class="h-4 w-4 shrink-0" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path :d="ICONS[name]" /></svg>
</template>

<script>
const ICONS = {
    search: 'M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14M20 20l-4-4',
    structure: 'M12 3l7.8 4.5v9L12 21l-7.8-4.5v-9zM12 7l4.3 2.5v5M7.7 9.5v5',
    filters: 'M4 7h9M17 7h3M4 17h3M11 17h9M15 5a2 2 0 1 0 0 4 2 2 0 0 0 0-4M9 15a2 2 0 1 0 0 4 2 2 0 0 0 0-4',
    spectrum: 'M3 19h4c1 0 1.2-12 2-12s1 12 2 12h1c.8 0 1-7 1.8-7s1 7 1.8 7H21',
    twoD: 'M4 4v16h16M9 15h.01M12.5 11.5h.01M16 8h.01M16 15h.01M9 8h.01',
    solvent: 'M12 3.5c3.5 4 5.5 6.8 5.5 10a5.5 5.5 0 0 1-11 0c0-3.2 2-6 5.5-10z',
    collection: 'M12 3.5c4.4 0 7.5 1.2 7.5 2.8S16.4 9 12 9 4.5 7.9 4.5 6.3 7.6 3.5 12 3.5M4.5 6.3v11.4c0 1.6 3.1 2.8 7.5 2.8s7.5-1.2 7.5-2.8V6.3M4.5 12c0 1.6 3.1 2.8 7.5 2.8s7.5-1.2 7.5-2.8',
    several: 'M9 3h6M10 3v6l-5 9a2 2 0 0 0 1.8 3h10.4a2 2 0 0 0 1.8-3l-5-9V3M7.5 15h9',
    news: 'M12 3l2.4 6.2L21 11l-6.6 1.8L12 21l-2.4-8.2L3 11l6.6-1.8z',
    described: 'M4 20l1-4L16 5l3 3L8 19zM13.5 7.5l3 3',
    check: 'M12 3.5l7 2.5v5.5c0 4.5-3 7.5-7 9-4-1.5-7-4.5-7-9V6zM9 12l2.2 2.2L15.2 10',
    assigned: 'M9.5 14.5l5-5M11 7l1.5-1.5a4 4 0 0 1 6 6L17 13M13 17l-1.5 1.5a4 4 0 0 1-6-6L7 11',
    vote: 'M7.5 10.5V20H4a1 1 0 0 1-1-1v-7.5a1 1 0 0 1 1-1zl4-7.5c1.5 0 2.5 1 2.5 2.4 0 1.2-.5 2.6-.8 3.6H19a2 2 0 0 1 2 2.4l-1.3 7a2 2 0 0 1-2 1.6H7.5',
    download: 'M12 4v11M7.5 11l4.5 4.5 4.5-4.5M4.5 19.5h15',
    upload: 'M12 15.5v-11M7.5 9l4.5-4.5L16.5 9M4.5 19.5h15',
    chart: 'M4 20h16M7 20v-7M12 20V5M17 20v-10',
    names: 'M3.5 12.5V4.5a1 1 0 0 1 1-1h8l8 8a1.4 1.4 0 0 1 0 2l-7 7a1.4 1.4 0 0 1-2 0zM8 8h.01',
    close: 'M6 6l12 12M18 6L6 18',
    down: 'M6 9l6 6 6-6',
    folder: 'M3.5 7a1.5 1.5 0 0 1 1.5-1.5h4.2l2 2.5H19a1.5 1.5 0 0 1 1.5 1.5v8A1.5 1.5 0 0 1 19 19H5a1.5 1.5 0 0 1-1.5-1.5z',
    file: 'M6.5 3.5h7l4.5 4.5v12.5h-11.5zM13.5 3.5V8H18',
    home: 'M4 11l8-7 8 7M6.5 9.5V20h11V9.5M10 20v-5.5h4V20',
    rows: 'M4 6h16M4 12h16M4 18h16',
    tiles: 'M4.5 4.5h6v6h-6zM13.5 4.5h6v6h-6zM4.5 13.5h6v6h-6zM13.5 13.5h6v6h-6z',
    up: 'M12 19V5M6 11l6-6 6 6',
    plus: 'M12 5v14M5 12h14',
    book: 'M12 6.5C10 5 7 4.5 4 5v13c3-.5 6 0 8 1.5 2-1.5 5-2 8-1.5V5c-3-.5-6 0-8 1.5zM12 6.5v13',
    route: 'M6 20a2 2 0 1 0 0-4 2 2 0 0 0 0 4M18 8a2 2 0 1 0 0-4 2 2 0 0 0 0 4M8 18h7.5a3 3 0 0 0 0-6h-7a3 3 0 0 1 0-6H16',
    flag: 'M5 21V4M5 5c4-2.5 8 2.5 14 0v9c-6 2.5-10-2.5-14 0',
};
</script>

<script setup>
defineProps({ name: { type: String, required: true } });
</script>
