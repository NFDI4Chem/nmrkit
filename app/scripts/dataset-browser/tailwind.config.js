import viewer from './viewer/tailwind.config.js';

/** nmrXiv's colours, applied to this app and to the viewer parts it uses. */
export default { ...viewer, content: ['./index.html', './src/**/*.{vue,js}', './viewer/src/**/*.{vue,js}'] };
