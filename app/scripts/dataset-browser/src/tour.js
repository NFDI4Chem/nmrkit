/** What the walk-through says on each page of the uploads. A step whose element is not on the page is left out. */
export const TOURS = {
    start: [
        { title: 'Publish your own spectra', text: 'You upload your spectra, check them against the structure, assign the peaks, and publish them in nmrXiv. This tour shows you each page.' },
        { target: 'drop', title: 'Upload', text: 'Drop the folder of one or more samples here. Each sample is one folder with all its experiments. Only you can see what you upload.' },
        { target: 'account', title: 'nmrXiv account', text: 'Connect it once. It stays connected for all your uploads.' },
        { target: 'guide', title: 'Guide', text: 'It explains folders, file formats, the quick check, assignments and publishing, with examples to try.' },
    ],
    list: [
        { target: 'list', title: 'Your samples', text: 'Each one is checked by itself. The label on the right says how well spectra and structure agree. Click a sample to open it.' },
        { target: 'structures', title: 'Structures', text: 'They are read from .mol, .sdf or .csv files. If they are missing, paste a table with the name and the SMILES of each sample.' },
        { target: 'views', title: 'Files', text: 'Switch to the file browser to move, rename, download or remove experiments.' },
        { target: 'submit', title: 'Submit', text: 'Samples that are ready have a check mark. Take out the ones you do not want to publish, and go on here.' },
    ],
    sample: [
        { target: 'spectra', title: 'Structure and spectra', text: 'Point at an atom to see its peaks in the spectrum. If the structure is wrong, change it here, and the sample is checked again.' },
        { target: 'tabs', title: 'Details of the sample', text: 'Quick check compares measured and predicted shifts. In Assign peaks you say which peak belongs to which atom. Experiments and Files show what is in the folder.' },
    ],
    files: [
        { target: 'drop', title: 'Add samples', text: 'Drop more folders here at any time. Zip archives are unpacked.' },
        { target: 'files', title: 'File browser', text: 'Open folders on the left or by clicking their names. Drag an experiment to another sample, or select several and choose what to do below the list. You can undo each change.' },
    ],
    submit: [
        { target: 'account', title: 'nmrXiv account', text: 'The samples are published under this account.' },
        { target: 'mode', title: 'Samples or publication', text: 'Publish each sample on its own, or all together as one publication, for example for an article.' },
        { target: 'citations', title: 'Citations', text: 'Enter the DOI of your article. Title, journal and authors are filled in.' },
        { target: 'authors', title: 'Authors', text: 'An ORCID iD fills in name and affiliation.' },
        { target: 'licence', title: 'Licence', text: 'It says what others may do with your data. nmrXiv recommends CC BY 4.0.' },
        { target: 'release', title: 'Release', text: 'A publication can be released later. Until then only you can see it.' },
        { target: 'terms', title: 'Last step', text: 'Agree to both statements. You are asked once more before anything is published.' },
    ],
};

const KEY = 'upload-tour';
function seen() {
    try {
        return new Set(JSON.parse(localStorage.getItem(KEY)) ?? []);
    } catch {
        return new Set();
    }
}
/** Whether the walk-through of a page starts by itself: at the first visit, unless the person wants none. */
export const startsItself = (page) => Boolean(TOURS[page]) && !seen().has(page) && !seen().has('none');
/** `page` is 'none' when the person does not want to see any other. */
export function remember(page) {
    try {
        localStorage.setItem(KEY, JSON.stringify([...seen().add(page)]));
    } catch {
        // without storage it starts again at the next visit
    }
}
