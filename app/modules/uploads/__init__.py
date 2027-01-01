"""People's own spectra in the dataset browser: many samples at once are uploaded, checked against their structures, and those that pass are submitted to nmrXiv.

    files.py       what arrives: a bundle of files or a zip, sorted into samples and experiments
    structures.py  which structure belongs to which sample
    checking.py    peaks, predicted shifts and the quick check of one sample
    assigned.py    which peak belongs to which atom: from NMReDATA and MestReNova files, or given in the browser
    folders.py     new folders, moving, renaming and removing
    batches.py     what is kept of each upload, and the queue of samples to check
    nmrxiv.py      the zip file and the description that nmrXiv takes, and its answers
    routes.py      the addresses under /api/uploads

Uploads never become part of the dataset. They lie in a folder of their own, not in the bucket.
"""
