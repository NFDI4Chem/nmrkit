const NAMES = { johannes: 'Johannes', nmrxiv: 'nmrXiv', npmrd: 'NP-MRD', chemotion: 'Chemotion' };

/** How a collection is written for people. Others are shown as they are registered. */
export const collectionName = (source) => NAMES[source] ?? source;
