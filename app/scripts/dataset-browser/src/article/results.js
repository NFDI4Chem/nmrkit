/** Results behind the figures of the article on the prediction. They belong to the article and change only with it. */

const ranges = (rows) => rows.map(([name, network, table]) => ({ name, network, table }));

/** List error on recent papers in ppm, by the spheres that the lookup table knows. */
export const AGREEMENT = {
    '13C': ranges([['1', 1.4282, 3.3921], ['2', 1.2073, 2.6153], ['3', 0.893, 1.6705], ['4', 0.7054, 1.1269], ['5', 0.5285, 0.8027], ['6', 0.4613, 0.6503]]),
    '1H': ranges([['1', 0.1584, 0.3932], ['2', 0.1192, 0.2389], ['3', 0.0982, 0.1774], ['4', 0.079, 0.1399], ['5', 0.0758, 0.1147], ['6', 0.0672, 0.0979]]),
};

/** List error on recent papers by similarity to the closest training compound: [value, low, high]. */
export const SIMILARITY = {
    '13C': ranges([['below 0.4', [0.948, 0.87, 1.044], [1.584, 1.487, 1.684]], ['0.4 to 0.5', [0.786, 0.729, 0.849], [1.34, 1.281, 1.403]], ['0.5 to 0.6', [0.653, 0.613, 0.695], [1.202, 1.148, 1.259]], ['0.6 to 0.7', [0.621, 0.57, 0.676], [1.12, 1.056, 1.187]], ['from 0.7', [0.536, 0.473, 0.609], [0.919, 0.841, 1.004]]]),
    '1H': ranges([['below 0.4', [0.1039, 0.0957, 0.1135], [0.1732, 0.1619, 0.1852]], ['0.4 to 0.5', [0.0892, 0.0844, 0.0945], [0.1572, 0.1509, 0.1639]], ['0.5 to 0.6', [0.0802, 0.0759, 0.0849], [0.1403, 0.135, 0.1456]], ['0.6 to 0.7', [0.0772, 0.0719, 0.0834], [0.1322, 0.1253, 0.1397]], ['from 0.7', [0.0718, 0.065, 0.0796], [0.1149, 0.1065, 0.1244]]]),
};

/** List error on recent papers: name, value, and the 95% interval where it was determined. */
export const BENCHMARK = {
    '13C': [['Lookup table', 1.25, 1.21, 1.3], ['CSP5, one conformer', 0.739], ['CSP5, averaged', 0.718, 0.682, 0.755], ['Three further trained networks, averaged', 0.71, 0.674, 0.748]],
    '1H': [['Lookup table', 0.146, 0.142, 0.151], ['CSP5, one conformer', 0.0891], ['CSP5, averaged', 0.0865, 0.0832, 0.0899], ['Three further trained networks, averaged', 0.0836, 0.0803, 0.0871]],
};

/** 13C list error on unseen own compounds, by how the conformers were treated in the prediction. */
export const TRAINING = {
    'Predicted from one conformer': [['CSP5 as published', 0.659], ['Random weights, all data', 0.742], ['CSP5 + public assigned shifts', 0.657], ['+ own spectra', 0.645], ['+ NMRexp lists', 0.631]],
    'Averaged over conformers': [['CSP5 as published', 0.618], ['All data, conformers drawn in training', 0.593], ['+ lists that CSP5 had excluded (final design)', 0.583], ['Final design, lists cleaned', 0.582], ['Final design, lists cleaned, weak points weighted', 0.579]],
};

/** Shares of 13C signals of recent papers with an error above 3 ppm. */
export const FAR_OFF = [['C=N', 0.18], ['alkene C on O or N', 0.12], ['acetal, aminal', 0.11], ['C=S', 0.11], ['ketone, aldehyde', 0.09], ['N–CH of tertiary amides', 0.09], ['all carbons', 0.032], ['aromatic C, no heteroatom', 0.016]];

/** Shares in percent of the large errors that the table could judge: list, pairing, network, unclear. */
export const CAUSES = [['¹³C, recent papers', 1764, [70, 2, 6, 21]], ['¹³C, unseen own compounds', 267, [58, 1, 26, 15]], ['¹H, recent papers', 1093, [34, 39, 5, 22]], ['¹H, unseen own compounds', 603, [40, 27, 13, 19]]];
