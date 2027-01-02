# nmrXiv prediction: ¹H and ¹³C NMR chemical shifts from neural networks and a HOSE code lookup table

## Abstract

Expected chemical shifts help to check NMR spectra and to rank candidate structures. nmrXiv prediction, the prediction engine of the NMR data repository nmrXiv, combines a lookup table of 25.3 million HOSE codes with the neural network CSP5 and versions of it that we trained further. The benchmark was 8,397 compounds from 700 recent papers, none used for training. As their peak lists are not assigned, we report list errors; on a smaller set with assigned peaks these were about a third lower than the errors per atom. The mean list error was 1.25 ppm (¹³C) and 0.146 ppm (¹H) for the table, and 0.718 and 0.0865 ppm for CSP5 averaged over conformers. The network was better at every number of matching spheres; disagreement with the table warns of an error but does not favour the table. One further trained network led CSP5 by 4.6% for ¹³C on unseen compounds of our own, but showed no clear gain on recent papers; for ¹H it led by 2.2% there. The table could judge 42% of the large ¹³C errors on recent papers and attributed 70% of these to the published lists. nmrXiv prediction uses CSP5 for ¹³C and a further trained network for ¹H.

## 1 Introduction

Expected chemical shifts allow a measured spectrum to be checked against a structure, and candidate structures to be ranked [@kotlyarov2026]. Both uses need small errors and a sign of when a prediction should not be trusted.

There are two empirical approaches. One looks up the surroundings of an atom, described by its HOSE code [@bremser1978], among compounds with known shifts, such as those of nmrshiftdb2 [@kuhn2015]. This is transparent, but coarse where the surroundings are rare. The other trains neural networks, recently on three-dimensional structures [@guan2021; @xu2024] and on peak lists that were never assigned to atoms [@jin2026; @rowlands2026]. They do not show what a value rests on.

nmrXiv prediction is the prediction engine of nmrXiv, a repository for NMR data. It was developed on a dataset with spectra of 43,215 compounds, called "our dataset" below. It serves a [prediction page](https://nmr-data.nmrxiv.org/#prediction), a check of every sample against its claimed structure, and the ranking of candidates.

We asked how accurate a large table and a current network are on new compounds, whether training on our own spectra helps beyond our own data, and where large errors come from. The article describes the state of 2 January 2027 and has not been peer reviewed.

## 2 Methods

### 2.1 Overview

A structure follows two pathways (Figure {{ref:workflow}}). A neural network predicts the shifts of several conformers; their average is the displayed value. The table gives a second, partly independent value with its evidence, and for ¹H the multiplicity and couplings. Values more than 2 ppm (¹³C) or 0.2 ppm (¹H) apart are marked as different; these limits were set by judgement.

{{FIG:workflow}}
Caption: The two pathways from a structure to its shifts. The network gives the displayed value; the lookup table gives a second value with its evidence.

Until January 2027 the engine displayed a weighted mean of both values. The structure check (section 3.6) still uses this "weighted mean". Hydrogens on O, N and S are not predicted.

### 2.2 Data sources

Four of the six sources of the table are measured (Figure {{ref:sources}}): our spectra assigned by their authors, our spectra assigned automatically, nmrshiftdb2 [@kuhn2015], and NMRexp, a collection of published peak lists [@wang2025] that supplies most of the measured shifts. Two are not and are labelled accordingly: COCONUT, with ¹³C shifts predicted by the network shiftpred [@chandrasekhar2025], and DFT8K, with ¹H shifts from density functional theory (DFT) [@guan2021].

{{FIG:sources}}
Caption: Sources of the lookup table in its current build, with constitutions, shifts and licences. COCONUT shifts are predicted and DFT8K shifts are calculated; all others are measured.

We excluded 1,677 contradictory shifts from the table (Supplementary details), but not from the test signals.

### 2.3 From spectra to assigned shifts

Most of our spectra came unassigned. They were referred to tetramethylsilane, or left out if the scale was uncertain. Peaks are matched to atoms by the shifts that CSP5 expects; DEPT, HSQC, HMBC and COSY spectra are used where they exist. A match is accepted only if every other pairing is clearly less likely, and only the measured peak is stored. In the current build, 96% of 4,360 ¹³C signals agree with the author's assignment within 0.5 ppm, and 95% of 2,357 ¹H signals within 0.05 ppm.

NMRexp lists were also matched with CSP5, after a consistency test. For 600 compounds assigned by people in nmrshiftdb2, 90% of the ¹³C and 96% of the ¹H matches chose the same peak as the person, at the likelihood margin in use (at least 2). About one in ten ¹³C matches from NMRexp may therefore be on the wrong peak.

### 2.4 HOSE code lookup table

A HOSE (hierarchically ordered spherical description of environment) code lists the neighbours of an atom sphere by sphere [@bremser1978]; we used one to six spheres. Plain codes contain only the constitution. Stereo-aware codes add double-bond geometry and stereocentres as drawn, not the conformation [@kuhn2019]. Mirror images share a code. Stereo-aware codes exist only for our dataset and nmrshiftdb2. Values of different hybridisation are never mixed; solvents are pooled. A ¹H shift is stored under the code of its carbon.

The search runs from six spheres down to one, at each step first with the stereo-aware and then with the plain code, and stops at the first hit. The prediction is the median, with each constitution counted once. Figure {{ref:spheres}} shows how more spheres narrow the range of known shifts.

{{FIG:spheres}}
Caption: Ibuprofen as an interactive example: for each atom, the network value, the table value, the number of spheres, and the range of measured shifts as more spheres are considered. For the CH next to the acid group, one sphere matches 61,401 compounds with ¹³C shifts from 14.1 to 115.0 ppm, whereas five spheres match 12 compounds between 44.7 and 45.4 ppm.

Measured values decide from four spheres on. Below that, a longer code from COCONUT may be used for ¹³C, and below three spheres DFT8K for ¹H.

Two kinds of range are given, both intended to hold the true shift in 90% of cases. That of the table value depends on nucleus, spheres, number of compounds and spread. That of the displayed value depends only on the distance between network and table; it was learned for the weighted mean, from author-assigned signals outside the test group.

### 2.5 Neural networks

CSP5 [@rowlands2026] is an equivariant message-passing network of the PaiNN type [@schutt2021]. It receives only the elements and coordinates of one conformer and the solvent, which may be "unknown"; hybridisation, bond types and rings are not given. Each nucleus has its own network of about 4.6 million parameters. We used version 0.3.3.

Its authors trained it on ¹³C shifts from nmrshiftdb2 (Exp22K), on DFT8K for ¹H, and on about 1.2 million ¹³C and 1.4 million ¹H lists of NMRexp without assignment. They excluded NMRexp molecules with more than one stereocentre.

### 2.6 Conformers and averaging

"One conformer" means a single ETKDGv3 embedding [@riniker2015], minimised with the MMFF94 force field in RDKit [@tosco2014], as is the default of CSP5. "Averaged" means that ten conformers were made in this way and the five lowest in energy were predicted and weighted by Boltzmann factors of their force-field energies at 25 °C. This assumes fast exchange. Atoms that are equivalent by the symmetry of the constitution received one mean shift, as did the hydrogens of a CH₂ group.

### 2.7 Further training

Training continued from the CSP5 weights for ten passes. In the final design each pass used one conformer, drawn by its Boltzmann weight. Assigned shifts were compared atom by atom. Lists without assignment were paired with the current prediction at minimum cost and counted one fifth as much. The data were shifts assigned by people and unassigned lists, our own and those of NMRexp, including some that CSP5 had excluded. In this further training, predicted and calculated shifts were never used, nor our automatic assignments, which lean on CSP5. The ¹H starting weights had learned from the calculated shifts of DFT8K.

Every variant was trained three times with different seeds, and the three predictions were averaged unless we write "one network". Settings, data and variants are given at the end (Supplementary details, Table S1). "Further trained network" below means the final design.

### 2.8 Test sets and scoring

We used three test sets.

Table: Test sets. Signals are assigned to atoms; lists are not.
| Name | Content | Size | Main weakness |
|---|---|---|---|
| Test group | 61 papers and 3,420 constitutions, fixed on 28 December 2026 and kept out of every judged table and all our training | Assigned by authors: 1,700 ¹³C signals (201 compounds) and 984 ¹H signals; nmrshiftdb2: 20,662 and 5,640; assigned automatically: 11,583 and 3,902 | CSP5 has probably seen many of the compounds |
| Unseen own compounds | Members of the test group that are in neither nmrshiftdb2 nor NMRexp | ¹³C: 868 lists, 14,870 signals; ¹H: 874 lists, 8,760 signals (first series of trainings: 821 and 816 compounds) | Same kind of source as our training data |
| Recent papers | Compounds from 700 open-access papers of July 2025 to December 2026 | 8,397 compounds; ¹³C: 7,548 lists, 131,602 signals; ¹H: 7,084 lists, 72,448 signals | No assignment to atoms |

The test group favours CSP5: of its 201 compounds with author-assigned ¹³C signals, 162 are in nmrshiftdb2 and 80 in NMRexp. The recent papers are therefore the main benchmark. OPSIN [@lowe2011] converted their compound names to structures, which had to match the formula given for the mass spectrum. Constitutions found in nmrshiftdb2, NMRexp or our dataset were excluded; close analogues were not. No predictor took part in the selection, but it favours compounds with a readable systematic name and a fairly complete list (Supplementary details).

On the test group, predicted shifts were compared with assigned ones. On the other two sets, each predicted signal was paired with a peak so that the total cost was lowest. A second signal under the same peak cost an extra 1.0 ppm (¹³C) or 0.1 ppm (¹H); errors were capped at 10 or 1 ppm, which is also the cost of a signal without a peak. The mean over all signals, including these costs, is the **list error**. Free pairing and the cap lower it, the costs raise it. It serves to compare methods on the same lists.

The recent papers also served to choose between networks and to judge the weighted mean. For the further trained networks they are therefore a selection set, and the leads may be slightly optimistic.

Values in brackets are 95% bootstrap intervals (4,000 draws), resampling whole papers for the recent papers (673 with ¹³C and 653 with ¹H lists) and compounds otherwise. They include neither variation between trainings nor a correction for multiple comparisons. Small differences between values for one method reflect different builds and subsets.

## 3 Results

### 3.1 Coverage and accuracy of the lookup table

Each measured source lowered the error of the table (Figure {{ref:table_steps}}). For author-assigned ¹³C signals it fell from 2.75 ppm with our dataset alone to 2.32 ppm with nmrshiftdb2 and NMRexp, and to 2.13 ppm with COCONUT. The last step is flattered, because shiftpred had learned from nmrshiftdb2, which holds most of the compounds tested here. The ¹H error ended at 0.178 ppm. We did not determine intervals for these steps.

{{FIG:table_steps}}
Caption: Mean error of the lookup table on the test group as sources are added, and median error by number of matching spheres, for signals assigned by authors, signals of nmrshiftdb2 and signals assigned automatically. CSP5 helped to assign the last group, which makes its errors look small.

Figure {{ref:coverage}} shows the distribution of the codes. The median error for author-assigned ¹³C signals was 0.44 ppm with six matching spheres (n = 565), 1.28 ppm with three (n = 314) and 12.6 ppm with one (n = 11). The overall mean far exceeded the median (0.82 ppm): the table is usually close and occasionally far off.

{{FIG:coverage}}
Caption: Number of codes in the table by number of spheres.

### 3.2 Networks on recent papers

**Network against table.** The networks had a far smaller list error than the table (section 5), and this held at every number of spheres (Figure {{ref:agreement}}). Few spheres were a warning for the network too: 11% of its ¹³C values were more than 3 ppm off where the table knew one sphere, 1.7% where it knew six.

{{FIG:agreement}}
Caption: List error of the network in use (¹³C: CSP5; ¹H: one further trained network; both averaged over conformers) and of the lookup table on recent papers, by number of spheres known to the table. None of these compounds is in the table.

**Disagreement.** The two values were marked as different for 23% of the ¹³C and 29% of the ¹H signals. There, the network value was more than 3 ppm (¹³C) or 0.3 ppm (¹H) from its peak in 6.7% and 5.7% of cases, against 2.7% and 3.3% where the values agreed. Some of these deviations are faults of the published lists or of the pairing (section 3.4). Yet the table had the smaller deviation in only 22% and 25% of the marked signals (network and table were each paired with the list separately). Even where a marked table value rested on five or six spheres and at least three compounds (977 ¹³C signals), the list error was 0.63 ppm for the network and 1.78 ppm for the table. Disagreement is thus a warning about the network value, not a reason to prefer the table.

**Conformers.** Averaging lowered the list error of CSP5 by about 3% for both nuclei. On unseen own compounds it did so by 6% for ¹³C (0.659 to 0.618 ppm) and 1.5% for ¹H. Most of this ¹³C gain came from choosing a low-energy conformer: the lowest of ten alone gave 0.627 ppm. This control was not run on recent papers.

**Solvents.** The ¹³C list error of CSP5 was 0.585 ppm in CDCl₃ but 1.22 ppm in CD₃OD (Table S3). In CD₃OD, 29% of the lists were displaced as a whole by more than 0.7 ppm, against 2 to 3% in CDCl₃ and DMSO. Correction lowered the error to 1.01 ppm. Referencing is the probable cause. As the displacement was measured against the networks, a systematic error of theirs cannot be excluded.

### 3.3 Training experiments

A small network of our own did not reach CSP5 (section 4), which therefore became our starting point.

The next experiments were scored on unseen own compounds (Figure {{ref:training}}, Table S1). With our smaller data set, the same architecture trained from random weights was 13% worse than CSP5 for ¹³C; more data or longer training might change this. Continuing from CSP5 with public assigned shifts alone changed nothing (difference −0.007 to +0.004 ppm). Adding our own spectra lowered the error (−0.022 to −0.005 ppm), and adding NMRexp lists, which CSP5 had already seen, lowered it a little more (−0.036 to −0.020 ppm in total). Drawing conformers in training helped further.

{{FIG:training}}
Caption: ¹³C list error on unseen own compounds for the training variants (three networks each, averaged). A variant should be compared only with the CSP5 result for the same treatment of conformers.

Adding the molecules that CSP5 had excluded lowered the ¹³C error on unseen own compounds with two or more stereocentres from 0.730 to 0.705 ppm (269 lists; interval not determined); otherwise it hardly changed. The lead of the final design over CSP5 for such molecules was 8.7% [6.0, 11.4] there, but only 0.7% [−2.6, 3.9] on recent papers (997 lists). For ¹H on recent papers it was 4.6% [1.2, 8.1] with two or more stereocentres (862 lists) and 3.0% [2.0, 4.1] with fewer, which is no clear difference.

Three variants up to the final design were scored on recent papers and lay close together (¹³C 0.710 to 0.717 ppm, ¹H 0.0836 to 0.0850 ppm). The final design was the lowest of them for both nuclei; section 5 compares it with CSP5.

**Cleaned lists and weak points.** As large errors often came from faulty lists and from a few kinds of atoms (section 3.4), we repeated the final design in two ways: with the training lists cleaned, and with four times the weight on C=N and C=S carbons, acetals, alkene carbons on O or N and carbons on the nitrogen of tertiary amides in addition. Cleaning left out 0.6% of the ¹³C and 0.2% of the ¹H lists and moved back 0.9% and 1.6%. Hardly anything changed (Table S1). With both changes, the ¹³C list error on unseen own compounds fell from 0.583 to 0.579 ppm (difference 0.004 [0.0006, 0.0075]); on recent papers the difference of 0.002 ppm may be chance. For ¹H there was no gain. The share of large errors did not change clearly in any test: for ¹³C on recent papers, costs of pairing included, it was 3.59% before and 3.55% after. Among the weak points only C=N and C=S carbons improved (18.3% to 16.5% large errors; interval not determined). The test lists were not cleaned for this comparison.

### 3.4 Where large errors come from

We called errors above 3 ppm (¹³C) or 0.3 ppm (¹H) large. In this section they were counted without the costs of pairing, unlike in section 3.2. With the networks in use they affected 3.2% of the ¹³C and 3.1% of the ¹H signals of recent papers, and 2.5% and 10.4% of those of unseen own compounds. The rate was highest for C=N carbons (18%; Figure {{ref:far_off}}).

{{FIG:far_off}}
Caption: Share of ¹³C signals with an error above 3 ppm within each kind of carbon, on recent papers. C=N means non-aromatic carbons with a double bond to nitrogen.

As a referee for the causes, we used the table where it knew at least four spheres. It could judge 1,764 of 4,239 large ¹³C errors (42%) and 1,093 of 2,221 large ¹H errors on recent papers. Of the judged ¹³C cases, 70% were attributed to the published list and 6% to the network; 21% remained unclear (Figure {{ref:causes}}). For ¹H the largest class (39%) was the pairing itself, so the 3.1% above is not a rate of wrong predictions. On unseen own compounds the network was at fault more often (26% of 267 ¹³C and 13% of 603 ¹H cases).

{{FIG:causes}}
Caption: Causes of large errors, for the cases that the table could judge (at least four matching spheres). These are not a random sample of all large errors.

These shares must not be applied to all large errors. Those not judged concern rarer surroundings, where the network may be at fault more often. The referee also shares sources with the networks. Where the table alone called a signal missing from a list, the networks found a fitting peak in about 31% (¹³C) and 64% (¹H) of cases, so the table alone is not a reliable referee. Of 14 lists that it had called faulty and that we read ourselves, not blinded, about ten lacked a carbon or belonged to another compound. Overall, 7% of the lists held half of the large ¹³C errors.

### 3.5 Multiplicity and couplings

The table gave the correct ¹H pattern for 85% of 15,786 signals of left-out compounds (Figure {{ref:multiplets}}), and for 83% of 6,592 signals with whole papers left out. Where the pattern was right, the couplings had a median error of 0.1 Hz (mean 0.3 Hz). Signals reported as "m" were excluded, so these rates do not hold for overlapped or strongly coupled signals.

{{FIG:multiplets}}
Caption: Multiplicities and coupling constants given by the table for ibuprofen: the share of compounds for which a pattern was reported, and the median couplings. The shares can add up to more than 100%, because a compound reported with different patterns counts for each of them.

We then ranked 954 compounds, each among about 24 isomers, by table shifts obtained without the compound and its papers. By ¹H shifts alone, the correct structure came first in 62.4% of cases, with the n+1 rule in 64.0% and with table multiplets in 69.7%. By ¹³C and ¹H shifts it did so in 87.6%; the n+1 rule (89.0%) and the table multiplets (89 to 90%) made no clear difference, as the standard error is about one percentage point.

### 3.6 Use in structure verification

We tested the routine check of the dataset with each compound and its papers left out of the table.

Table: Outcome of the structure check for 3,977 samples, each tested with the claimed structure and three wrong structures of similar size. A further test used another compound of the same paper. The remaining cases were undecided. "Accepted" means that at least 70% of the expected signals were found, at least 85% of the peaks were explained, and the mean deviation was at most 2 ppm (¹³C) or 0.2 ppm (¹H). For "rejected" see Supplementary details.
| Structure | Outcome | Earlier: table from nmrshiftdb2 only, wider limits | Now: weighted mean of network and full table |
|---|---|---|---|
| Claimed | Accepted | 79.3% | 88.2% |
| Claimed | Rejected | 0.3% | 0.7% |
| Wrong, similar size | Accepted | 8.6% | 2.9% |
| Wrong, similar size | Rejected | 34.5% | 60.5% |
| Other compound of the same paper | Accepted | 48.5% | 41.2% |
| Other compound of the same paper | Rejected | 6.1% | 14.0% |

Network, table and limits changed together, so the improvement cannot be credited to one of them. CSP5 may have learned some of these compounds, but for 2,881 samples of compounds in neither nmrshiftdb2 nor NMRexp the result was similar: 91.4% of the claimed and 3.2% of the wrong structures were accepted. The ¹³C spectrum decides the outcome, and ¹H only where ¹³C allows no statement. The wrong structures were similar in size but did not need to have the same molecular formula, so the test says little about isomers. How many rejected claims are wrong is not known. The check does not establish a structure: 41% of other compounds from the same paper were accepted.

## 4 What worked and what did not

Table: Main experiments and decisions. Errors are means in ppm; on recent papers and unseen own compounds they are list errors.
| Experiment | Question | Outcome | Decision |
|---|---|---|---|
| CSP5 as guide for automatic assignment | More matches of equal quality? | ¹³C matches increased 2.5-fold; agreement with authors 97% of 547 signals before, 99% of 846 after (different signals, without BMRB) | Adopted |
| NMRexp in the table | Do unchecked literature lists help? | ¹³C 2.43 to 2.32, ¹H 0.189 to 0.181 (test group, authors' signals) | Adopted |
| DFT8K in the table | Do calculated ¹H shifts fill gaps? | At most 0.003 better | Kept below three spheres only |
| Separate table values by solvent | Does the table gain from the solvent? | ¹³C 2.120 to 2.127 (n = 15,420), ¹H 0.207 to 0.212 (n = 5,808), test signals with known solvent | Not adopted |
| Small network of our own (300,000 parameters) | Can it replace table or CSP5? | ¹³C 2.02, with three-dimensional distances 1.90; table of that time (our dataset and nmrshiftdb2) 2.43; the median was not better than that of the table; CSP5 1.79, in part on compounds it had probably seen (test group, authors' signals) | Continued from CSP5 |
| Solvent as input to our small network | Does a network gain from the solvent? | ¹H outside CDCl₃ 0.225 to 0.190 | Useful; CSP5 has a solvent input |
| Weighted mean of network and table | Is the mean better than either? | ¹³C 1.81 to 1.71 on the test group (authors' signals), but 0.702 to 0.748 on a subset of about 600 recent compounds (¹H 0.0866 to 0.0924; no intervals) | Withdrawn for the displayed shift |
| Conformer search and averaging | Does one geometry suffice? | About 3% lower error for both nuclei (recent papers) | Adopted |
| Training from random weights | Do our data suffice without the CSP5 weights? | ¹³C 0.742 against 0.659 (unseen own compounds) | Not adopted |
| Further training, public assigned data only | Is more training enough? | ¹³C 0.657 against 0.659 (same set) | Not sufficient |
| Further training with own spectra | Do new compounds help? | ¹³C 0.645 against 0.659 (same set) | Adopted for ¹H |
| Molecules with several stereocentres | Does filling this gap help? | ¹³C better for such molecules on unseen own compounds; on recent papers only small changes overall (¹³C 0.715 to 0.710, ¹H 0.0844 to 0.0836; no intervals) | Kept in the final design; in use for ¹H |
| Training with cleaned lists and more weight on weak kinds of atoms | Can large errors be trained away? | ¹³C 0.583 to 0.579 (unseen own compounds), 0.710 to 0.708 (recent papers); ¹H no gain; large errors unchanged (section 3.3) | Not adopted |
| Hybridisation, bonds and rings in a second, correcting model | Does the network lack chemical knowledge? | No improvement; large ¹³C errors stayed at 3.2% (recent papers). Only 2 of about 4,200 had a prediction outside the usual range of the hybridisation and the peak inside it | Not adopted |
| Further trained network for ¹³C | Is it better on recent papers? | One network: no gain shown; three: small lead (section 5) | CSP5 kept |
| Further trained network for ¹H | Is it better on recent papers? | Yes, already with one network (section 5) | One network adopted |
| Table multiplets against the n+1 rule | Which gives the ¹H pattern more often? | Table 85%, rule 80% (n = 6,695) | Table multiplets shown on the page |
| Table multiplets in ranking | Do they find the right isomer more often? | 62.4% to 69.7% with ¹H alone; no clear difference from the n+1 rule with ¹³C | Shown for information |

The weighted mean is the most instructive failure. It did best on the test group, probably because the table's sources knew many of those compounds. On recent papers, and on unseen own compounds (¹³C, one conformer: 0.690 against 0.659 ppm), mixing in the less accurate table made a good network worse.

## 5 Benchmark and validation

**Final comparison.** On recent papers, the list error of the table was 1.7 times that of averaged CSP5 for both nuclei (Figure {{ref:benchmark}}): 1.25 [1.21, 1.30] against 0.718 [0.682, 0.755] ppm for ¹³C, and 0.146 [0.142, 0.151] against 0.0865 [0.0832, 0.0899] ppm for ¹H. Table S2 gives medians. None of the scored structures shares its constitution with any of 1,384,219 training constitutions.

{{FIG:benchmark}}
Caption: Mean list error on recent papers for the table, CSP5 with one conformer, CSP5 averaged over conformers, and three further trained networks averaged, also over conformers.

List errors were larger for compounds less similar to the training data (Figure {{ref:similarity}}): for ¹³C 0.95 ppm below a similarity of 0.4 and 0.54 ppm from 0.7 upwards, for ¹H 0.104 and 0.072 ppm. The network had the lower error in every class. Other differences between the classes, such as solvent or list quality, were not separated.

{{FIG:similarity}}
Caption: List error of the networks in use (¹³C: CSP5; ¹H: one further trained network) and of the lookup table on recent papers, by similarity to the closest training compound (Tanimoto coefficient of Morgan fingerprints, radius 2, 1,024 bits, without stereochemistry; 1 means the same fingerprint). Lines are 95% intervals over papers. The classes hold 778, 2,254, 2,451, 1,340 and 707 ¹³C lists and 730, 2,172, 2,312, 1,213 and 656 ¹H lists.

**Further training.** Averaging three networks may lower the error without better training, so we also compared a single one with CSP5.

Table: Lead of the further trained networks over CSP5 in list error, all averaged over conformers, with 95% intervals.
| Test set | Nucleus | Networks | Lead (ppm) | Relative lead |
|---|---|---|---|---|
| Unseen own compounds | ¹³C | One | 0.028 | 4.6% [3.0, 6.2] |
| Unseen own compounds | ¹³C | Three | 0.035 | 5.7% [4.2, 7.2] |
| Unseen own compounds | ¹H | One | 0.006 | 3.8% [2.8, 4.9] |
| Unseen own compounds | ¹H | Three | 0.006 | 4.0% [3.1, 5.0] |
| Recent papers | ¹³C | One | 0.0039 | 0.5% [−0.3, 1.4] |
| Recent papers | ¹³C | Three | 0.0078 | 1.1% [0.2, 1.9] |
| Recent papers | ¹H | One (in use) | 0.0019 | 2.2% [0.9, 3.4] |
| Recent papers | ¹H | Three | 0.0029 | 3.3% [2.2, 4.5] |

For ¹³C the lead nearly vanished outside our own sources, for one network as for three. Adaptation to our kind of spectra and compounds is the likely reason, but different chemistry and more faulty lists may contribute. An in-house test free of training compounds and papers thus still overstated the benefit. For ¹H the two sets agreed better.

On recent papers the ¹H leads are statistically clear (p < 0.001), although this set also served to choose the network. The ¹³C lead of three networks (p = 0.019) would not survive a correction for the variants tried, and for one network none was shown (p = 0.22). We therefore adopted one further trained network for ¹H and kept CSP5 for ¹³C.

Both gains are small in practice. The same compound measured twice in the same solvent differs by about 0.2 ppm (¹³C) and 0.04 to 0.1 ppm (¹H); for replicates in NMRexp, mean differences of 0.206 and 0.026 ppm are reported [@wang2025]. The ¹H list error (0.085 ppm) lies within our range of 0.04 to 0.1 ppm, but above the 0.026 ppm reported for NMRexp. This does not mean that ¹H shifts are predicted as well as they are measured: against assigned peaks the error is larger (next paragraph). The ¹³C list error is more than three times the reproducibility, in part because of faulty lists.

**From list error to error per atom.** We scored the author-assigned signals of the test group both ways, with identical predictions.

Table: The same predictions scored against the assigned peak and as unassigned lists (test group, authors' signals; ¹³C 1,694 signals of 201 compounds, ¹H 977 of 194; table of 28 December 2026; CSP5 with one conformer). Mean with 95% interval / median, in ppm.
| Method | Nucleus | Against the assigned peak | As lists |
|---|---|---|---|
| CSP5 | ¹³C | 1.81 [1.49, 2.23] / 0.73 | 1.21 / 0.63 |
| CSP5 | ¹H | 0.140 [0.115, 0.173] / 0.065 | 0.097 / 0.056 |
| Table | ¹³C | 2.14 [1.79, 2.59] / 0.82 | 1.38 / 0.73 |
| Table | ¹H | 0.185 [0.160, 0.213] / 0.097 | 0.131 / not determined |

List scoring lowered the mean by about a third. The cap explains part of this (CSP5 with the cap alone: 1.55 and 0.126 ppm), the free pairing the rest. These lists are complete, so the factor need not hold for recent papers. The order of the methods did not change. Assignments contain errors too (Supplementary details).

**Ranges.** On author-assigned test signals, the table's ranges held 84% (¹³C) and 91% (¹H), those of the weighted mean 83% and 84%, all but the table's ¹H ranges below the intended 90%. On lists, the displayed ranges held 96% and 95% on recent papers (1,600 compounds) and 97% and 86% on unseen own compounds. This is flattering, because the best-fitting peak is used. The ranges are guides, not calibrated probabilities; width and coverage by class were not evaluated.

**Published values** cannot be ranked against ours, because chemistry, list quality and scoring differ.

Table: Published mean errors on other test sets, in ppm.
| Method | Test set | ¹³C | ¹H |
|---|---|---|---|
| CSP5 [@rowlands2026] | Exp22K (¹³C, measured); DFT8K (¹H, calculated, not measured) | 0.61 | 0.078 |
| CSP5 [@rowlands2026] | NMRexp | 1.05 | 0.134 |
| HOSE codes | nmrshiftdb2, as reported in [@jin2026] | 2.31 to 2.58 | 0.28 to 0.31 |
| NMRNet [@xu2024] | As reported in [@jin2026], not run by us | 1.01 to 1.15 | 0.18 to 0.20 |

## 6 Limitations

- **Chemistry.** Diastereotopic CH₂ hydrogens and methyl groups, and two identical alkyl groups on an amide nitrogen, as in a dimethylamide, are not distinguished. Temperature, pH, concentration and field are not modelled. Data are scarce for slowly rotating amides, tautomers, rare elements, organometallic compounds and charged species.
- **Conformers.** Populations come from a force field in vacuum and are approximate. Predicted shifts of flexible molecules can differ slightly between computers, because the conformer search does not always give the same geometries.
- **Independence.** Table and networks share nmrshiftdb2 and NMRexp. These two also stand for the training list of CSP5 0.3.3, which is not known to us, when we call a compound new to CSP5.
- **Data quality.** No person has checked the automatic assignments or the matched NMRexp lists.
- **Benchmark.** Recent papers lack assignments and served for model selection. Natural products, organometallic compounds and poor lists are probably under-represented. Differences between seeds were not evaluated. The five variants scored on recent papers were all compared on the same set. CSP5 is the only external network tested; commercial predictors were not.
- **Own ¹H data.** Some of our lists lack phenyl protons near 7.26 ppm, because the solvent region was cut out. This explains only part of the large ¹H errors on unseen own compounds.

## 7 Future directions

These are options, not commitments.

- **Validation:** a final test on papers published after 2 January 2027, scored once; release of the list of recent papers; expert review of the doubtful test signals.
- **Training:** use of all 1.17 million structures (an estimated 120 hours of graphics processor time), a joint network for both nuclei, and pretraining on calculated shifts.
- **Physics:** conformer energies from DFT or machine-learned potentials, and couplings predicted from three-dimensional structures.
- **Scope:** ¹⁹F, ³¹P and ¹⁵N; ranges recalibrated for the network; a model that reads whole spectra, with line shapes, overlap and couplings.

## 8 Practical guidance

Rules 1 to 3 follow from section 3.2, apart from the remarks on known compounds and stereoisomers; the others are our judgement.

1. **Use the network value, whatever the number of spheres.** We tested this only for compounds that are not in the table. If the compound itself is in the table, compare your spectrum with its measured shifts. If only a stereoisomer is known, its shifts are a guide, but they can differ by several ppm near the stereocentres.
2. **Use the number of spheres as a sign of confidence in both values.**
3. **If the two values differ, trust the network less, but do not switch to the table.** A large deviation from the measured peak was then about 2.5 times (¹³C) or 1.7 times (¹H) as frequent. Agreement is reassuring but no proof, because both share training data.
4. **Be careful with weak points:** C=N and C=S carbons, alkene carbons on O or N, acetals, and N-CH groups of tertiary amides.
5. **If all signals are displaced alike, check the referencing,** particularly in CD₃OD.
6. **If one signal is far off, check the peak, its assignment (HSQC, HMBC) and the structure near that atom.** A single outlier can be the only sign of a wrong regioisomer.
7. **Do not decide between close relatives by shifts alone.**

## 9 Data and code availability

The code is available at [github.com/NFDI4Chem/nmrkit](https://github.com/NFDI4Chem/nmrkit) (`app/modules/hose`, `docs`). CSP5 is available under the MIT licence [@rowlands2026]. The weights of our ¹H network have not been published yet, so others cannot at present reproduce its results. NMRexp and the COCONUT shifts are licensed under CC BY 4.0, DFT8K under the MIT licence, nmrshiftdb2 under its own licence. The list of recent papers (all CC BY) has not been released yet.

## References

- [@bremser1978] W. Bremser, HOSE - a novel substructure code, *Anal. Chim. Acta* 1978, 103, 355-365. https://doi.org/10.1016/S0003-2670(01)83100-7
- [@kuhn2019] S. Kuhn, S. R. Johnson, Stereo-Aware Extension of HOSE Codes, *ACS Omega* 2019. https://doi.org/10.1021/acsomega.9b00488
- [@rowlands2026] J. B. Rowlands, R. J. Lewis, P. Howe, J. M. Goodman, CSP5: large-scale neural chemical shift prediction from 2.5 million experimental NMR spectra, *Digital Discovery* 2026. https://doi.org/10.1039/D6DD00524A
- [@schutt2021] K. Schütt, O. Unke, M. Gastegger, Equivariant message passing for the prediction of tensorial properties and molecular spectra, *Proc. ICML*, PMLR 2021, 139, 9377-9388. https://proceedings.mlr.press/v139/schutt21a.html
- [@wang2025] J.-J. Wang et al., NMRexp: A database of 3.3 million experimental NMR spectra, *Sci. Data* 2025, 12, 1954. https://doi.org/10.1038/s41597-025-06245-5
- [@kuhn2015] S. Kuhn, N. E. Schlörer, Facilitating quality control for spectra assignments of small organic molecules: nmrshiftdb2, *Magn. Reson. Chem.* 2015, 53, 582-589. https://doi.org/10.1002/mrc.4263
- [@guan2021] Y. Guan et al., Real-time prediction of 1H and 13C chemical shifts with DFT accuracy using a 3D graph neural network, *Chem. Sci.* 2021, 12, 12012-12026. https://doi.org/10.1039/D1SC03343C
- [@chandrasekhar2025] V. Chandrasekhar et al., COCONUT 2.0, *Nucleic Acids Res.* 2025, 53, D634-D643. https://doi.org/10.1093/nar/gkae1063; predicted shifts: https://doi.org/10.5281/zenodo.24872451
- [@jin2026] Y. Jin et al., From Human Labels to Literature: Semi-Supervised Learning of NMR Chemical Shifts at Scale, *Proc. ICML*, PMLR 2026, 306, 54071-54088. https://proceedings.mlr.press/v306/jin26k.html
- [@xu2024] F. Xu et al., Towards a Unified Benchmark and Framework for Deep Learning-Based Prediction of NMR Chemical Shifts, arXiv 2408.15681. https://arxiv.org/abs/2408.15681
- [@riniker2015] S. Riniker, G. A. Landrum, Better Informed Distance Geometry, *J. Chem. Inf. Model.* 2015, 55, 2562-2574. https://doi.org/10.1021/acs.jcim.5b00654
- [@tosco2014] P. Tosco, N. Stiefl, G. Landrum, Bringing the MMFF force field to the RDKit, *J. Cheminform.* 2014, 6, 37. https://doi.org/10.1186/s13321-014-0037-3
- [@lowe2011] D. M. Lowe et al., Chemical Name to Structure: OPSIN, *J. Chem. Inf. Model.* 2011, 51, 739-753. https://doi.org/10.1021/ci100384d
- [@kotlyarov2026] R. Kotlyarov, A. Howarth, J. M. Goodman, DP5 without DFT, *Chem. Sci.* 2026. https://doi.org/10.1039/D5SC06988B

## Supplementary details

### Lookup table and assignment

- **Size (build of 30 December 2026):** 25,274,374 codes; 17.9 million with measured shifts, 3,836,860 with ¹H multiplicities from NMRexp.
- **Excluded contradictions:** mainly shifts at least 15 ppm (¹³C) or 2 ppm (¹H) from concordant values for the same surroundings, shifts unusual for the hybridisation, and authors' assignments more than 3 or 0.3 ppm from both CSP5 and nmrshiftdb2.
- **Referencing:** the ¹³C scale of our spectra was set by the solvent or reference line. ¹³C shifts of the biomolecular database BMRB, referenced to DSS, were lowered by 2.66 ppm. Spectra in water without a reference were left out.
- **Matching with CSP5:** on about 36,000 samples the matches rose from 71,026 to 178,525 (¹³C) and from 31,828 to 57,037 (¹H).
- **Range of the table value:** learned from known shifts predicted without their own constitution.

### Training settings

- **Optimiser:** AdamW, learning rate 10⁻⁴, weight decay 10⁻⁴, cosine schedule with warm-up of up to 1,000 steps, gradients clipped at 1.0.
- **Duration:** ten passes; the last pass was used, without early stopping. 2% of the constitutions were held out for monitoring.
- **Batches:** 6,000 atoms; molecules of up to 80 heavy atoms.
- **Loss:** absolute error. Assigned shifts had weight 1, lists without assignment 0.2. Pairing costs in training were the same as in scoring (section 2.8).
- **Weights:** exponential moving average with factor 0.999.
- **Structures:** ETKDGv3 embedding and up to 200 steps of minimisation with MMFF94, or with UFF where MMFF94 lacked parameters.
- **Network:** six rounds of message passing; at most 20 neighbours within 5 Å.
- **Licences:** samples without a licence, or with one that forbids derivatives, were left out.
- **Hardware:** NVIDIA A100 processors of the cluster "Draco" of the University of Jena; 28.7 hours for all networks whose results are given here.
- **Software:** CSP5 0.3.3; analyses with RDKit 2026.09 and PyTorch 2.5.

### Training data and variants

- Lists by nucleus (¹³C / ¹H): our own unassigned 29,000 / 32,000; NMRexp 136,000 / 143,000; lists that CSP5 had excluded 206,399 / 202,037. Nearly all of the last belong to molecules with two or more stereocentres. They were used only if they fitted CSP5 as well as 95% of our own lists did.
- About 20,700 of our measured compounds occur in neither NMRexp nor nmrshiftdb2.
- The small network of our own was trained on 889,000 shifts of 77,000 structures.

Table: S1. Training variants. List error in ppm, ¹³C / ¹H. Every variant was run as three networks, which were averaged, except where one network is stated. To judge a training, compare it with CSP5 for the same treatment of conformers. The first series (one conformer) was scored on 821 (¹³C) and 816 (¹H) unseen own compounds, the later values on 868 and about 873 lists. CSP5 with one conformer had the same mean error on both sets.
| Start | Training data | Conformers in training | Conformers in prediction | Networks | Unseen own compounds | Recent papers |
|---|---|---|---|---|---|---|
| CSP5 as published | None added | Not applicable | One | One | 0.659 / 0.153 | 0.739 / 0.0891 |
| CSP5 as published | None added | Not applicable | Averaged | One | 0.618 / 0.151 | 0.718 / 0.0865 |
| CSP5 | Public assigned: mainly nmrshiftdb2 (50,450 assigned lists) | One | One | Three | 0.657 / 0.153 | Not tested |
| CSP5 | As above, and own (60,869 lists; 1,945 assigned by authors) | One | One | Three | 0.645 / 0.151 | Not tested |
| CSP5 | All: as above, and NMRexp (278,987 lists from a sample of 150,000 structures) | One | One | Three | 0.631 / 0.150 | 0.717 / 0.0850 (averaged) |
| Random weights | All, as above | One | One | Three | 0.742 / 0.159 | Not tested |
| CSP5 | All | Drawn by weight | Averaged | Three | 0.593 / 0.146 | 0.715 / 0.0844 |
| CSP5 (final design) | All, and 408,436 lists that CSP5 had excluded | Drawn by weight | Averaged | Three | 0.583 / 0.145 | 0.710 / 0.0836 |
| CSP5 (final design) | As above | Drawn by weight | Averaged | One | 0.590 / 0.145 | 0.714 / 0.0846 |
| CSP5 (final design) | As above | Drawn by weight | One | Three | Not listed | 0.729 / 0.0861 |
| CSP5 | As the final design, lists cleaned (¹³C only) | Drawn by weight | Averaged | Three | 0.582 / not trained | 0.709 / not trained |
| CSP5 | As the final design, lists cleaned, weak kinds of atoms with weight 4 | Drawn by weight | Averaged | Three | 0.579 / 0.145 | 0.708 / 0.0838 |
| CSP5 | As above | Drawn by weight | Averaged | One | 0.585 / 0.147 | 0.713 / 0.0846 |

### Selection and scoring of lists

- A list was tested only if it had at most 2 (¹³C) or 3 (¹H) peaks fewer and at most 5 more than the expected signals. For lists from papers, the ¹H integrals also had to add up.
- ¹H multiplets given as a range were scored at the midpoint.
- Solvent and reference peaks were removed from our own lists.
- On recent papers, with the networks in use, 93.7% of the ¹³C signals had a peak of their own, 5.7% shared one and 0.6% had none; for ¹H 84.0%, 15.4% and 0.6%. Without the costs, and without the signals lacking a peak, the mean error was 0.60 ppm (median 0.33) for ¹³C and 0.064 ppm (median 0.037) for ¹H.

### Benchmark on recent papers in full

Table: S2. List error on recent papers in ppm, mean with 95% interval / median. Networks are averaged over conformers.
| Method | ¹³C | ¹H |
|---|---|---|
| Lookup table | 1.25 [1.21, 1.30] / 0.70 | 0.146 [0.142, 0.151] / 0.095 |
| CSP5 | 0.718 [0.682, 0.755] / 0.35 | 0.0865 [0.0832, 0.0899] / 0.048 |
| Further trained, one network | 0.714 [0.678, 0.752] / 0.34 | 0.0846 [0.0812, 0.0882] / 0.046 |
| Further trained, three networks | 0.710 [0.674, 0.748] / 0.34 | 0.0836 [0.0803, 0.0871] / 0.046 |

The table gave values for 7,530 ¹³C and 7,083 ¹H lists. On unseen own compounds (first series) its list error was 1.113 ppm (¹³C) and 0.193 ppm (¹H).

Table: S3. List error of the networks in use on recent papers by solvent, in ppm, with the number of lists. D₂O had fewer than 50 lists.
| Solvent | ¹³C (CSP5) | ¹H (one further trained network) |
|---|---|---|
| CDCl₃ | 0.585 (3,555) | 0.0755 (3,210) |
| DMSO-d₆ | 0.786 (3,407) | 0.0900 (3,359) |
| CD₃OD | 1.22 (405) | 0.105 (372) |
| Acetone-d₆ | 0.80 (81) | 0.093 (60) |

### Faults in the test data

- **Doubtful assignments:** 50 of the 1,694 author-assigned ¹³C signals of the test group are doubtful, for instance because of an exchange. Without them the mean error against the assigned peak is 1.41 ppm for CSP5 (one conformer) and 1.72 ppm for the table. Both predictors helped to find these signals, so these values are probably too low.
- **Cleaned lists of recent papers:** displaced lists were moved back, and signals or lists were removed only if the table, CSP5 and our network agreed. The list error of averaged CSP5 fell to 0.670 ppm (¹³C) and 0.0842 ppm (¹H). As the networks took part in the cleaning, models are compared only on the original lists.

### Causes of large errors

The table, where it knew at least four spheres, decided as follows. The list was held at fault if table and network agreed but the list had no peak near this value; an error common to both would therefore count against the list. The pairing was held at fault if they agreed and such a peak existed but had been given to another signal. The network was held at fault if the table agreed with the peak. Where the table alone called a signal missing from the list, the networks found a fitting peak in about 31% (¹³C) and 64% (¹H) of cases. These shares are not error rates against known assignments.

### Structure check and ranking

A structure is rejected if at least two signals are missing and either fewer than 70% of the expected signals are found and fewer than 70% of the peaks explained, or fewer than 50% and 85%. All other cases that are not accepted are undecided.

The isomers in the ranking test (section 3.5) were the nearest known isomers and others made by moving one group by up to three bonds.
