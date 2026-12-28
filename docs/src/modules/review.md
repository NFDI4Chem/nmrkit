# Review

`dataset review` looks at the dataset as an experienced spectroscopist would, and lists what does not
add up, with the reason and a suggested fix. [Quick check](./quickcheck) asks whether the peaks fit the
structure; the review asks whether signals, scales, solvents, 2D axes, stored peaks and structures can
be trusted at all. It changes nothing in the dataset.

```bash
python -m app.cli dataset review --bucket my-bucket --all
python -m app.cli dataset review --bucket my-bucket --source nmrxiv     # or sample ids
```

It needs RDKit and the `AWS_` variables. Run it after every import: only samples that are new or have
changed are read again.

| File | Content |
|------|---------|
| `review/report.html` | The page to read: how many samples break which rule, in which source, with examples |
| `review/findings.csv` | Every finding: sample or compound, experiment, what was seen, suggested fix |
| `review/scales.csv` | What to add to the shifts of a spectrum to bring it onto the TMS scale, with the evidence and the stored reference frequency |
| `review/measured.csv` | Written by people, read by the command: scales measured by hand, which replace its own rows in `scales.csv`. Columns `id`, `experiment`, `nucleus`, `add_ppm`, `certain`, `reason`, `evidence`, `solvent` |
| `review/disputed.csv` | Spectra that sit under two compounds; leave them out of shift tables and structure matching |
| `review/summary.json` | The numbers of the page |
| `review/facts.jsonl.gz` | What was read from each sample, so that the next run is quick |

The files hold ids and structures' formulas, no compound names. Never copy them into `anonymised/`.

## How it judges

- **Solvent and scale** come from the ¹³C signal itself. Deuterium splits each solvent into a pattern of
  known spacing (CDCl₃ three lines 32 Hz apart, DMSO-d₆ seven lines 21 Hz apart), which is recognised
  wherever it lies. Its distance from the literature value (Fulmer et al., *Organometallics* 2010, 29,
  2176) tells whether the scale is right, was never calibrated, follows DSS, or belongs to a spectrometer
  that was locked on another solvent.
- **¹H and ¹³C** are compared through the IUPAC frequency ratio 0.25145020, for spectra of one instrument.
- **2D axes** are compared with the 1D spectra of the sample, and ¹H,¹H spectra with their own diagonal.
- **Identical measurements** are found by the checksum of the raw signal.

## Correcting shifts

`review/scales.csv` is a list; no spectrum is changed. Add `add_ppm` to the shifts of a spectrum if `certain` is
`yes`. The evidence is the solvent signal, a known lock error, or the distance between the zeros of ¹³C and ¹H.
Rows with `no` need a look at the spectrum first. Offsets below 0.3 ppm are not listed, because good laboratories
differ by as much. A ¹H spectrum is listed for a wrong lock only if its own signals do not contradict the move, because
it may have been measured in another tube. The list covers 1D spectra; a wrong lock moves the 2D spectra of the same tube too.

## Limits

It reads the raw signal of 1D Bruker and JEOL spectra, and of Varian and
JCAMP-DX files the settings. 2D spectra are judged by the peaks stored in `standardised/`, so samples
without a bag are not checked for that. A finding is a reason to look, not a proof.

## Rules

### Wrong

| Rule | What it means | Fix |
|------|---------------|-----|
| `wrong-lock` | **Locked on another solvent than the one chosen.** The spectrometer sets 0 ppm from the solvent the user picks. If another one is in the tube, every shift is off by the difference of the two lock signals, about 5 ppm between CDCl3 and DMSO, in 1H and 13C alike. | Correct the solvent and move the scale of all spectra of the sample onto the solvent's 13C signal, as done for the first source. |
| `wrong-solvent` | **Another solvent than the label says.** Shifts depend on the solvent, and the solvent's own signals are taken for signals of the compound. | Correct the solvent. The scale is right. |
| `scale-off` | **13C scale calibrated to a wrong value.** The solvent signal is not where it belongs. Often TopSpin's automatic referencing took another signal near 0 ppm for TMS: with silicone grease (1.19 ppm) CDCl3 then reads 76.0. | Calibrate on the solvent signal, after a look at the spectrum. |
| `wrong-nucleus-frequency` | **Reference frequency belongs to another nucleus.** The ppm scale is then meaningless. | Take the reference frequency from the acquisition parameters. |
| `mirrored-signal` | **Raw signal is the mirror image of the finished spectrum.** Varian data converted to Bruker files can turn the other way round. Processed again, all shifts are wrong. | Take the complex conjugate of the raw signal before the Fourier transform. |
| `empty-signal` | **Signal file without a signal.** There is nothing to process. | Leave the spectrum out. |
| `second-axis` | **2D spectrum with a displaced second axis.** The diagonal of a 1H,1H spectrum must join equal shifts. All its cross peaks are assigned to wrong protons. | Process again with the right quadrature method (States-TPPI and TPPI need the half-width shift). |
| `same-signal-two-compounds` | **One measurement under two compounds.** The raw signals are identical to the last bit, so at least one of the compounds has a wrong spectrum. | Compare with both structures; withhold the sample that does not fit, and tell the source. |
| `element` | **Spectrum of an element the compound does not have.** The structure, the label or the sample is wrong, or a counter-ion or reference was left out. | Check structure and sample; add the missing part. |
| `stray-fragment` | **Loose pieces in the structure.** A methyl label that is not bonded reads as methane. Formula, hydrogen count and InChIKey are wrong, and the compound counts as a new one. | Correct the structure from the name or the source, then rebuild the compound table. |
| `open-valence` | **Atoms with open valences in the structure.** An oxygen drawn without its hydrogen or bond makes the structure a radical, and predictions for it are wrong. | Correct the structure. Leave it if the compound is a stable radical. |
| `formula` | **Formula and structure disagree.** One of them belongs to another compound. | Check against the source. |
| `placeholder` | **Placeholder instead of a compound.** The same structure is listed beside unrelated compounds and never by itself, so nobody measured it. | Take it out of the samples and the compound table. |

### Look at it

| Rule | What it means | Fix |
|------|---------------|-----|
| `solvent-absent` | **The solvent of the label does not show in the 13C spectrum.** A deuterated organic solvent always shows in 13C. Without it, the sample was probably in D2O and the label is a leftover. | Look the solvent up at the source; do not use the label. |
| `not-calibrated` | **Scale never calibrated.** The software's default scale is off by a fixed amount for each solvent. A spectroscopist calibrates on the solvent or TMS first. | Move the 13C scale onto the solvent signal. For solvents without a visible signal use the 1H scale and the IUPAC ratio. |
| `two-scales` | **1H and 13C are not on the same scale.** Both nuclei share one magnetic field, so the zero of 13C follows from that of 1H (IUPAC, ratio 0.25145020). Here it does not. | Calibrate both nuclei on the same reference. |
| `several-solvents` | **One sample, several solvents.** One tube holds one solution. Spectra in different solvents belong to different samples, and their shifts must not be mixed. | Correct labels that are only leftovers; otherwise split the sample by solvent. |
| `nucleus-name` | **Nucleus missing or not named as usual.** Programs that look for 1H or 13C skip the spectrum. | Work the nucleus out from the frequency and write it as 1H, 13C and so on. |
| `no-signal` | **Nothing above the noise.** Peaks picked from such a spectrum are noise, and missing peaks mean nothing. | Leave it out of peak lists and training. |
| `phase` | **Large negative signals in a spectrum that should have none.** The phase is wrong, or it is an edited experiment under a plain name. Integrals and picked peaks are not reliable. | Phase it again; if CH and CH2 have opposite signs, name it as an edited experiment. |
| `narrow-window` | **13C window too narrow for the compound.** A carbonyl carbon lies outside the measured range. It is missing, or folded back to a wrong place. | Mark the spectrum as incomplete, so that a missing carbon is not held against the structure. |
| `2d-offset` | **2D axis does not agree with the 1D spectrum.** The same proton or carbon must have the same shift in both. | Calibrate the 2D spectrum on the 1D spectrum of the same sample. |
| `missed-peaks` | **Stored 13C peaks miss most of the carbons.** The spectrum shows the signals, but fewer than half of the expected carbons are in the stored peak list. The automatic threshold follows the strongest line, often the solvent. | Pick again with a threshold set by the noise, after taking the solvent out. |
| `2d-noise` | **Far more HSQC peaks than the compound has CH groups.** Most of these stored peaks are noise or ridges, not correlations. | Raise the threshold, drop t1 ridges, and accept only peaks that meet a 1H and a 13C signal. |

### Good to know

| Rule | What it means | Fix |
|------|---------------|-----|
| `dss-scale` | **13C on the DSS scale.** Biochemists put 0 ppm of 13C on DSS, chemists on TMS. The same carbon reads about 2.7 ppm higher on the DSS scale. | Keep the data, record the reference, and convert to one scale wherever shifts of several sources are compared. |
| `temperature` | **Impossible temperature.** No solution is measured there: the temperature unit was off or the value was never set. | Treat the temperature as unknown. |
| `first-point-spike` | **First point of the raw signal is a spike.** Processing the raw signal as it is lifts the whole baseline. The spectra processed at the instrument are fine. | Use the processed spectrum, or replace the first point (backward linear prediction) before the Fourier transform. |
| `integral-scale` | **1H integrals not scaled to the number of hydrogens.** Integrals are read as numbers of hydrogens. Here they add up to 100 whatever the compound. | Leave out solvent, water and reference signals, then scale to the hydrogens of the formula. |
| `same-signal-two-samples` | **One measurement counted as two samples.** It is no second, independent measurement, and must not be on both sides of a training split. | Keep one for training and statistics, link the other to it. |
