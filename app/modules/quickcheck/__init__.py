"""Check whether the measured spectra of a compound fit its structure, and store a report.

Shifts are predicted from the structure with nmrshiftdb2's own HOSE code predictor, the method behind
its QuickCheck. It runs on this computer, so no structure or shift is sent anywhere. The predicted
shifts are only used for the comparison and only written to the report.
"""
