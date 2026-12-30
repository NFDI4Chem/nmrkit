"""AILSA's reader for processed Bruker spectra, without the raw data.

It opens fid or ser although it only takes the parameters from there. So it failed for spectra that were sent without the raw files, and
read hundreds of megabytes for nothing in others.
"""

from types import SimpleNamespace

import nmrglue
from ailsa.readers import bruker

bruker.ng = SimpleNamespace(fileiobase=nmrglue.fileiobase, bruker=SimpleNamespace(
    read=lambda folder: (nmrglue.bruker.read_acqus_file(folder), None), read_pdata=nmrglue.bruker.read_pdata, guess_udic=nmrglue.bruker.guess_udic))
BrukerReader = bruker.BrukerReader
