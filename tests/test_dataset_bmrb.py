"""The BMRB source, tested on a made-up entry."""
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from app.modules.dataset.common import Blocked
from app.modules.dataset.sources import bmrb

STAR = """data_bmse000001
save_entry_information
   _Entry.ID          bmse000001
   _Entry.Title
;
menthol
;
   _Entry.Type        ?     # not given
   _Entry.DOI         10.13018/BMSE000001
   _Entry.Last_release_date  2013-03-26
   loop_
      _Entry_author.Given_name
      _Entry_author.Family_name
     Ann   "O'Hara"
     Bo    ?
   stop_
   loop_
      _Release.Date
     2006-02-23
     2017-12-19
   stop_
save_
save_chem_comp_1
   _Chem_comp.Name        L-Menthol
   _Chem_comp.InChI_code  InChI=1S/CH4/h1H4
   _Chem_comp.Formula     'C H4'
   loop_
      _Chem_comp_common_name.Name
      _Chem_comp_common_name.Type
     '5'-methyl; other name'  synonym
   stop_
save_
save_sample
   loop_
      _Sample_component.Mol_common_name
      _Sample_component.Type
      _Sample_component.Concentration_val
      _Sample_component.Sample_ID
     menthol        Solute   5   1
     Chloroform-d   Solvent  100 1
     D2O            Solvent  10  2
     H2O            Solvent  90  2
   stop_
   loop_
      _Chem_shift_ref.Atom_type
      _Chem_shift_ref.Mol_common_name
     H  TMS
     C  DSS
   stop_
save_
save_experiments
   loop_
      _Experiment.ID
      _Experiment.Name
      _Experiment.Sample_ID
     1  '1D 1H, 0.5 mM'  2
     2  '1D 1H'          1
     3  '1D 13C'         1
     4  '1D 1H'          ?
   stop_
   loop_
      _Experiment_file.Experiment_ID
      _Experiment_file.Name
      _Experiment_file.Directory_path
     1  1  nmr/set02/
     2  1  nmr/set01/
     2  a.png  nmr/set01/spectra/1H
     3  1  nmr/set04/
     4  1  nmr/set05/
   stop_
save_
"""
FILES = ["bmse000001.mol", "nmr/set01/1/fid", "nmr/set02/1/fid", "nmr/set04/1/fid"]


def entry_zip() -> bytes:
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for name in FILES:
            z.writestr(name, name)
    return data.getvalue()


def answer(url: str) -> bytes:
    if url == bmrb.ENTRIES:
        return b'<a href="bmse000001/">x</a> <a href="bmse010001/">x</a> <a href="bmst000001/">calculated</a>'
    if url.endswith("bmse000001.str"):
        return STAR.encode()
    if url.endswith("bmse010001.str"):
        return b"data_bmse010001\n_Entry.ID bmse010001\n"
    return entry_zip()


class BmrbTests(unittest.TestCase):
    def setUp(self):
        self.source = bmrb.Bmrb(fetch_url=answer)
        self.samples = {s.path: s for s in self.source.samples()}

    def test_one_sample_for_each_physical_sample(self):
        self.assertEqual(set(self.samples), {"bmse000001/sample_1", "bmse000001/sample_2", "bmse000001/set05"})

    def test_facts(self):
        sample = self.samples["bmse000001/sample_1"]
        self.assertEqual((sample.title, sample.name, sample.formula), ("menthol", "L-Menthol", "CH4"))
        self.assertEqual((sample.credit, sample.version), ("Ann O'Hara; Bo", "2017-12-19"))
        self.assertIn("5'-methyl  other name", sample.clues.split(";"))
        self.assertEqual(sample.review, "")

    def test_solvent_and_reference(self):
        self.assertEqual({p.split("/")[1]: s.solvent for p, s in self.samples.items()},
                         {"sample_1": "CDCl3", "sample_2": "H2O+D2O", "set05": ""})
        self.assertEqual(self.samples["bmse000001/sample_1"].note, "shift reference stated by BMRB: H TMS, C DSS")

    def test_fetch_keeps_only_the_spectra_of_the_sample(self):
        with tempfile.TemporaryDirectory() as folder:
            self.source.fetch(self.samples["bmse000001/sample_1"], Path(folder))
            with zipfile.ZipFile(Path(folder) / "bmse000001.zip") as z:
                self.assertEqual(z.namelist(), ["bmse000001.mol", "nmr/set01/1/fid", "nmr/set04/1/fid"])

    def test_missing_spectra(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(Blocked):
            self.source.fetch(self.samples["bmse000001/set05"], Path(folder))


if __name__ == "__main__":
    unittest.main()
