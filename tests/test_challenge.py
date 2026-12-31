"""The samples without a compound, and what people suggest for them."""
import argparse
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from app.modules import challenge
from app.modules.dataset_browser import BucketStore, create_app
from tests.test_dataset_browser import HERE, FakeS3

KNOWN, ONE, TWO, WRONG, NO_BAG, LINKED = (f"N2345678{x}" for x in "ABCDEF")
MISSING = "no structure found for compound 3a of the paper"


def files():
    return {
        "original/index.csv": ("\ufeffid,source,inchikey,smiles,review,doi\n"
                               f"{KNOWN},acs,LFQSCWFLJHTTHZ-UHFFFAOYSA-N,CCO,,10.1/x\n{ONE},acs,,,{MISSING},10.1/x\n{TWO},lab,,,,\n"
                               f"{WRONG},acs,,,{MISSING}; the structure found does not fit the spectra,10.1/x\n{NO_BAG},acs,,,{MISSING},10.1/x\n{LINKED},lab,,,,\n").encode(),
        "standardised/index.csv": ("\ufeffid,nuclei\n" + "".join(f"{i},1H;13C;19F\n" for i in (KNOWN, ONE, TWO, WRONG, LINKED))).encode(),
        "original/compound-samples.csv": f"\ufeffcompound_id,sample_id,source\nC2345678A,{KNOWN},acs\nC2345678B,{LINKED},lab\n,{ONE},acs\n".encode(),
        challenge.FORMULAS: f"\ufeffsample_id,formula,printed_formula,grade\n{ONE},C3H6O,C3H7O,A\n".encode(),
    }


class ChallengeTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        (self.work / "index.html").write_text("app")
        self.s3 = FakeS3(files())
        self.app = TestClient(create_app(BucketStore(self.s3, "b"), "", self.work, user_header="X-User"), base_url="http://localhost:8765",
                              raise_server_exceptions=False)

    def suggest(self, person, structure, sid=ONE, **more):
        return self.app.put(f"/api/samples/{sid}/suggestion", json={"structure": structure, **more}, headers={**HERE, "X-User": person})

    def seen(self, person):
        return self.app.get("/api/suggestions", headers={"X-User": person}).json()

    def propose(self, smiles="CC=O", inchikey="IKHGUXGNUITLKF-UHFFFAOYSA-N"):
        self.s3.files["ailsa/proposals.json"] = json.dumps({"runs": [{"case": "CASE301", "sample": ONE, "proposed": smiles, "inchikey": inchikey},
                                                                     {"case": "CASE302", "sample": TWO, "proposed": "", "inchikey": ""}]}).encode()

    def review(self, person, verdict, case="CASE301", proposed="CC=O", **more):
        return self.app.put(f"/api/ailsa/{case}/review", json={"verdict": verdict, "proposed": proposed, **more}, headers={**HERE, "X-User": person})

    def reviews(self, person):
        return self.app.get("/api/ailsa/reviews", headers={"X-User": person}).json()["reviews"]

    def test_newcomers_do_not_confirm(self):
        """Anybody can sign in with ORCID, so two of them are not enough."""
        self.propose()
        new = "0000-0002-1825-0097"
        self.assertEqual(self.review(new, "correct").status_code, 200)
        self.assertEqual(self.reviews(new)["CASE301"]["counts"], {})
        self.assertEqual(self.reviews(new)["CASE301"]["mine"]["verdict"], "correct")
        self.review("bob", "correct")
        self.assertEqual(self.reviews("eve")["CASE301"]["counts"], {"correct": 1})
        self.assertIn(new, self.reviews("bob")["CASE301"]["theirs"])
        for who, status in ((new, 403), ("bob", 404)):
            head = {**HERE, "X-User": who}
            self.assertEqual(self.app.put(f"/api/samples/{NO_BAG}/metadata", json={"revision": 0, "fields": {}}, headers=head).status_code, status)
            self.assertEqual(self.app.put(f"/api/issues/{'a' * 12}", json={"person": "bob", "done": True}, headers=head).status_code, status)
            self.assertEqual(self.app.get("/api/settings", headers=head).json()["newcomer"], who == new)

    def test_people_confirm_what_ailsa_proposed(self):
        self.propose()
        self.assertTrue(self.app.get("/api/settings").json()["proposals"])
        self.assertEqual(self.reviews("bob"), {})
        self.assertEqual(self.review("bob", "correct", note="fits").json()["review"]["counts"], {"correct": 1})
        self.assertEqual(sorted(set(self.s3.files) - set(files())), ["ailsa/proposals.json", f"history/{ONE}.jsonl", "reviews/bob.json"])  # nothing else is written
        self.assertEqual(self.reviews("eve"), {"CASE301": {"mine": None, "counts": {"correct": 1}, "theirs": {}}})
        found = self.review("eve", "wrong", structure="OCC").json()["review"]
        self.assertEqual((found["mine"]["structure"]["smiles"], found["mine"]["sample"], found["theirs"]["bob"]["note"]), ("CCO", ONE, "fits"))
        self.assertEqual(self.review("eve", "").json()["review"]["counts"], {"correct": 1})

    def test_a_review_needs_the_structure_that_is_there(self):
        self.propose()
        self.assertEqual(self.review("", "correct").status_code, 403)
        self.assertEqual(self.review("bob", "correct", case="CASE302", proposed="").status_code, 404)
        self.assertEqual(self.review("bob", "correct", proposed="CCO").status_code, 409)
        self.assertEqual(self.review("bob", "wrong", structure="O=CC").status_code, 422)
        self.assertEqual(self.review("bob", "correct").status_code, 200)
        self.propose("CCO", "LFQSCWFLJHTTHZ-UHFFFAOYSA-N")  # run again, with another answer
        self.assertEqual(self.reviews("bob"), {})

    def test_does_not_tell_what_ailsa_proposed_before_your_own(self):
        self.propose()
        self.suggest("bob", "CCO")
        self.assertEqual(self.seen("bob")["samples"][ONE]["ailsa"], {"case": "CASE301", "proposed": "CC=O", "inchikey": "IKHGUXGNUITLKF-UHFFFAOYSA-N"})
        self.assertNotIn("ailsa", self.seen("eve")["samples"][ONE])

    def test_lists_only_samples_with_spectra_and_without_a_compound(self):
        self.assertEqual(self.app.get("/api/challenge").json(), {
            ONE: {"formula": "C3H6O", "grade": "A", "doi": "10.1/x", "number": "3a"}, TWO: {"formula": "", "grade": "", "doi": "", "number": ""}})

    def test_keeps_a_suggestion_even_if_its_formula_does_not_fit(self):
        mine = self.suggest("bob", "OCC", sure="likely", note=" maybe ").json()["sample"]["mine"]
        self.assertEqual({k: mine[k] for k in ("smiles", "formula", "formula_in_paper", "sure", "note", "saw_paper")},
                         {"smiles": "CCO", "formula": "C2H6O", "formula_in_paper": "C3H6O", "sure": "likely", "note": "maybe", "saw_paper": False})
        self.assertEqual(sorted(set(self.s3.files) - set(files())), [f"history/{ONE}.jsonl", "suggestions/bob.json"])  # nothing else is written

    def test_shows_the_suggestions_of_others_only_after_your_own(self):
        self.suggest("bob", "CC(C)=O", note="acetone")
        before = self.app.get("/api/suggestions", headers={"X-User": "eve"})
        self.assertEqual(before.json()["samples"][ONE], {"mine": None, "others": 1, "theirs": {}})
        self.assertNotIn("CC(C)=O", before.text)
        after = self.suggest("eve", "C=CCO").json()["sample"]
        self.assertEqual((after["mine"]["smiles"], after["theirs"]["bob"]["smiles"]), ("C=CCO", "CC(C)=O"))
        self.assertEqual(self.seen("eve")["people"], {"bob": 1, "eve": 1})
        self.assertEqual(self.suggest("eve", "").json()["sample"], {"mine": None, "others": 1, "theirs": {}})
        self.assertEqual(self.seen("eve")["people"], {"bob": 1})

    def test_remembers_that_somebody_has_seen_the_paper(self):
        self.suggest("bob", "CCO", saw_paper=True)
        self.assertTrue(self.suggest("bob", "CCC").json()["sample"]["mine"]["saw_paper"])

    def test_refuses_what_it_cannot_keep(self):
        self.assertEqual(self.suggest("", "CCO").status_code, 403)
        self.assertEqual(self.suggest("bob", "C(").status_code, 422)
        for sid in (KNOWN, WRONG, NO_BAG, LINKED):
            self.assertEqual(self.suggest("bob", "CCO", sid=sid).status_code, 404, sid)
        self.assertFalse([k for k in self.s3.files if k.startswith("suggestions/")])

    def test_a_suggestion_can_be_taken_back_after_the_sample_got_a_compound(self):
        self.suggest("bob", "CCO")
        index = self.s3.files["original/index.csv"].decode().replace(f"{ONE},acs,,", f"{ONE},acs,LFQSCWFLJHTTHZ-UHFFFAOYSA-N,CCO")
        self.s3.files["original/index.csv"] = index.encode()
        self.assertEqual(self.suggest("bob", "").status_code, 200)
        self.assertEqual(json.loads(self.s3.files["suggestions/bob.json"])["suggestions"], {})

    def test_stores_only_formulas_worth_showing(self):
        table = self.work / "table.csv"
        rows = [(ONE, "C9H9FO", "A"), (TWO, "C9H10O", "B"), (KNOWN, "C9H9FO", "A"), (TWO, "C9H9FO", "C"), (TWO, "C9H8FNaO", "B"), (TWO, "C9H9FO", "A", ""),
                (TWO, "C3H5FO", "A")]
        table.write_text("sample_id,printed_formula,neutral_formula,grade,mass_fits\n" + "".join(f"{i},{f},{f},{g},{'' if no else 'yes'}\n" for i, f, g, *no in rows))
        del self.s3.files[challenge.FORMULAS]
        with mock.patch("builtins.print"):
            challenge.publish(argparse.Namespace(table=table, bucket="b", dry_run=True), None, self.s3)
            self.assertNotIn(challenge.FORMULAS, self.s3.files)
            challenge.publish(argparse.Namespace(table=table, bucket="b", dry_run=False), None, self.s3)
        kept = list(csv.DictReader(io.StringIO(self.s3.files[challenge.FORMULAS].decode("utf-8-sig"))))
        self.assertEqual([(r["sample_id"], r["formula"], r["grade"]) for r in kept], [(ONE, "C9H9FO", "A")])


if __name__ == "__main__":
    unittest.main()
