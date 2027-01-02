"""Samples that are taken out of the dataset in a made-up bucket."""
import argparse
import json

import pytest

from app.modules.dataset import withhold
from app.modules.dataset.common import RULES, UsageError, load_rules
from app.modules.dataset.registry import INDEX_COLUMNS
from app.modules.dataset.tables import read_table, table_bytes
from tests.test_dataset_import import FakeS3


def test_only_the_listed_samples_lose_copy_and_bag(tmp_path):
    s3, rules = FakeS3(), load_rules(RULES)
    s3.put_object("b", withhold.ORIGINAL, table_bytes([{"id": i, "source": "x", "anonymised": "clean"} for i in ("NAAAAAAA2", "NAAAAAAA3")], INDEX_COLUMNS))
    for table in (withhold.PUBLIC, withhold.BAGS):
        s3.put_object("b", table, table_bytes([{"id": "NAAAAAAA2"}, {"id": "NAAAAAAA3"}], ["id"]))
    for folder in ("original", "anonymised", "standardised"):
        for sid in ("NAAAAAAA2", "NAAAAAAA3"):
            s3.put_object("b", f"{folder}/{sid}/fid", b"x")
    path = tmp_path / "list.csv"
    path.write_text("id,why\nNAAAAAAA2,an extract\n", encoding="utf-8-sig")
    a = argparse.Namespace(list=path, bucket="b", jobs=2, dry_run=False)
    for _ in range(2):  # a second run changes nothing
        assert withhold.withhold(a, rules, s3=s3) == 0
        there = s3.objects("b")
        assert {k for k in there if k.endswith("/fid")} == {
            "original/NAAAAAAA2/fid", "original/NAAAAAAA3/fid", "anonymised/NAAAAAAA3/fid", "standardised/NAAAAAAA3/fid"}
        assert {r["id"]: r["anonymised"] for r in read_table(s3, "b", withhold.ORIGINAL)[0]} == {"NAAAAAAA2": "withheld", "NAAAAAAA3": "clean"}
        assert [r["id"] for r in read_table(s3, "b", withhold.BAGS)[0]] == ["NAAAAAAA3"]
        assert json.loads(there["original/_sources/x/corrections.json"])["samples"] == {"NAAAAAAA2": {"withhold": "an extract"}}
    assert b"an extract" in there["history/NAAAAAAA2.jsonl"] and b"files_removed" in there["history/NAAAAAAA2.jsonl"]
    path.write_text("id,why\nNAAAAAAA4,an extract\n")
    with pytest.raises(UsageError):
        withhold.withhold(a, rules, s3=s3)
