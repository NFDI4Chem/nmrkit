"""Build NMR datasets for training: ids, evidence, anonymised copies and bags.

Works on a root folder laid out like the dataset bucket. original/ holds the answers,
anonymised/ holds copies that do not reveal the compound::

    ROOT/original/index.csv         the id reference table
    ROOT/original/evidence.csv      every compound name and CAS number found, and where
    ROOT/original/<id>/files/       the source folder, unchanged
    ROOT/original/<id>/source.json  origin and checksums
    ROOT/anonymised/index.csv       measurement facts only
    ROOT/anonymised/<id>/           clean copy
    ROOT/standardised/<id>/         the original as a BagIt bag like nmrXiv's; names the compound

Parameter files are rebuilt from the allow-list in rules.json; they are not searched for
names to delete. The same input and rules always give the same output.
"""
