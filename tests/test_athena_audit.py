import pytest

from harmonifl.athena_audit import coverage, main
from harmonifl.diagnoses import DIAGNOSES
from harmonifl.vocab import Vocabulary


def test_coverage(tmp_path, monkeypatch, capsys):
    snomed = next(iter(DIAGNOSES.values())).snomed
    (tmp_path / "CONCEPT.csv").write_text(
        "concept_id\tvocabulary_id\tconcept_code\tstandard_concept\tinvalid_reason\n"
        "1\tLOINC\t2345-7\tS\t\n2\tLOINC\tprivate_parent\tC\t\n"
        f"3\tSNOMED\t{snomed}\tS\t\n4\tUCUM\tmg/dL\tS\t\n"
        "5\tLOINC\t2160-0\tS\tD\n")
    (tmp_path / "CONCEPT_ANCESTOR.csv").write_text(
        "ancestor_concept_id\tdescendant_concept_id\tmin_levels_of_separation\n"
        "2\t1\t1\n3\t3\t0\n2\t3\t1\n")
    report = coverage(tmp_path)
    assert report.keys() == Vocabulary().ids.keys()
    assert report["LOINC", "2345-7"] == "has broader code"
    assert report["LOINC", "2160-0"] == "no match"
    assert report["SNOMED", snomed] == "no broader code"
    assert report["UCUM", "mg/dL"] == "matched unit"
    monkeypatch.setattr("sys.argv", ["audit", str(tmp_path)])
    main()
    output = capsys.readouterr().out
    assert f"No broader code: {snomed}\n" in output
    assert output.count("No broader code:") == 2
    assert "private_parent" not in output
    (tmp_path / "CONCEPT_ANCESTOR.csv").unlink()
    with pytest.raises(FileNotFoundError):
        coverage(tmp_path)
