import pytest

from harmonifl.ancestors import load_ancestors
from harmonifl.vocab import Vocabulary


def test_athena_hierarchy(tmp_path):
    concepts = tmp_path / "CONCEPT.csv"
    concepts.write_text("concept_id\tvocabulary_id\tconcept_code\tstandard_concept\tinvalid_reason\n"
                        "1\tLOINC\t2345-7\tS\t\n2\tLOINC\tB\tC\t\n3\tLOINC\tC\tS\t\n"
                        "4\tLOINC\t2345-7\tS\tD\n5\tSNOMED\tE\tS\t\n6\tSNOMED\tF\tS\t\n")
    (tmp_path / "CONCEPT_ANCESTOR.csv").write_text(
        "ancestor_concept_id\tdescendant_concept_id\tmin_levels_of_separation\n"
        "1\t1\t0\n2\t1\t2\n3\t1\t1\n4\t1\t1\n5\t1\t1\n6\t5\t1\n")
    v = Vocabulary()
    v.load_athena(concepts)
    assert v.measure_id("glucose") == 1
    assert load_ancestors(tmp_path, [1, 5, 999]) == {1: (3, 2), 5: (6,), 999: ()}
    with concepts.open("a") as f:
        f.write("7\tLOINC\t2345-7\tS\t\n")
    with pytest.raises(ValueError, match="ambiguous"):
        v.load_athena(concepts)
