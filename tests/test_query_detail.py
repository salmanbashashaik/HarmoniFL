import duckdb
from random import Random
import pytest
from harmonifl.policy import CountBudget, Policy
from harmonifl.query import CountQuery, answer


def test_ungrouped_and_suppressed_counts(network):
    with duckdb.connect(network[0].db_path, read_only=True) as con:
        for floor, level in [(11, "total"), (10000, "suppressed")]:
            p = Policy(min_cell=floor)
            b = CountBudget(p)
            out = answer(con, CountQuery(group_by=()), p, b, Random(1))
            assert out["output_level"] == level and out["level_reason"]
            assert b.spent == 0.1
            assert len(out["cells"]) == int(level == "total")
        with pytest.raises(ValueError):
            CountQuery(group_by=("age_band", "age_band"))
