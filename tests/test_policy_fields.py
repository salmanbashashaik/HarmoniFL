import pytest
from harmonifl.policy import Policy, CountBudget, load_policies


@pytest.mark.parametrize("field,value", [("participate", "false"), ("require_dp_training", 0),
    ("min_cell", True), ("min_secagg_k", 2.5), ("count_epsilon_budget", float("nan")),
    ("max_training_epsilon", float("inf"))])
def test_malformed_policy_fails_closed(field, value):
    with pytest.raises(ValueError):
        Policy.from_dict({field: value})


def test_file_identity_and_invalid_spend(tmp_path):
    Policy(hospital_id="7").save(tmp_path / "1.json")
    with pytest.raises(ValueError):
        load_policies(tmp_path, [1])
    b = CountBudget(Policy())
    for e in (0, -1, float("nan")):
        with pytest.raises(ValueError):
            b.spend(e)
    assert b.spent == 0
