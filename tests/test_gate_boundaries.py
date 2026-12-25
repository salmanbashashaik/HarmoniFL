import json
import pytest
from harmonifl import dq


@pytest.mark.parametrize("name", ["death_before_admission", "label_leakage_deaths_in_window"])
def test_public_counts_are_hidden_including_boundary_and_repeated_reads(name):
    for n in range(12):
        checks = [dq._check(name, "plausibility", n, 0, higher_is_better=False, is_count=True)]
        local = dq.gate(checks, local=True)
        public = json.loads(json.dumps(dq.gate(checks)))
        assert public["checks"][0]["value"] == (None if n else 0)
        assert public["passed"] == (n == 0)
        assert dq.gate(checks, local=True) == local
        assert local["checks"][0]["value"] == n
