import re
from dataclasses import replace
from fastapi.testclient import TestClient
from harmonifl.ledger import Ledger
from harmonifl.policy import Policy
from harmonifl.steward import approved, console


def test_local_decisions_are_scoped(tmp_path):
    ledger = Ledger(tmp_path / "ledger")
    policy = Policy(hospital_id="H1")
    client = TestClient(console({"A": "<study>"}, ledger, policy, "x" * 32))
    assert client.get("/").status_code == 401
    client.auth = ("steward", "x" * 32)
    body = client.get("/").text
    assert "&lt;study&gt;" in body and "Privacy statement" in body
    token = re.search('name="csrf" value="([^"]+)"', body)[1]
    assert client.post("/decision/0", data={"choice": "yes"}).status_code == 403
    for choice in ("yes", "no"):
        assert client.post("/decision/0", data={"choice": choice, "csrf": token}).status_code == 200
        assert approved(ledger, policy, "A", "<study>") == (choice == "yes")
        assert not approved(ledger, policy, "A", "changed")
        assert not approved(ledger, replace(policy, min_cell=19), "A", "<study>")
    assert ledger.verify()
