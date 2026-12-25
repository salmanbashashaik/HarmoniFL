import json
import re

from fastapi.testclient import TestClient

from harmonifl.cli import main
from harmonifl.ledger import Ledger
from harmonifl.node_service import HospitalNode, create_app
from harmonifl.policy import Policy
from harmonifl.steward import console


def test_local_study_decisions_control_node(network, tmp_path):
    node = HospitalNode(network[0], ledger_path=tmp_path / "events")
    app = create_app(node, "node", study="Test study")
    app.mount("/steward", console({"local": "Test study"}, node.ledger, node.policy, "x" * 32))
    with TestClient(app) as client:
        headers = {"Authorization": "Bearer node"}
        assert client.get("/v1/info", headers=headers).status_code == 403
        assert client.get("/v1/health", headers=headers).status_code == 200
        client.auth = ("steward", "x" * 32)
        page = client.get("/steward/")
        token = re.search('name="csrf" value="([^"]+)"', page.text)[1]
        for choice, expected in [("yes", 200), ("no", 403)]:
            reply = client.post("/steward/decision/0", data={"csrf": token, "choice": choice})
            assert reply.status_code == 200
            assert reply.url.path == "/steward/"
            client.auth = None
            assert client.get("/v1/info", headers=headers).status_code == expected
            client.auth = ("steward", "x" * 32)
        assert node.ledger.verify()


def test_preview_has_no_database_or_release(tmp_path, capsys):
    path = tmp_path / "policy.json"
    Policy(hospital_id="1").save(path)
    main(["preview", "count patients by age group", "--policy", str(path)])
    assert json.loads(capsys.readouterr().out)["requires_confirmation"]
    assert list(tmp_path.iterdir()) == [path]


def test_synthetic_accounting(tmp_path):
    ledger = Ledger(tmp_path / "events")
    for hospital in ["1", "1", "2"]:
        ledger.append("synthetic_release", hospital=hospital, epsilon=1.)
    assert "within one site is 2." in ledger.privacy_statement()
