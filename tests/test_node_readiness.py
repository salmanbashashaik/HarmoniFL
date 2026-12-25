import pytest
from fastapi.testclient import TestClient

from harmonifl.node_service import HospitalNode, create_app, from_network
from harmonifl.policy import Policy


def test_health_checks_ledger_without_exposing_local_state(network, tmp_path):
    ledger = tmp_path / "events"
    node = HospitalNode(network[0], ledger_path=ledger)
    with TestClient(create_app(node, token="local-example")) as client:
        assert client.get("/v1/health").status_code == 401
        client.headers["Authorization"] = "Bearer local-example"
        assert client.get("/v1/health").json() == {"ready": True}
        ledger.write_text(ledger.read_text().replace("genesis", "changed"))
        assert client.get("/v1/health").status_code == 503


def test_explicit_node_policy_must_exist_and_match(network, tmp_path):
    from pathlib import Path
    root = Path(network[0].db_path).parent.parent
    path = tmp_path / "policy.json"
    with pytest.raises(FileNotFoundError):
        from_network(root, network[0].hospital_id, str(path))
    Policy(hospital_id="9999").save(path)
    with pytest.raises(ValueError, match="another hospital"):
        from_network(root, network[0].hospital_id, str(path))
