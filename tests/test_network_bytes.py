from fastapi.testclient import TestClient
from harmonifl import coordinator, fl
from harmonifl.ledger import Ledger
from harmonifl.node_service import HospitalNode, create_app


def test_round_totals_cover_training_and_validation(network, tmp_path):
    nodes = [HospitalNode(i, ledger_path=tmp_path / str(i.hospital_id)) for i in network]
    clients = [coordinator.NodeClient(TestClient(create_app(node))) for node in nodes]
    ledger = Ledger(tmp_path / "coordinator")
    run = coordinator.run(clients, fl.FLConfig(rounds=2, secagg="regional"), ledger)
    payloads = [r["payload_bytes"] for r in run.history]
    assert len(payloads) == 2 and min(payloads) > 0
    assert sum(payloads) < sum(run.bytes_per_node.values())
    assert [e["payload_bytes"] for e in ledger.entries() if e["kind"] == "network_round"] == payloads
    assert ledger.verify() and "Round 2 moved" in coordinator.report(run)
