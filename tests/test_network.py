import numpy as np
import pytest
from fastapi.testclient import TestClient

from harmonifl import coordinator, fl
from harmonifl.dp import DPConfig
from harmonifl.ledger import Ledger
from harmonifl.node_service import HospitalNode, create_app
from harmonifl.policy import Policy


def _clients(network, tmp_path, policies=None, token=None):
    out = []
    for i in network:
        node = HospitalNode(i, (policies or {}).get(i.hospital_id), tmp_path / f"h{i.hospital_id}.ledger.jsonl")
        out.append(coordinator.NodeClient(TestClient(create_app(node, token=token)), token))
    return out


@pytest.mark.parametrize("dp", [None, DPConfig(3.0)])
def test_networked_federation_equals_in_process_simulator(network, frames, tmp_path, dp):
    cfg = fl.FLConfig(mode="hier", rounds=3, region_rounds=2, secagg="regional", min_k=3, dp=dp, lr=0.3)
    sim = fl.run([fl.Node(i, frames[i.hospital_id]) for i in network], cfg)
    ledger = Ledger(tmp_path / "coord.jsonl")
    net = coordinator.run(_clients(network, tmp_path), cfg, ledger, log=lambda *_: None)
    assert net.best_round == sim.best_round
    np.testing.assert_allclose(net.weights, sim.weights, atol=1e-6)
    np.testing.assert_allclose(net.norm[0], sim.norm[0], rtol=1e-6)
    if dp is not None:
        assert set(net.epsilons) == set(sim.epsilons)
        for k in sim.epsilons:
            assert abs(net.epsilons[k] - sim.epsilons[k]) < 1e-9
    assert all(g["passed"] for g in net.gate.values())
    assert sum(net.bytes_per_node.values()) > 0 and ledger.verify()
    assert "Networked federation run" in coordinator.report(net)


def test_nodes_refuse_reused_contexts_small_groups_and_bad_tokens(network, tmp_path):
    clients = _clients(network[:2], tmp_path, token="s3cret")
    a, b = clients
    a.meta, b.meta = a.get("/info"), b.get("/info")
    peers = {c.meta["node_id"]: c.post("/secagg/ctx1/key")["public_key"] for c in clients}
    with pytest.raises(coordinator.NodeRefused, match="min_secagg_k"):  # default policy: groups of >= 3
        a.post("/secagg/ctx1/contribute", {"op": "norm_stats", "peers": peers})
    with pytest.raises(coordinator.NodeRefused, match="already used"):
        a.post("/secagg/ctx1/key")
    bad = coordinator.NodeClient(a.http, token="wrong")
    with pytest.raises(Exception, match="401"):
        bad.get("/info")


def test_node_policy_refuses_training_above_its_epsilon(network, tmp_path):
    strict = {network[0].hospital_id: Policy(hospital_id=str(network[0].hospital_id), max_training_epsilon=1.0)}
    cfg = fl.FLConfig(mode="flat", rounds=1, secagg="regional", min_k=3, dp=DPConfig(3.0))
    with pytest.raises(coordinator.NodeRefused, match="max_training_epsilon"):
        coordinator.run(_clients(network, tmp_path, strict), cfg, log=lambda *_: None)
    entries = Ledger(tmp_path / f"h{network[0].hospital_id}.ledger.jsonl").entries()
    assert any(e["kind"] == "refusal" and e["rule"] == "max_training_epsilon" for e in entries)
