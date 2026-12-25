from fastapi.testclient import TestClient
import numpy as np
from harmonifl import coordinator, fl
from harmonifl.node_service import HospitalNode, create_app


def test_flat_federation_ignores_connection_order(network, nodes, tmp_path):
    cfg = fl.FLConfig(mode="flat", rounds=3, seed=19, secagg="regional", select_best=False)
    expected = fl.run(nodes, cfg)
    workers = [HospitalNode(i, ledger_path=tmp_path / str(i.hospital_id)) for i in reversed(network)]
    actual = coordinator.run([coordinator.NodeClient(TestClient(create_app(w))) for w in workers], cfg)
    np.testing.assert_allclose(actual.weights, expected.weights, atol=1e-6, rtol=0)
    np.testing.assert_allclose(actual.norm, expected.norm, atol=1e-6, rtol=0)
    assert expected.best_round == actual.best_round == 3
