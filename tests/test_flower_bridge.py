import numpy as np
import pytest
import torch

pytest.importorskip("flwr")
from flwr.server.strategy.aggregate import aggregate
from harmonifl import fl
from harmonifl.flower_client import SyntheticClient


def test_flower_averaging_matches_two_flat_rounds(nodes):
    cfg = fl.FLConfig(mode="flat", seed=17, rounds=2, select_best=False)
    baseline = fl.run(nodes, cfg)
    torch.manual_seed(cfg.seed)
    model = fl.make_model(cfg.model, nodes[0].X["train"].shape[1])
    w = torch.nn.utils.parameters_to_vector(model.parameters()).detach().numpy()
    clients = [SyntheticClient(n, cfg, w) for n in nodes]
    params = clients[0].get_parameters({})
    for r in (1, 2):
        updates = [c.fit(params, {"server_round": r}) for c in clients]
        params = aggregate([(v, n) for v, n, _ in updates])
    np.testing.assert_allclose(baseline.weights, params[0], atol=1e-6, rtol=0)
    assert np.isfinite(clients[0].evaluate(params, {})[0])
