"""Optional Flower 1.19 bridge for the synthetic, flat FedAvg comparison.

Supply the same public initial vector, fixed normalization and round index to
all clients. Plain Flower exposes weights and counts. Use only synthetic nodes.
"""
import numpy as np
from flwr.client import NumPyClient

from . import fl


class SyntheticClient(NumPyClient):
    def __init__(self, node, config, initial):
        if config.dp is not None or config.mode != "flat" or config.secagg != "none":
            raise ValueError("Use the flat synthetic baseline without DP or masking")
        if "train" not in node.X:
            raise ValueError("Apply shared normalization before starting Flower")
        self.node, self.cfg = node, config
        self.initial = np.asarray(initial, dtype=np.float64).copy()
        if self.initial.ndim != 1 or not np.isfinite(self.initial).all():
            raise ValueError("Invalid initial model")

    def get_parameters(self, config):
        return [self.initial.copy()]

    def _weights(self, parameters):
        if len(parameters) != 1 or parameters[0].shape != self.initial.shape or not np.isfinite(parameters[0]).all():
            raise ValueError("Unexpected model payload")
        return parameters[0]

    def fit(self, parameters, config):
        index = int(config["server_round"]) - 1
        if index < 0:
            raise ValueError("Flower round numbering starts at one")
        seed = fl._seed(self.cfg.seed, index, 0, self.node.id)
        weights = fl.local_train(self.node, self._weights(parameters), self.cfg, seed)
        return [weights], self.node.n(), {}

    def evaluate(self, parameters, config):
        p = fl.predict(self.cfg.model, self._weights(parameters), self.node.X["val"])
        return fl.bce(self.node.y["val"], p), self.node.n("val"), {}
