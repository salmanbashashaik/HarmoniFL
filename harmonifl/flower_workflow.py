"""Optional Flower 1.19 SecAgg+ workflow for a synthetic five-site study.

Use the returned client app on every selected node and run the server
workflow with Flower's Grid and LegacyContext. The configured reconstruction
threshold is a protocol setting, not a guarantee about intermittent networks.
The original HTTP coordinator remains separate.
"""
from flwr.client import ClientApp
from flwr.client.mod import secaggplus_mod
from flwr.server.workflow import DefaultWorkflow, SecAggPlusWorkflow


def protected_apps(client_fn, *, participants=5, threshold=3, timeout=60.0):
    """Configure an all-neighbour Flower round with a fixed participation floor."""
    if not 3 <= threshold < participants or timeout <= 0:
        raise ValueError("Require three or more survivors, redundancy and a positive timeout")
    secure = SecAggPlusWorkflow(num_shares=participants, reconstruction_threshold=threshold,
                               timeout=timeout)
    return ClientApp(client_fn=client_fn, mods=[secaggplus_mod]), DefaultWorkflow(fit_workflow=secure)
