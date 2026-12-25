import pytest

pytest.importorskip("flwr")
from flwr.common import Context
from flwr.server.workflow import SecAggPlusWorkflow
from harmonifl.flower_workflow import protected_apps


def test_optional_workflow_uses_library_secaggplus():
    def client_fn(context: Context):
        raise AssertionError("client setup must be lazy")

    client, server = protected_apps(client_fn)
    assert callable(client)
    assert isinstance(server.fit_workflow, SecAggPlusWorkflow)
    assert server.fit_workflow.reconstruction_threshold == 3
    for threshold in (0, 2, 5):
        with pytest.raises(ValueError):
            protected_apps(client_fn, threshold=threshold)
