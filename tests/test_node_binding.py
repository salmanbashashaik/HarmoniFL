import pytest
from harmonifl.cli import main


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "hospital.example"])
def test_network_bind_requires_credentials_before_loading_data(monkeypatch, capsys, host):
    monkeypatch.delenv("HARMONIFL_NODE_TOKEN", raising=False)
    with pytest.raises(SystemExit) as e:
        main(["node", "serve", "--host", host, "--network", "unused", "--hospital", "1"])
    assert e.value.code == 2
    assert "HARMONIFL_NODE_TOKEN" in capsys.readouterr().err
