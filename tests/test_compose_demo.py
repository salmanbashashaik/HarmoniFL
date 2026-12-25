import json
from pathlib import Path
import yaml
from runpy import run_path

_script = run_path(str(Path(__file__).resolve().parents[1] / "scripts/compose_demo.py"))
prepare = _script["prepare"]


def test_isolated_demo(tmp_path):
    net = tmp_path / "network"
    net.mkdir()
    (net / "SOURCE").write_text("synthetic")
    (net / "registry.json").write_text(json.dumps([{"hospital_id": i} for i in range(1, 5)]))
    for i in range(1, 5):
        db = net / f"h{i:03d}" / "omop.duckdb"
        db.parent.mkdir()
        db.touch()
    prepare(tmp_path)
    assert len({row["token"] for row in json.loads((tmp_path / "nodes.json").read_text())}) == 4
    services = yaml.safe_load(Path("docker-compose.yml").read_text())["services"]
    for i in range(1, 5):
        config = services[f"hospital{i}"]
        hosts = [v for v in config["volumes"] if "omop.duckdb" in v]
        assert len(hosts) == 1 and hosts[0].endswith(":ro") and f"h{i:03d}" in hosts[0]
    assert not any("duckdb" in v for v in services["coordinator"]["volumes"])
