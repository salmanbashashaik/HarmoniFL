import json

import pytest

from harmonifl import cli
from harmonifl.intent import network_preview
from harmonifl.ledger import Ledger
from harmonifl.policy import CountBudget, Policy


def registry(tmp_path):
    net = tmp_path / "network"
    (net / "policies").mkdir(parents=True)
    rows = []
    for i, width in enumerate([5, 10, 20], 1):
        Policy(hospital_id=str(i), min_age_band_years=width).save(net / "policies" / f"{i}.json")
        rows.append(dict(hospital_id=i, region="region", teaching=False, beds="", source_format="eicu",
                         db_path=str(tmp_path / "never_open.duckdb")))
    (net / "registry.json").write_text(json.dumps(rows))
    return net


def test_network_preview_without_opening_a_database_or_charging(tmp_path, capsys):
    net = registry(tmp_path)
    path = tmp_path / "ledger.jsonl"
    args = ["preview", "count patients by age group", "--network", str(net)]
    cli.main(args)
    assert json.loads(capsys.readouterr().out)["query"]["age_band_years"] == 20
    assert not path.exists()
    ledger = Ledger(path)
    ledger.append("dp_count", node="h003", epsilon=1.0)
    before = path.read_bytes(), path.stat().st_mtime_ns
    cli.main(args)
    answer = json.loads(capsys.readouterr().out)
    assert answer["query"]["age_band_years"] == 10 and answer["eligible_sites"] == 2
    assert answer["refusals"] == {"3": "count_epsilon_budget"}
    assert before == (path.read_bytes(), path.stat().st_mtime_ns)
    assert not (tmp_path / "never_open.duckdb").exists()
    assert network_preview("30 day readmissions", net)["decision"] == "clarify"
    for h in ["1", "2"]:
        ledger.append("dp_count", node=h, epsilon=1.)
    assert network_preview("count patients", net)["decision"] == "refuse"
    with pytest.raises(FileNotFoundError):
        network_preview("count patients", net, ledger_path=tmp_path / "missing")


def test_cli_and_suite_share_budget_but_other_hospitals_do_not(tmp_path):
    ledger = Ledger(tmp_path / "events")
    for node in ("1", "h001", "2"):
        ledger.append("dp_count", node=node, epsilon=.4)
    for name in ("1", "h001"):
        assert CountBudget.from_ledger(Policy(), ledger, name).spent == pytest.approx(.8)
    assert CountBudget.from_ledger(Policy(), ledger, "2").spent == pytest.approx(.4)
    assert "per-hospital total epsilon by basic composition: 0.80" in ledger.privacy_statement()
    with pytest.raises(PermissionError):
        Ledger(ledger.path, read_only=True).append("event")
    ledger.path.write_text(ledger.path.read_text().replace("genesis", "unexpected"))
    with pytest.raises(ValueError, match="invalid ledger"):
        CountBudget.from_ledger(Policy(), ledger, "1")
