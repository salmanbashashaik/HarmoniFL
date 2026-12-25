import json
import shutil
from dataclasses import replace
from pathlib import Path

import duckdb
import numpy as np
import pytest

from harmonifl import cohort, experiments, federation, fl, holdout, study_policy as policy, fault_study
from harmonifl.ledger import Ledger


@pytest.fixture
def hospital(network, tmp_path, frames):
    info = network[0]
    db = tmp_path / "omop.duckdb"
    shutil.copyfile(info.db_path, db)
    rules = json.loads(Path(federation.__file__).with_name("demo_policies.json").read_text())
    (tmp_path / "policy.json").write_text(json.dumps({**rules[0], "max_updates": 1}))
    with duckdb.connect(str(db)) as con:
        con.execute("CREATE TABLE study_consent(person_id BIGINT, purpose VARCHAR, granted BOOLEAN)")
        people = frames[info.hospital_id].person_id.tolist()
        con.executemany("INSERT INTO study_consent VALUES (?, ?, ?)",
                        [(int(p), policy.STUDY, True) for p in people[3:]] +
                        [(int(people[0]), policy.STUDY, False), (int(people[1]), "other", True)])
    return replace(info, db_path=str(db))


def start():
    return {"action": "start", "study": policy.STUDY, "mean": [0.] * len(cohort.FEATURES),
            "std": [1.] * len(cohort.FEATURES)}


def test_consent_query_budget_release_limit_and_restart(hospital, frames):
    site = policy.LocalStudy(hospital)
    assert sum(map(len, site.node.y.values())) == len(frames[hospital.hospital_id]) - 3
    assert site.handle(start())["train"]
    query = {"action": "query", "study": policy.STUDY}
    assert site.handle({**query, "study": "other"}) == {"blocked": True}
    assert set(site.handle(query)) == {"noisy_count"}
    assert site.handle(query) == {"blocked": True}
    req = {"study": policy.STUDY, "action": "fit", "round": 0, "weights": [0.] * (len(cohort.FEATURES) + 1)}
    assert set(site.handle(req)) == {"weights"}
    assert site.handle(req) == {"blocked": True}
    assert site.handle({**req, "action": "score"}) == {"blocked": True}
    restarted = policy.LocalStudy(hospital)
    assert not restarted.handle(start())["train"]
    assert restarted.handle(query) == {"blocked": True}
    assert restarted.log.verify()


def test_worker_refuses_export_and_arbitrary_requests(hospital):
    path = Path(hospital.db_path).parent / "policy.json"
    rules = json.loads(path.read_text())
    path.write_text(json.dumps({**rules, "export_weights": False}))
    with federation.connect(hospital, "cpu") as call:
        assert not call("start", mean=start()["mean"], std=start()["std"])["train"]
        assert call("fit") == {"blocked": True}
        assert call("sql") == {"blocked": True}
    path.write_text(json.dumps({**rules, "hospital": 999}))
    with pytest.raises(ValueError, match="does not match"):
        policy.LocalStudy(hospital)


def test_holdout_baselines_and_retention(nodes):
    rows = holdout.evaluate_folds(nodes[:3], 1, 1, extended=True)
    assert len(rows) == 18
    assert set(holdout._summary(rows)) == {"pooled", "surrogate", "fedavg", "forward", "reverse", "shuffled"}
    for r in rows:
        assert r["held_out"] not in r["sources"]
        if "loss_change" in r:
            assert set(r["loss_change"]) == set(r["sources"])
            assert r["loss_change"][r["sources"][-1]] == pytest.approx(0)
    assert fl.run(nodes, fl.FLConfig(mode="central", rounds=2, select_best=False)).best_round == 2


def test_fault_study_matches_evaluation_sites(monkeypatch, network, frames, tmp_path):
    def fixture(path, config, faults=False):
        gates = {i.hospital_id: {"passed": i.hospital_id != 1 or not faults} for i in network}
        return network, gates, {"first": frames}, {1: "fault"} if faults else {}

    monkeypatch.setattr(fault_study, "prepare", fixture)
    monkeypatch.setattr(fault_study, "BASE", fl.FLConfig(rounds=2))
    ledger = Ledger(tmp_path / "events")
    result = fault_study.run_e8(tmp_path, fault_study.demo_config(), ledger, seeds=[0, 1])
    assert result["evaluation_sites"] == [2, 3, 4, 5]
    assert len(result["rows"]) == len(ledger.entries()) == 8
    assert all(np.isfinite(row["brier"]) for row in result["rows"])
    assert ledger.verify()


def test_export_requires_every_permission(hospital):
    from itertools import product

    site = policy.LocalStudy(hospital)
    # Check all combinations of quality, participation, export permission,
    # minimum cohort size and remaining update allowance.
    for gates in product([False, True], repeat=5):
        quality, train, export, enough, budget = gates
        site.quality = quality
        site.policy = site.policy.model_copy(update={
            "train": train, "export_weights": export, "minimum": site.node.n() + int(not enough),
            "max_updates": int(budget)})
        assert site._allow("fit") == all(gates)


def test_external_registry_cannot_trigger_synthetic_audit_or_faults(tmp_path):
    home = tmp_path / "network"
    home.mkdir()
    (home / "registry.json").write_text("must not be read")
    (home / "SOURCE").write_text("eicu")
    for audits, faults in [(True, False), (False, True)]:
        with pytest.raises(ValueError, match="external networks"):
            experiments.run_suite(tmp_path, audits=audits, faults=faults)
