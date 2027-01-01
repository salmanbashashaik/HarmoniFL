import json
import pathlib
import re
import shutil

import duckdb
import numpy as np
import pytest

from harmonifl import cli, dq, experiments, gate_report, synth
from harmonifl.network import build_network
from harmonifl.vocab import MEASURES, Vocabulary


@pytest.fixture(scope="module")
def faulty(tables, tmp_path_factory):
    """One hospital in Fahrenheit, one with early deaths, and ids that can't be mistaken for a count."""
    out = tmp_path_factory.mktemp("gate")
    infos = build_network(synth.inject_fault(tables, 1, "temp_fahrenheit"), out / "network", fhir_regions=())
    with duckdb.connect(infos[1].db_path) as con:
        con.execute("UPDATE death SET death_datetime = TIMESTAMP '1900-01-01'")
    registry = out / "network" / "registry.json"
    registry.write_text(json.dumps([dict(d, hospital_id=90210 + d["hospital_id"])
                                    for d in json.loads(registry.read_text())]))
    return out


def rows(text):
    return {c[1]: c[2:-1] for c in ([x.strip() for x in line.split("|")] for line in text.splitlines()) if len(c) > 3}


def test_counts_match_the_gate_used_for_training(faulty, capsys):
    cli.main(["gate-report", "--out", str(faulty)])
    text = (faulty / "gate_report.md").read_text()
    infos, gates, _, _ = experiments.prepare(faulty / "network", synth.SynthConfig())
    table = rows(text.split("## Value")[0])
    for name in gate_report.THRESHOLDS:
        assert int(table[name][1]) == sum(not c["passed"] for g in gates.values() for c in g["checks"]
                                          if c["name"] == name)
    assert f"passing the gate: {sum(g['passed'] for g in gates.values())}\n" in text
    assert "no model results" in text
    assert table["value_plausibility_worst_measure"][1:3] == ["1", "1"]
    assert table["death_before_admission"][1] == "1" and "5.0%: 1" in table["death_before_admission"][3]
    assert table["gender_completeness"][2] == "warning"
    measures = rows(text.split("## Value")[1].split("## Quartiles")[0])
    assert [k for k, v in measures.items() if v[1] == "1"] == ["temperature"]
    assert set(rows(text.split("## Quartiles")[1])["unit_conformance"]) == {"n/a"}


def test_no_hospital_id_patient_count_or_hospital_value(faulty):
    text = gate_report.gate_report(faulty)
    numbers = set(re.findall(r"\d+(?:\.\d+)?", text))
    for d in json.loads((faulty / "network" / "registry.json").read_text()):
        assert str(d["hospital_id"]) not in text
        with duckdb.connect(d["db_path"], read_only=True) as con:
            h = gate_report._hospital(con, Vocabulary(), np.array([100.0, 20.0]))
            counts = [con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("person", "death")]
        assert min(v for v in h["plausible"].values()) == pytest.approx(
            h["checks"]["value_plausibility_worst_measure"].value, abs=1e-4)
        own = [v for v in (*h["values"].values(), *h["plausible"].values()) if 0 < v < 1]
        for v in own:
            assert not {f"{v:.4f}", f"{v:.3f}", f"{100 * v:.1f}"} & (numbers - {"99.0", "98.0", "95.0"})
        assert not {str(n) for n in counts if n > 11} & numbers  # 11 is in the fixed text


def test_quartiles_average_five_hospitals_with_eleven_each_side():
    values = [(k / 27) ** 3 for k in range(27)]
    shown = gate_report._quartile(values, 0.5)
    assert shown != "n/a" and shown not in {f"{v:.3f}" for v in values} and shown == f"{np.mean(values[11:16]):.3f}"
    assert gate_report._quartile(values[:26], 0.5) == "n/a"  # 11 below the 5 averaged, 10 above
    assert gate_report._quartile(values, 0.25) == "n/a"


def test_only_this_ignores_warnings_and_shares_replace_counts():
    def hospital(early_share, gender):
        checks = [dq._check(n, "", 1, 0.5) for n in gate_report.THRESHOLDS]
        h = {"checks": {c.name: c for c in checks}, "values": dict.fromkeys(gate_report.THRESHOLDS, 1.0),
             "plausible": {m.key: None for m in MEASURES}}
        h["checks"]["death_before_admission"] = dq._check("", "", 1234, 0, higher_is_better=False, is_count=True)
        h["checks"]["gender_completeness"] = dq._check("", "", gender, 0.95, critical=False)
        h["values"]["death_before_admission"] = early_share
        return h
    text = gate_report.render([hospital(0.002, 1), hospital(0.02, 0)])
    assert "| death_before_admission | 0.0% | 2 | 2 | 0.1%: 2, 0.5%: 1, 1.0%: 1, 5.0%: 0 |" in text
    assert "1234" not in text


def test_errors_name_no_value_path_or_id(faulty, tmp_path):
    with pytest.raises(SystemExit, match="no network/registry.json"):
        cli.main(["gate-report", "--out", str(tmp_path)])
    shutil.copytree(faulty / "network", tmp_path / "network")
    registry = tmp_path / "network" / "registry.json"
    infos = json.loads(registry.read_text())
    infos[0]["db_path"] = str(tmp_path / "secret-90211.duckdb")
    pathlib.Path(infos[0]["db_path"]).write_text("not a database")
    registry.write_text(json.dumps(infos))
    with pytest.raises(SystemExit) as stop:
        cli.main(["gate-report", "--out", str(tmp_path)])
    assert re.fullmatch(r"gate-report stopped \(\w+\); no report written", str(stop.value))
    assert stop.value.__suppress_context__ and not (tmp_path / "gate_report.md").exists()
